"""Regression tests for the --finding-schema audited_v1 option of `fteval reproduce` and the HF Jobs wrapper.

Offline only: no cloud, GPU, tokens or network. Run from fund_terms/eval:
    PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider -q tests/test_audited_reproduce.py
"""

import importlib.util
import json
import shlex
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "hfjobs" / "run_eval_job.py"
SHA = "0123456789abcdef0123456789abcdef01234567"
SHA2 = "fedcba9876543210fedcba9876543210fedcba98"
AUDITED = f"hf://datasets/ORG/audited@{SHA}/fund-terms-review/audited/test.jsonl"


# ---------------------------------------------------------------- reproduce


def _run(args):
    env = {**__import__("os").environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run(
        [sys.executable, "-m", "fteval", "reproduce", "--ready-timeout", "0", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
    )


def _data(tmp_path, n=2):
    case = json.loads((ROOT / "fixtures" / "cases.jsonl").read_text(encoding="utf-8").splitlines()[0])
    case["messages"][1]["content"] = json.dumps({"overall": "approvable", "findings": []})
    rows = [dict(case, id=f"fresh-local-{i}") for i in range(n)]
    data = tmp_path / "audited.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows, data


def test_dry_run_shows_finding_schema(tmp_path):
    _, data = _data(tmp_path)
    p = _run(
        [
            "--out",
            str(tmp_path / "run"),
            "--dataset",
            str(data),
            "--cases",
            "all",
            "--finding-schema",
            "audited_v1",
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--dry-run",
        ]
    )
    assert p.returncode == 0, p.stderr
    assert "audited_v1" in p.stdout
    assert not (tmp_path / "run" / "config").exists()


def test_dry_run_default_run_does_not_mention_schema(tmp_path):
    p = _run(["--out", str(tmp_path / "run"), "--base-url", "http://127.0.0.1:9/v1", "--dry-run"])
    assert p.returncode == 0, p.stderr
    assert "audited_v1" not in p.stdout


@pytest.mark.parametrize("extra", [[], ["--dataset", None]])
def test_audited_schema_rejected_with_legacy_default_data(tmp_path, extra):
    sys.path.insert(0, str(ROOT))
    try:
        from fteval import reproduce  # noqa: PLC0415
    finally:
        sys.path.remove(str(ROOT))
    dataset = ["--dataset", reproduce.DATASET] if extra else []
    for dry in ([], ["--dry-run"]):
        p = _run(
            [
                "--out",
                str(tmp_path / "run"),
                *dataset,
                "--finding-schema",
                "audited_v1",
                "--base-url",
                "http://127.0.0.1:9/v1",
                *dry,
            ]
        )
        assert p.returncode != 0
        assert "audited_v1" in p.stderr or "dataset" in p.stderr.lower()
        assert not (tmp_path / "run" / "config" / "eval.yaml").exists()


def test_unknown_finding_schema_rejected(tmp_path):
    _, data = _data(tmp_path)
    p = _run(
        [
            "--out",
            str(tmp_path / "run"),
            "--dataset",
            str(data),
            "--cases",
            "all",
            "--finding-schema",
            "bogus",
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--dry-run",
        ]
    )
    assert p.returncode != 0


def test_audited_schema_bound_in_eval_yaml_with_all_cases(tmp_path):
    rows, data = _data(tmp_path, 3)
    out = tmp_path / "run"
    # A zero readiness deadline stops after config preparation.
    _run(
        [
            "--out",
            str(out),
            "--dataset",
            str(data),
            "--cases",
            "all",
            "--finding-schema",
            "audited_v1",
            "--seeds",
            "0",
            "--base-url",
            "http://127.0.0.1:9/v1",
        ]
    )
    cfg = yaml.safe_load((out / "config" / "eval.yaml").read_text(encoding="utf-8"))
    assert cfg["finding_schema"] == "audited_v1"
    assert cfg["dataset"] == str(data.resolve())
    assert cfg["filter"] == {}  # --cases all: every fresh local item, no case-ID file


def test_legacy_run_does_not_bind_a_schema(tmp_path):
    rows, data = _data(tmp_path)
    out = tmp_path / "run"
    _run(
        [
            "--out",
            str(out),
            "--dataset",
            str(data),
            "--cases",
            "all",
            "--seeds",
            "0",
            "--base-url",
            "http://127.0.0.1:9/v1",
        ]
    )
    cfg = yaml.safe_load((out / "config" / "eval.yaml").read_text(encoding="utf-8"))
    assert cfg.get("finding_schema") in (None, "legacy")


# ------------------------------------------------------------- HF wrapper


@pytest.fixture
def wrapper(monkeypatch):
    """Import the wrapper with huggingface_hub stubbed; any upload or job launch fails the test."""

    def boom(*a, **k):
        raise AssertionError("network/cloud call attempted")

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = boom
    hub.get_token = boom
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    spec = importlib.util.spec_from_file_location("run_eval_job_under_test", WRAPPER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wrap(wrapper, monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["run_eval_job.py", "--dry-run", *argv])
    try:
        wrapper.main()
        code = 0
    except SystemExit as e:
        code = e.code if e.code not in (None, 0) else 0
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def _reproduce_lines(out):
    return [
        shlex.split(line.split("python3 -m fteval reproduce ", 1)[1].rsplit(" || status", 1)[0])
        for line in out.splitlines()
        if "python3 -m fteval reproduce " in line
    ]


def test_wrapper_forwards_audited_options_safely(wrapper, monkeypatch, capsys):
    code, out, err = _wrap(
        wrapper,
        monkeypatch,
        capsys,
        "--name",
        "aud-1",
        "--dataset",
        AUDITED,
        "--model",
        "ORG/model",
        "--revision",
        SHA2,
        "--finding-schema",
        "audited_v1",
        "--cases",
        "all",
    )
    assert code == 0, err
    (argv,) = _reproduce_lines(out)

    def val(flag):
        return argv[argv.index(flag) + 1]

    assert val("--dataset") == AUDITED and val("--model") == "ORG/model" and val("--revision") == SHA2
    assert val("--finding-schema") == "audited_v1" and val("--cases") == "all"


def test_wrapper_quotes_hostile_option_values(wrapper, monkeypatch, capsys):
    # A value with shell metacharacters must reach reproduce as one inert argument (or be refused), never be executed.
    hostile = f"hf://datasets/ORG/a@{SHA}/x'; touch /tmp/pwned; '.jsonl"
    code, out, err = _wrap(
        wrapper,
        monkeypatch,
        capsys,
        "--name",
        "aud-2",
        "--dataset",
        hostile,
        "--finding-schema",
        "audited_v1",
        "--cases",
        "all",
    )
    if code == 0:
        (argv,) = _reproduce_lines(out)
        assert argv[argv.index("--dataset") + 1] == hostile
    assert "touch /tmp/pwned" not in out.replace(shlex.quote(hostile), "")


@pytest.mark.parametrize(
    "dataset",
    [
        "/local/audited.jsonl",
        "audited.jsonl",
        "hf://datasets/ORG/audited/fund-terms-review/test.jsonl",  # no revision
        "hf://datasets/ORG/audited@main/fund-terms-review/test.jsonl",  # branch name
        f"hf://datasets/ORG/audited@{SHA[:12]}/fund-terms-review/test.jsonl",  # short sha
        f"hf://datasets/ORG/audited@{SHA.upper()}/fund-terms-review/test.jsonl",
        f"hf://datasets/ORG/audited@{SHA}",  # no path
        f"hf://models/ORG/audited@{SHA}/test.jsonl",  # not a dataset
    ],
)
def test_wrapper_audited_requires_pinned_hf_dataset(wrapper, monkeypatch, capsys, dataset):
    code, out, err = _wrap(
        wrapper,
        monkeypatch,
        capsys,
        "--name",
        "aud-3",
        "--dataset",
        dataset,
        "--finding-schema",
        "audited_v1",
        "--cases",
        "all",
    )
    assert code != 0
    assert "fteval reproduce" not in out


def test_wrapper_audited_schema_requires_explicit_dataset(wrapper, monkeypatch, capsys):
    code, out, err = _wrap(
        wrapper, monkeypatch, capsys, "--name", "aud-4", "--finding-schema", "audited_v1", "--cases", "all"
    )
    assert code != 0 and "fteval reproduce" not in out


@pytest.mark.parametrize("revision", [None, "main", SHA[:7], SHA + "0", SHA.upper(), "g" * 40])
def test_wrapper_custom_model_requires_immutable_revision(wrapper, monkeypatch, capsys, revision):
    extra = ["--revision", revision] if revision else []
    code, out, err = _wrap(wrapper, monkeypatch, capsys, "--name", "m-1", "--model", "ORG/custom", *extra)
    assert code != 0 and "fteval reproduce" not in out


def test_wrapper_custom_model_with_pinned_revision_accepted(wrapper, monkeypatch, capsys):
    code, out, err = _wrap(wrapper, monkeypatch, capsys, "--name", "m-2", "--model", "ORG/custom", "--revision", SHA)
    assert code == 0, err
    (argv,) = _reproduce_lines(out)
    assert argv[argv.index("--model") + 1] == "ORG/custom" and argv[argv.index("--revision") + 1] == SHA


@pytest.mark.parametrize(
    "name",
    [
        "a b",
        "a;b",
        "a$(id)",
        "a`id`",
        "a'b",
        'a"b',
        "a|b",
        "a&b",
        "a\nb",
        "../x",
        "a/../b",
        "/abs",
        "a/b",
        "..",
        ".",
        "",
        "-flag",
        "a\\b",
        "a*b",
    ],
)
def test_wrapper_rejects_unsafe_run_names(wrapper, monkeypatch, capsys, name):
    code, out, err = _wrap(wrapper, monkeypatch, capsys, "--name", name)
    assert code != 0 and "fteval reproduce" not in out


@pytest.mark.parametrize("version", ["a b", "a;b", "$(id)", "../x", "a/b"])
def test_wrapper_rejects_unsafe_version_names(wrapper, monkeypatch, capsys, version):
    code, out, err = _wrap(wrapper, monkeypatch, capsys, "--name", "ok-name", "--version", version)
    assert code != 0 and "fteval reproduce" not in out


def test_wrapper_accepts_ordinary_run_names(wrapper, monkeypatch, capsys):
    for name in ("pilot-base-10", "official_sft.v2"):
        code, out, err = _wrap(wrapper, monkeypatch, capsys, "--name", name)
        assert code == 0, err
        assert f"fund-terms-review/fteval-jobs/{name}" in out


def test_wrapper_all_cases_allowed_without_case_file_only_for_audited(wrapper, monkeypatch, capsys):
    code, out, err = _wrap(
        wrapper,
        monkeypatch,
        capsys,
        "--name",
        "aud-5",
        "--dataset",
        AUDITED,
        "--finding-schema",
        "audited_v1",
        "--cases",
        "all",
    )
    assert code == 0, err
    # Legacy default data must still use a case file under subsets/.
    code, out, err = _wrap(wrapper, monkeypatch, capsys, "--name", "leg-1", "--cases", "all")
    assert code != 0


def test_wrapper_preserves_default_run(wrapper, monkeypatch, capsys):
    code, out, err = _wrap(
        wrapper, monkeypatch, capsys, "--name", "pilot-base-10", "--cases", "subsets/pilot-10.txt", "--seeds", "0"
    )
    assert code == 0, err
    (argv,) = _reproduce_lines(out)
    assert argv == [
        "--name",
        "base",
        "--out",
        "run",
        "--cases",
        "subsets/pilot-10.txt",
        "--seeds",
        "0",
        "--max-tokens",
        "16384",
        "--concurrency",
        "32",
    ]
    for flag in ("--finding-schema", "--dataset", "--model", "--revision"):
        assert flag not in argv


def test_wrapper_default_adapter_run_unchanged(wrapper, monkeypatch, capsys):
    code, out, err = _wrap(
        wrapper,
        monkeypatch,
        capsys,
        "--name",
        "official-sft",
        "--version",
        "sft",
        "--adapter-repo",
        "ORG/AD",
        "--adapter-revision",
        SHA,
    )
    assert code == 0, err
    (argv,) = _reproduce_lines(out)
    assert argv[:6] == ["--name", "sft", "--adapter-repo", "ORG/AD", "--adapter-revision", SHA]
    assert "--finding-schema" not in argv


def test_mixed_gold_schema_stops_before_inference(tmp_path):
    rows, data = _data(tmp_path, 1)
    rows[0]["messages"][1]["content"] = json.dumps({"overall": "not_approvable", "findings": [{"type": "conflict"}]})
    data.write_text(json.dumps(rows[0]) + "\n")
    p = _run(
        [
            "--out",
            str(tmp_path / "run"),
            "--dataset",
            str(data),
            "--cases",
            "all",
            "--finding-schema",
            "audited_v1",
            "--base-url",
            "http://127.0.0.1:9/v1",
        ]
    )
    assert p.returncode and "finding schema" in p.stderr
    assert not (tmp_path / "run" / "config" / "eval.yaml").exists()


def test_no_legacy_job_with_audited_labels(wrapper, monkeypatch, capsys):
    from fteval.reproduce import DATASET  # noqa: PLC0415

    code, out, err = _wrap(
        wrapper,
        monkeypatch,
        capsys,
        "--name",
        "legacy",
        "--dataset",
        DATASET,
        "--finding-schema",
        "audited_v1",
        "--cases",
        "all",
    )
    assert code and "fteval reproduce" not in out
