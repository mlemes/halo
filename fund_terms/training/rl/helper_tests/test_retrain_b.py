# SPDX-License-Identifier: Apache-2.0
"""Black-box acceptance tests for ``fund_terms/training/rl/retrain_b.py`` (offline GRPO arm B replay).

CLI tests run the real script in a subprocess with no network, no credentials, a throwaway HOME and a
fake ``torchrun`` first on PATH that only records that it was called. No model weights are used.
"""

import ast
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import collect_rollouts
import pytest
import retrain_b

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "fund_terms/training/rl/retrain_b.py"

MODEL_REPO = "mlemes/ft-nemotron-sft-v6"
MODEL_REV = "27560260780bf961b216a5d77dfd0e6d53f9961b"
DATA_REPO = "gambitech/ft-nemotron-v6-measured-rl-public"
DATA_REV = "8ccd14050e9c23e176ddc813403f5bfaf7685d70"
GENERATION = "e4073dce280ce56b518c"


class Result:
    def __init__(self, proc, out, home, torchrun_log):
        self.proc, self.out, self.home, self.torchrun_log = (
            proc,
            out,
            home,
            torchrun_log,
        )

    @property
    def stdout(self):
        return self.proc.stdout

    @property
    def stderr(self):
        return self.proc.stderr

    @property
    def returncode(self):
        return self.proc.returncode

    @property
    def torchrun_calls(self):
        return self.torchrun_log.read_text().splitlines() if self.torchrun_log.exists() else []

    @property
    def home_files(self):
        return sorted(str(p) for p in self.home.rglob("*"))


def run_cli(tmp_path, *flags, out=None, with_out=True):
    """Run the CLI from the repo root. A missing script fails here, so a red run means "CLI missing"."""
    assert SCRIPT.is_file(), f"retrain_b.py is not implemented yet: {SCRIPT}"
    bin_dir, home = tmp_path / "bin", tmp_path / "home"
    bin_dir.mkdir(exist_ok=True)
    home.mkdir(exist_ok=True)
    log = tmp_path / "torchrun-calls.log"
    fake = bin_dir / "torchrun"
    fake.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexit 0\n')
    fake.chmod(0o755)
    out = tmp_path / "out" if out is None else out
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(home),
        "HF_HOME": str(home / "hf"),
        "HF_HUB_OFFLINE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    cmd = [sys.executable, "-B", str(SCRIPT.relative_to(ROOT))]
    if with_out:
        cmd += ["--out", str(out)]
    proc = subprocess.run(
        cmd + list(flags),
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        timeout=120,
    )
    return Result(proc, out, home, log)


def assert_rejected(res):
    assert res.returncode != 0, res.stdout
    assert res.torchrun_calls == [], "torchrun must not start after a rejection"
    assert "can't open file" not in res.stderr
    assert not (res.out / "config.yaml").exists()


# --------------------------------------------------------------------------- dry run


def test_dry_run_prints_pinned_plan_and_writes_nothing(tmp_path):
    res = run_cli(tmp_path, "--dry-run")
    text = res.stdout
    assert res.returncode == 0, res.stderr
    for pin in (MODEL_REPO, MODEL_REV, DATA_REPO, DATA_REV, GENERATION):
        assert pin in text
    assert "torchrun" in text and "--nproc_per_node=8" in text
    assert "scripts/training/grpo/offline.py" in text
    assert str(res.out) in text
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in text
    assert not res.out.exists()
    assert res.torchrun_calls == []


def test_dry_run_is_offline_and_leaves_no_cache(tmp_path):
    """HF_HUB_OFFLINE=1 and an empty HOME: any snapshot_download or cache write would fail or show up."""
    res = run_cli(tmp_path, "--dry-run")
    assert res.returncode == 0, res.stderr
    assert res.home_files == []
    assert [p.name for p in tmp_path.iterdir() if p.name not in {"bin", "home"}] == []


def test_dry_run_needs_no_credentials_and_logs_nothing_remote(tmp_path):
    res = run_cli(tmp_path, "--dry-run")
    assert res.returncode == 0, res.stderr
    low = res.stdout.lower()
    assert "report_to" in low and "none" in low
    for word in ("trackio", "wandb", "push_to_hub", "modal"):
        assert word not in low


def test_dry_run_and_prepare_only_are_exclusive(tmp_path):
    res = run_cli(tmp_path, "--dry-run", "--prepare-only")
    assert_rejected(res)
    assert not res.out.exists()


# --------------------------------------------------------------------------- fresh output


@pytest.mark.parametrize("mode", [[], ["--prepare-only"]])
def test_existing_out_is_rejected_untouched(tmp_path, mode):
    out = tmp_path / "taken"
    out.mkdir()
    (out / "keep.txt").write_text("keep")
    res = run_cli(tmp_path, *mode, out=out)
    assert_rejected(res)
    assert [p.name for p in out.iterdir()] == ["keep.txt"]
    assert (out / "keep.txt").read_text() == "keep"


def test_existing_file_as_out_is_rejected(tmp_path):
    out = tmp_path / "file-out"
    out.write_text("keep")
    res = run_cli(tmp_path, "--prepare-only", out=out)
    assert res.returncode != 0
    assert res.torchrun_calls == []
    assert out.read_text() == "keep"


@pytest.mark.parametrize("mode", [[], ["--prepare-only"]])
def test_out_inside_repo_is_rejected_before_any_write(tmp_path, mode):
    out = ROOT / f"retrain-b-test-{uuid.uuid4().hex}" / "nested"
    try:
        res = run_cli(tmp_path, *mode, out=out)
        assert_rejected(res)
        assert not out.parent.exists()
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


# --------------------------------------------------------------------------- corrupt local inputs


def _model_dir(tmp_path, files):
    path = tmp_path / "sft"
    path.mkdir()
    for name, content in files.items():
        (path / name).write_text(content)
    return path


def _data_dir(tmp_path, files):
    path = tmp_path / "inputs"
    path.mkdir()
    for name, content in files.items():
        (path / name).write_text(content)
    return path


GOOD_LOOKING = {
    "arm_a.jsonl": '{"prompt": "a"}\n',
    "arm_b.jsonl": '{"prompt": "b"}\n',
    "report.json": json.dumps({"generation": GENERATION}),
}

CORRUPT_DATA = {
    "empty": {},
    "missing_arm_b": {k: v for k, v in GOOD_LOOKING.items() if k != "arm_b.jsonl"},
    "missing_report": {k: v for k, v in GOOD_LOOKING.items() if k != "report.json"},
    "report_not_json": {**GOOD_LOOKING, "report.json": "{not json"},
    "report_wrong_generation": {
        **GOOD_LOOKING,
        "report.json": json.dumps({"generation": "0" * 20}),
    },
    "report_not_object": {**GOOD_LOOKING, "report.json": "[]"},
    "arm_b_not_json": {**GOOD_LOOKING, "arm_b.jsonl": "garbage\n"},
    "arm_b_empty": {**GOOD_LOOKING, "arm_b.jsonl": ""},
    "tampered_arm_b": {**GOOD_LOOKING, "arm_b.jsonl": '{"prompt": "tampered"}\n'},
}


@pytest.mark.parametrize("mode", [[], ["--prepare-only"]])
@pytest.mark.parametrize("name", sorted(CORRUPT_DATA))
def test_corrupt_data_dir_rejected_before_torchrun(tmp_path, name, mode):
    data = _data_dir(tmp_path, CORRUPT_DATA[name])
    model = _model_dir(tmp_path, {"config.json": "{}"})
    res = run_cli(tmp_path, *mode, "--model-dir", str(model), "--data-dir", str(data))
    assert_rejected(res)


CORRUPT_MODEL = {
    "empty": {},
    "config_not_json": {"config.json": "{not json"},
    "weights_truncated": {"config.json": "{}", "model.safetensors": "truncated"},
    "wrong_digest_export": {
        "config.json": "{}",
        "model.safetensors.index.json": "{}",
        "export.sha256": "0" * 64,
    },
}


@pytest.mark.parametrize("mode", [[], ["--prepare-only"]])
@pytest.mark.parametrize("name", sorted(CORRUPT_MODEL))
def test_corrupt_model_dir_rejected_before_torchrun(tmp_path, name, mode):
    model = _model_dir(tmp_path, CORRUPT_MODEL[name])
    data = _data_dir(tmp_path, GOOD_LOOKING)
    res = run_cli(tmp_path, *mode, "--model-dir", str(model), "--data-dir", str(data))
    assert_rejected(res)


@pytest.mark.parametrize("mode", [[], ["--prepare-only"]])
def test_missing_local_dirs_rejected_before_torchrun(tmp_path, mode):
    res = run_cli(
        tmp_path,
        *mode,
        "--model-dir",
        str(tmp_path / "nope-m"),
        "--data-dir",
        str(tmp_path / "nope-d"),
    )
    assert_rejected(res)


@pytest.mark.parametrize("flag", ["--model-dir", "--data-dir"])
def test_local_input_flags_come_as_a_pair_or_default_to_pinned(tmp_path, flag):
    """With only one local input given and the other missing offline, nothing may be trained."""
    only = tmp_path / "only"
    only.mkdir()
    res = run_cli(tmp_path, "--prepare-only", flag, str(only))
    assert_rejected(res)


def test_default_prepare_only_offline_fails_without_training_or_cache(tmp_path):
    """No local inputs and no network: the pinned download cannot happen, and nothing may train."""
    res = run_cli(tmp_path, "--prepare-only")
    assert_rejected(res)


# --------------------------------------------------------------------------- source contract


def test_source_has_no_modal_import_and_uses_existing_guards():
    text = (
        SCRIPT.read_text(encoding="utf-8") if SCRIPT.is_file() else pytest.fail("retrain_b.py is not implemented yet")
    )
    for node in ast.walk(ast.parse(text)):
        names = (
            [a.name for a in node.names]
            if isinstance(node, ast.Import)
            else ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        )
        assert not any(n.split(".")[0] in {"modal"} or n == "modal_app" for n in names)
    assert "launch_specs" in text and "monitored_train" in text and "TORCHRUN_ENV" in text
    assert "snapshot_download" in text
    assert "scripts/training/grpo/offline.py" in text


def test_sft_retrain_audited_flag_is_preserved():
    text = (ROOT / "fund_terms/training/sft/retrain.py").read_text(encoding="utf-8")
    assert '"--audited"' in text


def test_export_digest_ignores_hub_card_but_rejects_extra_weights(tmp_path, monkeypatch):
    name = "model.safetensors"
    monkeypatch.setattr(retrain_b, "MODEL_FILES", (name,))
    (tmp_path / name).write_bytes(b"tiny export")
    monkeypatch.setattr(retrain_b, "EXPORT_DIGEST", collect_rollouts.export_digest(tmp_path))
    (tmp_path / "README.md").write_text("HF model card")
    (tmp_path / "LICENSE").write_text("license")
    (tmp_path / "NOTICE").write_text("attribution")
    retrain_b._check_model(tmp_path)
    (tmp_path / "other.safetensors").write_bytes(b"unreviewed")
    with pytest.raises(SystemExit, match="extra"):
        retrain_b._check_model(tmp_path)


def test_prepare_validates_launch_pins_before_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(retrain_b, "EXPORT_DIGEST", "mismatched")
    monkeypatch.setattr(retrain_b, "_resolve_data", lambda _args: pytest.fail("download before release check"))
    with pytest.raises(SystemExit, match="export_digest"):
        retrain_b.main(["--prepare-only", "--out", str(tmp_path / "run")])
