# SPDX-License-Identifier: Apache-2.0
"""Review round 2 on the Modal wrapper: H2 (scoring image), M4/M5/M7 (required pins and confirmations)."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

modal_app = pytest.importorskip("modal_app")
SOURCE = Path(modal_app.__file__).read_text(encoding="utf-8")


def test_cpu_scoring_image_is_the_released_halo_image_without_a_pip_install():
    assert "halo_cpu_image = modal.Image.from_registry(TRAIN_IMAGE)" in SOURCE
    assert modal_app.TRAIN_IMAGE == (
        "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
    )
    code = re.sub(r'""".*?"""|#[^\n]*', "", SOURCE, flags=re.S)
    assert "debian_slim" not in code and "pip install -e" not in code


def test_train_runs_on_eight_b200s_and_rollouts_on_one_h100():
    assert 'gpu="B200:8"' in SOURCE and 'gpu="H100"' in SOURCE
    assert modal_app.TRAIN_GPUS == 8


def test_the_vllm_flags_are_the_evals_and_carry_no_tool_parser():
    flags = modal_app.VLLM_COMMAND
    assert "--max-model-len" in flags and "262144" in flags and "--enable-prefix-caching" in flags
    assert "--reasoning-parser" in flags and "nemotron_v3" in flags and "--trust-remote-code" in flags
    assert not {"--enable-auto-tool-choice", "--tool-call-parser", "--tensor-parallel-size"} & set(flags)


def test_the_score_step_expects_the_two_policies_by_default():
    import inspect

    assert inspect.signature(modal_app.score._raw_f_).parameters["expected_policies"].default == 2
    assert "policies: int = 2" in SOURCE


def test_rollouts_use_the_public_halo_vllm_image_without_a_pip_install():
    assert modal_app.VLLM_IMAGE == (
        "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
    )
    code = re.sub(r'""".*?"""|#[^\n]*', "", SOURCE, flags=re.S)
    assert ".pip_install(" not in code


def entrypoint(**kwargs):
    main = modal_app.main
    return (getattr(main, "raw_f", None) or main)(**kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(step="rollouts", pilot=True, cases_sha256="a" * 64), "--revision"),
        (dict(step="rollouts", pilot=True, revision="ckpt-1"), "--cases-sha256"),
        (dict(step="score", pilot=True, cases_sha256="a" * 64), "--active-policies"),
        (dict(step="all", pilot=True, revision="ckpt-1", cases_sha256="a" * 64), "--active-policies"),
    ],
)
def test_entrypoint_refuses_missing_pins_and_confirmations(kwargs, message):
    with pytest.raises(SystemExit, match=message):
        entrypoint(**kwargs)


def test_rollout_and_score_signatures_carry_the_pins():
    import inspect

    rollouts = inspect.signature(modal_app.rollouts._raw_f_)
    assert rollouts.parameters["revision"].default is inspect.Parameter.empty
    assert rollouts.parameters["cases_sha256"].default is inspect.Parameter.empty
    score = inspect.signature(modal_app.score._raw_f_)
    assert score.parameters["active_policies"].default is inspect.Parameter.empty
    assert score.parameters["cases_sha256"].default is inspect.Parameter.empty


# ------------------------------------------------------------------ round 3 (M3, H5): one generation, a verified export


def test_entrypoint_refuses_an_unknown_arm():
    with pytest.raises(SystemExit, match="--arm"):
        entrypoint(step="train", arm="c", pilot=True)


def test_train_resolves_the_generation_once_and_checks_the_export_digest():
    import inspect

    params = inspect.signature(modal_app.train._raw_f_).parameters
    assert "generation" in params and "groups" in params
    body = inspect.getsource(modal_app.train._raw_f_)
    assert "resolve_generation(groups)" in body and "check_export(report.get" in body and "generation.json" in body


def test_score_takes_the_expected_digest_from_the_release_sums_and_returns_the_generation():
    import inspect

    body = inspect.getsource(modal_app.score._raw_f_)
    assert "RELEASE_SUMS" in body and '"--release-sums"' in body and '"--export-dir"' in body
    assert "--allow-unverified" not in body and "resolve_generation(out_dir)" in body


# ------------------------------------------------------------------ round 6 (#4): input rollout tag vs output tag


def test_a_per_policy_pass_reads_the_shared_rollouts_and_writes_under_its_own_tag(monkeypatch):
    calls = {}

    def fake_score(*args, **kwargs):
        calls["score"] = args
        return "/vol/rl/groups/policy-a/generations/g1"

    monkeypatch.setattr(modal_app.score, "remote", fake_score, raising=False)
    entrypoint(step="score", pilot=True, tag="policy-a", rollouts_tag="pilot", cases_sha256="a" * 64,
               active_policies=1, policies=1)
    cases, rollouts_path, tag = calls["score"][:3]
    assert rollouts_path.endswith("/rollouts/pilot.jsonl")
    assert tag == "policy-a"


def test_without_a_rollouts_tag_the_tag_names_both(monkeypatch):
    calls = {}
    monkeypatch.setattr(modal_app.score, "remote", lambda *a, **k: calls.setdefault("score", a) and "/g", raising=False)
    entrypoint(step="score", pilot=True, tag="v3", cases_sha256="a" * 64, active_policies=3)
    assert calls["score"][1].endswith("/rollouts/v3.jsonl") and calls["score"][2] == "v3"


def test_rollouts_step_writes_the_rollouts_tag_file(monkeypatch):
    calls = {}
    monkeypatch.setattr(modal_app.rollouts, "remote", lambda *a, **k: calls.setdefault("r", a) and "ok", raising=False)
    entrypoint(step="rollouts", pilot=True, tag="policy-a", rollouts_tag="pilot", revision="r", cases_sha256="a" * 64)
    assert calls["r"][1].endswith("/rollouts/pilot.jsonl")


@pytest.mark.parametrize("step", ["rollouts", "all"])
def test_entrypoint_passes_frozen_list_and_original_train_pin(monkeypatch, step):
    calls = []
    monkeypatch.setattr(modal_app.rollouts, "remote", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(modal_app.score, "remote", lambda *a: "/groups")
    monkeypatch.setattr(modal_app.train, "remote", lambda *a: "/trained")
    entrypoint(step=step, pilot=True, revision="r", cases_sha256="a" * 64,
               active_policies=3, case_ids="fund_terms/ids.txt")
    [(args, kwargs)] = calls
    assert args[0] == modal_app.CASES_FILE
    assert args[6] == "a" * 64
    assert kwargs["case_ids"] == "fund_terms/ids.txt"


@pytest.mark.parametrize(
    "case_ids,expected",
    [
        ("fund_terms/ids.txt", "/repo/fund_terms/ids.txt"),
        ("/repo/fund_terms/ids.txt", "/repo/fund_terms/ids.txt"),
        ("/vol/rl/cases/ids.txt", "/vol/rl/cases/ids.txt"),
        ("", None),
    ],
)
def test_rollouts_forwards_optional_case_ids_to_collector(monkeypatch, case_ids, expected):
    commands = []
    server = SimpleNamespace(terminate=lambda: None, wait=lambda **kwargs: None)
    monkeypatch.setattr(modal_app.subprocess, "Popen", lambda *a, **k: server)
    monkeypatch.setattr(modal_app, "_mkdirs", lambda *a: None)
    monkeypatch.setattr(modal_app, "_wait_for_server", lambda *a: None)
    monkeypatch.setattr(modal_app, "_run", lambda command, cwd: commands.append(command))
    monkeypatch.setattr(modal_app.volume, "commit", lambda: None)
    kwargs = {"case_ids": case_ids} if case_ids else {}
    modal_app.rollouts._raw_f_(modal_app.CASES_FILE, "/out", 8, 4, 0, "r", "a" * 64, **kwargs)
    [command] = commands
    assert command[command.index("--cases") + 1] == modal_app.CASES_FILE
    assert command[command.index("--cases-sha256") + 1] == "a" * 64
    if expected is None:
        assert "--case-ids" not in command
    else:
        assert command[command.index("--case-ids") + 1] == expected


def test_score_drops_groups_equal_in_both_arms():
    import inspect

    body = inspect.getsource(modal_app.score._raw_f_)
    assert '"--drop-equal-groups"' in body


def test_the_memory_test_can_keep_equal_reward_groups():
    import inspect

    body = inspect.getsource(modal_app.score._raw_f_)
    assert "keep_equal_groups" in body and '"--drop-equal-groups"' in body
    main_src = inspect.getsource(inspect.getmodule(modal_app.score._raw_f_)).split("def main(", 1)[1]
    assert "keep_equal_groups: bool = False" in main_src.split(") -> None:", 1)[0]
