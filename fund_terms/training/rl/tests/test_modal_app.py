# SPDX-License-Identifier: Apache-2.0
"""Review round 2 on the Modal wrapper: H2 (scoring image), M4/M5/M7 (required pins and confirmations)."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

modal_app = pytest.importorskip("modal_app")
SOURCE = Path(modal_app.__file__).read_text(encoding="utf-8")


def test_the_cpu_image_is_the_released_halo_image_without_a_pip_install():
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


def test_the_score_step_refuses_with_the_local_merge_instructions():
    """V3/V4 arm B needs one flag per policy per completion; the scalar scorer gives one reward, so the step refuses."""
    with pytest.raises(SystemExit) as raised:
        modal_app.score()
    message = str(raised.value)
    for phrase in ("bad_flags", "build_groups.py merge", "--case-ids", "modal volume put", "/vol/rl/groups/"):
        assert phrase in message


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
    ],
)
def test_entrypoint_refuses_missing_pins(kwargs, message):
    with pytest.raises(SystemExit, match=message):
        entrypoint(**kwargs)


def test_the_score_step_refuses_before_launching_anything(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the score step must not launch a container")

    monkeypatch.setattr(modal_app.rollouts, "remote", forbidden, raising=False)
    monkeypatch.setattr(modal_app.groups_generation, "remote", forbidden, raising=False)
    monkeypatch.setattr(modal_app.train, "remote", forbidden, raising=False)
    with pytest.raises(SystemExit, match="bad_flags"):
        entrypoint(step="score", pilot=True)


def test_the_rollouts_signature_carries_the_pins():
    import inspect

    rollouts = inspect.signature(modal_app.rollouts._raw_f_)
    assert rollouts.parameters["revision"].default is inspect.Parameter.empty
    assert rollouts.parameters["cases_sha256"].default is inspect.Parameter.empty


# ------------------------------------------------------------------ round 3 (M3, H5): one generation, a verified export


def test_entrypoint_refuses_an_unknown_arm():
    with pytest.raises(SystemExit, match="--arm"):
        entrypoint(step="train", arm="c", pilot=True)


def test_train_resolves_the_generation_once_and_the_cpu_function_checks_the_export():
    import inspect

    params = inspect.signature(modal_app.train._raw_f_).parameters
    assert "generation" in params and "groups" in params
    body = inspect.getsource(modal_app.train._raw_f_)
    assert "resolve_generation(groups)" in body and "generation.json" in body
    checks = inspect.getsource(modal_app.cpu_checks._raw_f_)
    assert "check_export(report.get" in checks and "require_change" in checks


def test_the_module_documents_the_local_merge_and_the_upload():
    assert "build_groups.py merge --case-ids" in SOURCE
    assert "modal volume put ft-rl <groups root> rl/groups/<tag>" in SOURCE


# ------------------------------------------------------------------ round 6 (#4): input rollout tag vs output tag


def test_a_collector_pass_reads_the_shared_rollouts_under_its_own_tag(monkeypatch):
    calls = []
    monkeypatch.setattr(modal_app.rollouts, "remote", lambda *a, **k: calls.append(a) or "ok")
    entrypoint(step="rollouts", pilot=True, tag="policy-a", rollouts_tag="pilot", revision="r", cases_sha256="a" * 64)
    [args] = calls
    assert args[1].endswith("/rollouts/pilot.jsonl")


def test_without_a_rollouts_tag_the_tag_names_the_rollouts_file(monkeypatch):
    calls = []
    monkeypatch.setattr(modal_app.rollouts, "remote", lambda *a, **k: calls.append(a) or "ok")
    entrypoint(step="rollouts", pilot=True, tag="v3", revision="r", cases_sha256="a" * 64)
    [args] = calls
    assert args[1].endswith("/rollouts/v3.jsonl")


def test_rollouts_step_writes_the_rollouts_tag_file(monkeypatch):
    calls = {}
    monkeypatch.setattr(modal_app.rollouts, "remote", lambda *a, **k: calls.setdefault("r", a) and "ok", raising=False)
    entrypoint(step="rollouts", pilot=True, tag="policy-a", rollouts_tag="pilot", revision="r", cases_sha256="a" * 64)
    assert calls["r"][1].endswith("/rollouts/pilot.jsonl")


def test_entrypoint_passes_frozen_list_and_original_train_pin(monkeypatch):
    calls = []
    monkeypatch.setattr(modal_app.rollouts, "remote", lambda *a, **k: calls.append((a, k)))
    entrypoint(step="rollouts", pilot=True, revision="r", cases_sha256="a" * 64, case_ids="fund_terms/ids.txt")
    [(args, kwargs)] = calls
    assert args[0] == modal_app.CASES_FILE
    assert args[6] == "a" * 64
    assert kwargs["case_ids"] == "fund_terms/ids.txt"


def test_all_refuses_before_starting_rollouts(monkeypatch):
    calls = []
    monkeypatch.setattr(modal_app.rollouts, "remote", lambda *a, **k: calls.append(a) or "ok")
    with pytest.raises(SystemExit, match="bad_flags"):
        entrypoint(step="all", pilot=True, revision="r", cases_sha256="a" * 64)
    assert calls == []


def test_train_does_not_require_rollout_case_count(monkeypatch):
    calls = []
    monkeypatch.setattr(modal_app.groups_generation, "remote", lambda *a, **k: calls.append(("generation", a)) or "g")
    monkeypatch.setattr(modal_app.cpu_checks, "remote", lambda *a, **k: calls.append(("cpu", a)) or {"ok": True})
    monkeypatch.setattr(modal_app.train, "remote", lambda *a, **k: calls.append(("train", a)) or "/attempt/out")
    entrypoint(step="train", tag="review", generation="g")
    assert calls[0] == ("generation", (f"{modal_app.DATA_DIR}/groups/review",))
    assert calls[1][0] == "cpu" and calls[1][1][0] == "export"
    assert calls[2][0] == "train"
    assert calls[3][0] == "cpu" and calls[3][1][0] == "params"


def test_train_rejects_a_generation_with_a_stale_reward_spec():
    import inspect

    body = inspect.getsource(modal_app.train._raw_f_)
    assert 'report.get("reward") != soft_reward.reward_spec()' in body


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
    reloads = []
    server = SimpleNamespace(terminate=lambda: None, wait=lambda **kwargs: None)
    monkeypatch.setattr(modal_app.subprocess, "Popen", lambda *a, **k: server)
    monkeypatch.setattr(modal_app, "_mkdirs", lambda *a: None)
    monkeypatch.setattr(modal_app, "_wait_for_server", lambda *a: None)
    monkeypatch.setattr(modal_app, "_run", lambda command, cwd: commands.append(command))
    monkeypatch.setattr(modal_app.volume, "reload", lambda: reloads.append(True))
    monkeypatch.setattr(modal_app.volume, "commit", lambda: None)
    kwargs = {"case_ids": case_ids} if case_ids else {}
    modal_app.rollouts._raw_f_(modal_app.CASES_FILE, "/out", 8, 4, 0, "r", "a" * 64, **kwargs)
    assert reloads == [True]
    [command] = commands
    assert command[command.index("--cases") + 1] == modal_app.CASES_FILE
    assert command[command.index("--cases-sha256") + 1] == "a" * 64
    if expected is None:
        assert "--case-ids" not in command
    else:
        assert command[command.index("--case-ids") + 1] == expected


def test_the_merge_that_prices_the_arms_is_local():
    """The arms are merged on the machine that holds the flags rows; no Modal step prices them."""
    assert "def score() -> str:" in SOURCE
    assert "secrets=[modal.Secret.from_name(\"whitecircle\")]" not in SOURCE


def test_memtest_requires_pilot_and_forwards_to_params_check(monkeypatch):
    with pytest.raises(SystemExit, match="--memtest requires --pilot"):
        entrypoint(step="train", arm="a", pilot=False, memtest=True)

    calls = []
    monkeypatch.setattr(modal_app.groups_generation, "remote", lambda *a, **k: "g")
    monkeypatch.setattr(modal_app.cpu_checks, "remote", lambda *a, **k: calls.append((a, k)) or {"ok": True})
    monkeypatch.setattr(modal_app.train, "remote", lambda *a, **k: "/attempt/out")
    entrypoint(step="train", arm="a", pilot=True, memtest=True, tag="memtest")
    assert calls[0][0][0] == "export" and calls[0][1]["pilot"] is True
    assert calls[1][0][0] == "params" and calls[1][1]["memtest"] is True
