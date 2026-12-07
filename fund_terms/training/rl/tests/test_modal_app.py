# SPDX-License-Identifier: Apache-2.0
"""Review round 2 on the Modal wrapper: H2 (scoring image), M4/M5/M7 (required pins and confirmations)."""
import re
from pathlib import Path

import pytest

modal_app = pytest.importorskip("modal_app")
SOURCE = Path(modal_app.__file__).read_text(encoding="utf-8")


def test_cpu_scoring_image_is_the_released_halo_image_without_a_pip_install():
    assert "halo_cpu_image = modal.Image.from_registry(TRAIN_IMAGE)" in SOURCE
    assert modal_app.TRAIN_IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    code = re.sub(r'""".*?"""|#[^\n]*', "", SOURCE, flags=re.S)
    assert "debian_slim" not in code and "pip install -e" not in code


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
