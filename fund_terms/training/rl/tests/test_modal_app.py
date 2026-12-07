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
