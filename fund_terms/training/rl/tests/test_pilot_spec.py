# SPDX-License-Identifier: Apache-2.0
"""The pilot copy of an arm config trains on all eight groups: no warmup, no held-out split, no evaluation."""
from pathlib import Path

import pytest
import yaml

modal_app = pytest.importorskip("modal_app")
CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.mark.parametrize("arm", ["a", "b"])
def test_pilot_spec_keeps_every_group_in_training(arm):
    spec = yaml.safe_load((CONFIG / f"grpo_arm_{arm}.yaml").read_text())
    pilot = modal_app.pilot_spec(spec)
    assert pilot["warmup_steps"] == 0
    assert pilot["test_size"] is None
    assert pilot["eval_strategy"] == "no"
    assert "eval_steps" not in pilot and "num_eval_examples" not in pilot
    assert spec["test_size"] is None  # the checked-in config already trains on every group
    # the shakedown merges the longest prompts, which often score all-zero; Halo would drop them as degenerate
    assert pilot["drop_degenerate_groups"] is False and spec["drop_degenerate_groups"] is True
    assert {k: v for k, v in pilot.items() if k not in spec or spec[k] == v} == {
        k: v for k, v in spec.items() if k in pilot and pilot[k] == v
    }
