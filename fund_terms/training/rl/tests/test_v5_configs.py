# SPDX-License-Identifier: Apache-2.0
"""The V5 arm configs and the step/save arithmetic of the selected round (review findings 3, 6, 10, 11)."""
from pathlib import Path

import pytest
import yaml

import arm_guard

CONFIG = Path(__file__).resolve().parents[1] / "config"


def spec(arm):
    return yaml.safe_load((CONFIG / f"grpo_arm_{arm}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("arm", ["a", "b"])
def test_both_arms_carry_the_v5_settings(arm):
    values = spec(arm)
    assert values["learning_rate"] == 1.0e-5
    assert values["warmup_steps"] == 0  # LoRA B = 0 already starts at a zero delta
    assert values["kl_beta"] == 0.04
    assert values["min_log_prob"] == -1.0 and values["initial_min_log_prob"] == -1.0
    assert values["ep_buffer_backend"] == "legacy"  # the SFT run's backend at 92k tokens/rank
    assert values["generate_eval_examples"] is False
    assert "num_eval_examples" not in values
    assert values["drop_degenerate_groups"] is True
    assert values["save_steps"] == 6 and values["save_total_limit"] == 2


def test_the_selection_makes_every_save_step_and_keeps_both_saves():
    """96 groups per country x 2 = 192 groups x 4 rows = 768 rows; 8 GPUs x batch 1 x 8 accumulation = 64 rows/step."""
    steps = arm_guard.optimizer_steps(192, 4, dp=8, batch_size=1, gradient_accumulation_steps=8)
    values = spec("a")
    plan = arm_guard.save_plan(steps, values["save_steps"], values["save_total_limit"])
    assert steps == 12
    assert plan["saves"] == [6, 12] and plan["saves"][-1] == steps
    assert plan["rotated_out"] == [] and plan["kept"] == plan["saves"]


def test_the_readme_documents_the_current_selection_and_cpu_checks():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "--per-country 96" in text and "--per-country 500" not in text
    assert "cpu_checks" in text and "**/.env.*" in text and "memory=32768" in text
