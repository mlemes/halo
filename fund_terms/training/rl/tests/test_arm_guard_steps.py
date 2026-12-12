# SPDX-License-Identifier: Apache-2.0
"""The run's step count and save rotation, and the pilot's degenerate-group sizing (review findings 2 and 3)."""
import pytest

import arm_guard


def report(kept, unequal, group_size=4, drop_degenerate_groups=False):
    return {"kept": kept, "group_size": group_size,
            "unequal_reward_groups": {"arm_a": unequal, "arm_b": unequal},
            "drop_degenerate_groups": drop_degenerate_groups}


def test_192_groups_make_exactly_twelve_steps_and_both_saves_survive():
    steps = arm_guard.optimizer_steps(192, 4, dp=8, batch_size=1, gradient_accumulation_steps=8)
    assert steps == 12
    plan = arm_guard.save_plan(steps, 6, 2)
    assert plan == {"saves": [6, 12], "kept": [6, 12], "rotated_out": []}
    assert plan["saves"][-1] == steps  # the final step is a save step
    assert plan["rotated_out"] == []  # save_total_limit 2 never deletes the midpoint save


def test_two_hundred_groups_would_rotate_the_midpoint_save_out():
    """200 groups are 13 steps: saves at 6, 12 and 13, and save_total_limit 2 deletes checkpoint-6 (the reason the
    selection is 192 groups, or save_steps 7 for 200)."""
    steps = arm_guard.optimizer_steps(200, 4, dp=8, batch_size=1, gradient_accumulation_steps=8)
    assert steps == 13
    assert arm_guard.save_plan(steps, 6, 2) == {"saves": [6, 12, 13], "kept": [12, 13], "rotated_out": [6]}
    assert arm_guard.save_plan(steps, 7, 2) == {"saves": [7, 13], "kept": [7, 13], "rotated_out": []}


def test_no_save_is_rotated_out_with_the_configured_limit():
    for groups in (192, 96):
        steps = arm_guard.optimizer_steps(groups, 4, dp=8, batch_size=1, gradient_accumulation_steps=8)
        plan = arm_guard.save_plan(steps, 6, 2)
        assert plan["rotated_out"] == [] and steps in plan["saves"]


def test_the_pilot_sizes_rows_from_the_unequal_groups_when_degenerate_ones_are_dropped():
    """Halo drops every all-equal group before its sampler with `drop_degenerate_groups`: 64 kept groups of which 2
    are unequal leave 2 groups (8 rows), not 64 groups (256 rows), so the guard must count 2."""
    outlook = arm_guard.training_outlook(64, 2, group_size=4, test_size=None, dp=8,
                                         drop_degenerate_groups=True)
    assert (outlook["train_groups"], outlook["rows"], outlook["rows_used"]) == (2, 8, 8)
    assert outlook["min_unequal_groups_trained"] == 2
    with pytest.raises(SystemExit, match="no batch"):
        arm_guard.check_arm_can_learn(report(64, 1), "a", test_size=None, dp=8, drop_degenerate_groups=True)
    assert arm_guard.check_arm_can_learn(report(64, 2), "a", test_size=None, dp=8,
                                         drop_degenerate_groups=True)["train_groups"] == 2
    # a stale/nonexistent `drop_degenerate_groups` key in report is NOT read as the default (B5)
    assert arm_guard.check_arm_can_learn(report(64, 2, drop_degenerate_groups=True), "a",
                                         test_size=None, dp=8)["train_groups"] == 64
    # without the drop, every kept group reaches the ranks and the guard sizes from them
    assert arm_guard.training_outlook(64, 2, group_size=4, test_size=None, dp=8)["train_groups"] == 64


def test_optimizer_steps_mirrors_multi_group_sampler_equalization_and_degenerate_drop():
    """B5: MultiGroupSampler equalizes ranks to (rows // dp) // batch_size and drops equal groups when configured."""
    # 193 groups x 4 = 772 rows -> 772 // 8 = 96 batches/rank -> ceil(96 / 8) = 12 steps (not 13)
    assert arm_guard.optimizer_steps(193, 4, dp=8, batch_size=1, gradient_accumulation_steps=8) == 12
    # 1 group x 4 = 4 rows over 8 ranks -> 0 batches/rank (Halo raises) -> 0 steps (not 1)
    assert arm_guard.optimizer_steps(1, 4, dp=8, batch_size=1, gradient_accumulation_steps=8) == 0
    # drop_degenerate_groups=True sizes rows from unequal groups
    assert arm_guard.optimizer_steps(192, 4, dp=8, batch_size=1, gradient_accumulation_steps=8,
                                     unequal=64, drop_degenerate_groups=True) == 4
    assert arm_guard.optimizer_steps(192, 4, dp=8, batch_size=1, gradient_accumulation_steps=8,
                                     unequal=64, drop_degenerate_groups=False) == 12
    assert arm_guard.optimizer_steps(192, 4, dp=8, batch_size=1, gradient_accumulation_steps=8,
                                     unequal=1, drop_degenerate_groups=True) == 0
