# SPDX-License-Identifier: Apache-2.0
"""Review round 2: M9 (unequal-reward guard after holdout and rank trimming) and M8 (parameter-change check)."""
import pytest

import arm_guard

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")


def report(kept, unequal, group_size=4):
    return {"kept": kept, "group_size": group_size, "unequal_reward_groups": {"arm_a": unequal, "arm_b": unequal}}


def test_seven_groups_on_eight_ranks_use_24_of_28_rows():
    outlook = arm_guard.training_outlook(7, 7, group_size=4, test_size=None, dp=8)
    assert (outlook["rows"], outlook["rows_used"], outlook["rows_lost"]) == (28, 24, 4)
    assert outlook["min_unequal_groups_trained"] == 3


def test_holdout_and_trimmed_rows_count_against_the_unequal_groups():
    outlook = arm_guard.training_outlook(7, 3, group_size=4, test_size=0.05, dp=8)
    assert outlook["held_out_groups"] == 1 and outlook["train_groups"] == 6 and outlook["rows_used"] == 24
    assert outlook["min_unequal_groups_trained"] == 2
    with pytest.raises(SystemExit, match="no group is guaranteed"):
        arm_guard.check_arm_can_learn(report(7, 1), "a", test_size=0.05, dp=8)  # the one unequal group may be held out


def test_too_few_rows_for_the_ranks_is_refused():
    with pytest.raises(SystemExit, match="no batch"):
        arm_guard.check_arm_can_learn(report(1, 1), "b", test_size=None, dp=8)  # 4 rows, 8 ranks


def test_pilot_without_a_split_passes_with_enough_unequal_groups():
    assert arm_guard.check_arm_can_learn(report(8, 6), "a", test_size=None, dp=8)["min_unequal_groups_trained"] == 6


def write(path, tensors):
    path.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(tensors, str(path / "model.safetensors"))
    return path


def tensors(scale=1.0):
    return {
        "backbone.layers.1.mixer.experts.0.up_proj.weight": torch.ones(2, 3) * scale,
        "backbone.layers.1.mixer.experts.0.down_proj.weight": torch.ones(3, 2),
        "backbone.embeddings.weight": torch.ones(4, 2),
    }


def test_require_change_passes_when_a_routed_expert_moves(tmp_path):
    import param_check

    base, trained = write(tmp_path / "base", tensors()), write(tmp_path / "trained", tensors(2.0))
    rep = param_check.require_change(base, trained, select=lambda k: ".experts." in k)
    assert rep["checked"] == 2 and rep["changed"] == 1 and rep["unchanged"] == 1


def test_identical_checkpoints_fail_the_change_check(tmp_path):
    import param_check

    base, trained = write(tmp_path / "base", tensors()), write(tmp_path / "trained", tensors())
    with pytest.raises(SystemExit, match="did not change"):
        param_check.require_change(base, trained)


def test_missing_key_shape_and_nonfinite_are_refused(tmp_path):
    import param_check

    base = write(tmp_path / "base", tensors())
    missing = tensors(2.0)
    del missing["backbone.layers.1.mixer.experts.0.down_proj.weight"]
    with pytest.raises(SystemExit, match="missing"):
        param_check.require_change(base, write(tmp_path / "t1", missing))
    reshaped = {**tensors(2.0), "backbone.embeddings.weight": torch.ones(2, 2)}
    with pytest.raises(SystemExit, match="changed shape"):
        param_check.require_change(base, write(tmp_path / "t2", reshaped))
    broken = tensors(2.0)
    broken["backbone.layers.1.mixer.experts.0.up_proj.weight"][0, 0] = float("nan")
    with pytest.raises(SystemExit, match="not finite"):
        param_check.require_change(base, write(tmp_path / "t3", broken))
    with pytest.raises(SystemExit, match="no tensor matched"):
        param_check.require_change(base, write(tmp_path / "t4", tensors(2.0)), select=lambda k: "nothing" in k)


def test_latest_checkpoint_picks_the_highest_step(tmp_path):
    import param_check

    write(tmp_path / "checkpoint-3", tensors())
    write(tmp_path / "checkpoint-12", tensors())
    assert param_check.latest_checkpoint(tmp_path).name == "checkpoint-12"
    assert param_check.latest_checkpoint(tmp_path / "empty") is None
