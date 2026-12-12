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
    assert outlook["min_unequal_groups_trained"] == 7  # ranks 0-3 hold one group each; a group loses at most one row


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


# ------------------------------------------------------------------ round 3 (M6): Halo's sampler geometry


def test_seven_groups_on_eight_ranks_with_one_unequal_group_still_trains():
    """Ranks 0-3 hold exactly one group each and drop one row; a group lives in one rank, so it loses at most one of
    its (at least two) rows with a nonzero advantage. Seven groups of four, eight ranks, no holdout."""
    outlook = arm_guard.check_arm_can_learn(report(7, 1), "a", test_size=None, dp=8)
    assert outlook["max_groups_removable"] == 0 and outlook["min_unequal_groups_trained"] == 1


def test_a_group_spread_over_ranks_that_each_trim_a_row_can_lose_its_gradient():
    """Nine groups on eight ranks: ranks of five rows trim one row, and a group spanning two of them can lose both
    of its nonzero-advantage rows, so a lone unequal group is not guaranteed to survive."""
    assert arm_guard.max_groups_removable(9, 4, dp=8, batch_size=1) >= 1
    with pytest.raises(SystemExit, match="no group is guaranteed"):
        arm_guard.check_arm_can_learn(report(9, 1), "a", test_size=None, dp=8)


def test_the_old_true_refusals_still_refuse():
    with pytest.raises(SystemExit, match="no batch"):
        arm_guard.check_arm_can_learn(report(1, 1), "b", test_size=None, dp=8)
    with pytest.raises(SystemExit, match="no group is guaranteed"):
        arm_guard.check_arm_can_learn(report(7, 1), "a", test_size=0.05, dp=8)  # the one unequal group may be held out
    with pytest.raises(SystemExit, match="no group is guaranteed"):
        arm_guard.check_arm_can_learn(report(8, 0), "a", test_size=None, dp=8)  # nothing unequal at all


def test_no_rank_drops_when_the_rows_divide_evenly():
    assert arm_guard.max_groups_removable(8, 4, dp=8, batch_size=1) == 0
    assert arm_guard.max_groups_removable(8, 4, dp=8, batch_size=2) == 0


# ------------------------------------------------------------------ round 3 (M7): the index names the shards


def test_param_check_reads_the_index_weight_map_and_ignores_a_stale_shard(tmp_path):
    import json

    import param_check

    base = tmp_path / "base"
    base.mkdir()
    safetensors_torch.save_file({"w": torch.ones(2)}, str(base / "model-00001-of-00001.safetensors"))
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
    )
    safetensors_torch.save_file({"w": torch.zeros(2)}, str(base / "stale-leftover.safetensors"))  # not in the index
    trained = write(tmp_path / "trained", {"w": torch.ones(2) * 3})
    report_ = param_check.compare(base, trained)
    assert report_["checked"] == 1 and report_["changed"] == 1 and report_["extra"] == 0


def test_param_check_refuses_an_index_naming_a_missing_shard(tmp_path):
    import json

    import param_check

    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "gone.safetensors"}}), encoding="utf-8")
    trained = write(tmp_path / "trained", {"w": torch.ones(2)})
    with pytest.raises(FileNotFoundError, match="gone.safetensors"):
        param_check.compare(base, trained)


def test_latest_checkpoint_needs_a_layout_not_a_glob(tmp_path):
    import param_check

    (tmp_path / "checkpoint-9").mkdir()
    safetensors_torch.save_file({"w": torch.ones(1)}, str(tmp_path / "checkpoint-9" / "stray.safetensors"))
    write(tmp_path / "checkpoint-2", {"w": torch.ones(1)})
    assert param_check.latest_checkpoint(tmp_path).name == "checkpoint-2"


def test_param_check_promotes_fp16_vs_bf16_without_lossy_cast(tmp_path):
    import param_check

    # 1.001 in fp16 rounds to 1.0 in bf16; promoting via torch.result_type (fp32) detects the difference
    base = write(tmp_path / "base", {"w": torch.tensor([1.001], dtype=torch.float16)})
    trained = write(tmp_path / "trained", {"w": torch.tensor([1.0], dtype=torch.bfloat16)})
    rep = param_check.compare(base, trained)
    assert rep["changed"] == 1 and rep["unchanged"] == 0

    # 70000.0 in bf16 overflows fp16 to inf; promoting via torch.result_type keeps it finite and distinct
    base2 = write(tmp_path / "base2", {"w": torch.tensor([70000.0], dtype=torch.bfloat16)})
    trained2 = write(tmp_path / "trained2", {"w": torch.tensor([1.0], dtype=torch.float16)})
    rep2 = param_check.compare(base2, trained2)
    assert rep2["changed"] == 1 and rep2["nonfinite"] == []
