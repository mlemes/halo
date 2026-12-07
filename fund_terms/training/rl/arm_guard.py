# SPDX-License-Identifier: Apache-2.0
"""What an arm can still learn from once Halo has held groups out and equalized the data-parallel ranks.

``build_groups.py merge`` counts unequal-reward groups over every kept group. Halo then (1) holds ``test_size`` of the
groups out of training (``datasets`` ``train_test_split``: ``ceil(test_size * n)`` groups, chosen by a seeded shuffle
this code cannot see), (2) cuts the training rows contiguously across the DP ranks and (3) trims every rank to the
smallest rank's batch count (``halo/trainers/grpo/offline/group_sampler.py``), so up to ``rows - dp * batch *
floor(rows / (dp * batch))`` rows go unused. The guard assumes the worst case for the held-out and the trimmed rows:
they all come from the unequal-reward groups.
"""

import math


def training_outlook(
    groups: int, unequal: int, *, group_size: int, test_size: float | None, dp: int, batch_size: int = 1
) -> dict:
    """Worst-case counts of what the run trains on, for ``groups`` kept groups of which ``unequal`` have unequal rewards."""
    held_out = math.ceil(test_size * groups) if test_size else 0
    train_groups = groups - held_out
    rows = train_groups * group_size
    per_rank_batches = (rows // dp) // batch_size  # the smallest rank's full batches
    used = per_rank_batches * dp * batch_size
    lost = rows - used
    return {
        "train_groups": train_groups,
        "held_out_groups": held_out,
        "rows": rows,
        "rows_used": used,
        "rows_lost": lost,
        "min_unequal_groups_trained": max(0, unequal - held_out - lost),
    }


def check_arm_can_learn(report: dict, arm: str, *, test_size: float | None, dp: int, batch_size: int = 1) -> dict:
    """The worst-case outlook of ``arm`` ('a' or 'b'); ``SystemExit`` when it could train on no unequal group."""
    kept, group_size = report.get("kept", 0), report.get("group_size", 0)
    unequal = report.get("unequal_reward_groups", {}).get(f"arm_{arm}", 0)
    outlook = training_outlook(kept, unequal, group_size=group_size, test_size=test_size, dp=dp, batch_size=batch_size)
    if outlook["rows_used"] == 0:
        raise SystemExit(
            f"arm {arm}: {outlook['rows']} training rows over {dp} ranks (batch {batch_size}) leave a rank with no "
            f"batch ({kept} kept groups, test_size {test_size}); collect more groups"
        )
    if outlook["min_unequal_groups_trained"] <= 0:
        raise SystemExit(
            f"arm {arm}: of {unequal} unequal-reward groups in {kept}, {outlook['held_out_groups']} held out and "
            f"{outlook['rows_lost']} rows trimmed for {dp} ranks can remove all of them; no group is guaranteed to "
            f"carry gradient. Collect more groups"
        )
    return outlook
