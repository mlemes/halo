# SPDX-License-Identifier: Apache-2.0
"""What an arm can still learn from once Halo has held groups out and equalized the data-parallel ranks.

``build_groups.py merge`` counts unequal-reward groups over every kept group. Halo then (1) holds ``test_size`` of the
groups out of training (``datasets`` ``train_test_split``: ``ceil(test_size * n)`` groups, chosen by a seeded shuffle
this code cannot see), (2) cuts the training rows contiguously across the DP ranks and (3) trims every rank to the
smallest rank's batch count (``halo/trainers/grpo/offline/group_sampler.py``), so up to ``rows - dp * batch *
floor(rows / (dp * batch))`` rows go unused. The guard assumes the worst case for the held-out groups (all unequal)
and models where the trimmed rows can fall: a group is stripped of its gradient only when every row with a nonzero
advantage (at least two) lies among the dropped rows of the ranks it overlaps.
"""

import math


# An unequal-reward group has at least two rows whose advantage is nonzero: the advantage is the row's distance from
# the group mean over the group's standard deviation (``halo/trainers/grpo/objective/advantages.py`` ``_z_norm``), and
# a single row cannot be the only one off the mean. An equal-reward group has none.
MIN_NONZERO_ROWS = 2


def _rank_sizes(rows: int, dp: int) -> list[int]:
    """Rows per DP rank: ``MultiGroupSampler`` cuts ``divmod(rows, dp)`` contiguously, the first ``remainder`` ranks
    taking one more."""
    per_rank, remainder = divmod(rows, dp)
    return [per_rank + (1 if rank < remainder else 0) for rank in range(dp)]


def max_groups_removable(groups: int, group_size: int, *, dp: int, batch_size: int = 1) -> int:
    """The most unequal-reward groups the batch-count equalization can strip of every nonzero-advantage row, over
    every placement of the groups and every choice of dropped rows (the sampler shuffles each rank's rows and cuts the
    tail, ``_build_grouped_dataloader``, so which rows go is unknown). Groups are contiguous in the rows; a rank keeps
    ``floor(smallest rank / batch_size) * batch_size`` rows and drops the rest."""
    rows = groups * group_size
    sizes = _rank_sizes(rows, dp)
    keep = (min(sizes) // batch_size) * batch_size
    drops = [size - keep for size in sizes]
    starts = [sum(sizes[:rank]) for rank in range(dp)]

    def rank_of(row: int) -> int:
        return max(rank for rank in range(dp) if starts[rank] <= row) if row < rows else dp - 1

    # best[c] = most groups removed so far when the rank holding the next group's first row has c drops left.
    best = {drops[0]: 0} if rows else {}
    for group in range(groups):
        first, last = group * group_size, group * group_size + group_size - 1
        ranks = list(range(rank_of(first), rank_of(last) + 1))
        inside = {rank: min(starts[rank] + sizes[rank], last + 1) - max(starts[rank], first) for rank in ranks}
        following = rank_of((group + 1) * group_size) if group + 1 < groups else None
        updated: dict[int, int] = {}

        def offer(caps: dict[int, int], removed: int) -> None:
            if following is None:
                updated[0] = max(updated.get(0, -1), removed)
                return
            carry = caps.get(following, drops[following])
            updated[carry] = max(updated.get(carry, -1), removed)

        for carried, removed in best.items():
            caps = {rank: (carried if rank == ranks[0] else drops[rank]) for rank in ranks}
            offer(caps, removed)  # leave this group alone
            for take in _splits(MIN_NONZERO_ROWS, [min(inside[rank], caps[rank]) for rank in ranks]):
                spent = {rank: caps[rank] - amount for rank, amount in zip(ranks, take, strict=True)}
                offer(spent, removed + 1)
        best = updated
    return max(best.values(), default=0)


def _splits(total: int, limits: list[int]):
    """Every way to take exactly ``total`` rows from ranks that allow at most ``limits`` each."""
    if not limits:
        if total == 0:
            yield ()
        return
    for amount in range(min(total, limits[0]) + 1):
        for rest in _splits(total - amount, limits[1:]):
            yield (amount, *rest)


def optimizer_steps(
    groups: int,
    group_size: int,
    *,
    dp: int,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 1,
    unequal: int | None = None,
    drop_degenerate_groups: bool = False,
    test_size: float | None = None,
) -> int:
    """The optimizer steps Halo's ``MultiGroupSampler`` makes for ``groups`` groups of ``group_size`` rows.

    Mirrors ``halo/trainers/grpo/offline/group_sampler.py``: under ``drop_degenerate_groups`` (with ``unequal``
    given), only the unequal groups reach the sampler; ``test_size`` holds out ``ceil(test_size * groups)`` groups;
    every DP rank is trimmed to ``per_rank_batches = (rows // dp) // batch_size`` (returning ``0`` when any rank
    gets no full batch, where Halo raises); then HF Trainer runs ``ceil(per_rank_batches /
    gradient_accumulation_steps)`` steps per epoch."""
    if dp <= 0 or batch_size <= 0 or gradient_accumulation_steps <= 0 or group_size <= 0:
        return 0
    held_out = math.ceil(test_size * groups) if test_size else 0
    if drop_degenerate_groups and unequal is not None:
        train_groups = max(0, unequal - held_out)
    else:
        train_groups = max(0, groups - held_out)
    rows = train_groups * group_size
    per_rank_batches = (rows // dp) // batch_size
    if per_rank_batches <= 0:
        return 0
    return math.ceil(per_rank_batches / gradient_accumulation_steps)


def save_plan(steps: int, save_steps: int, save_total_limit: int | None) -> dict:
    """Which steps HF Trainer saves at, which survive its rotation (the last ``save_total_limit``) and which it deletes.

    A checkpoint saved at step ``save_steps``, ``2 * save_steps``, ..., and one at the final step when the run ends
    between two multiples (HF Trainer saves at the end of training), then the last ``save_total_limit`` survive."""
    if steps <= 0 or save_steps <= 0:
        return {"saves": [], "kept": [], "rotated_out": []}
    saves = list(range(save_steps, steps + 1, save_steps))
    if steps not in saves:
        saves.append(steps)
    keep = len(saves) if save_total_limit is None else max(0, save_total_limit)
    rotated_out = saves[: max(0, len(saves) - keep)]
    return {"saves": saves, "kept": saves[len(rotated_out):], "rotated_out": rotated_out}


def training_outlook(
    groups: int,
    unequal: int,
    *,
    group_size: int,
    test_size: float | None,
    dp: int,
    batch_size: int = 1,
    drop_degenerate_groups: bool = False,
) -> dict:
    """Worst-case counts of what the run trains on, for ``groups`` kept groups of which ``unequal`` have unequal
    rewards. The held-out groups are taken from the unequal ones first; the trimmed rows then remove as many of the
    rest as Halo's sampler geometry allows (``max_groups_removable``).

    With ``drop_degenerate_groups`` Halo removes every all-equal group before its sampler
    (``halo/trainers/grpo/offline/group_rows.py``), so only the ``unequal`` groups reach the ranks and the rows are
    sized from them, not from ``groups``."""
    held_out = math.ceil(test_size * groups) if test_size else 0
    unequal_after_holdout = max(0, unequal - held_out)  # the held-out groups are taken from the unequal ones first
    train_groups = unequal_after_holdout if drop_degenerate_groups else groups - held_out
    rows = train_groups * group_size
    per_rank_batches = (rows // dp) // batch_size  # the smallest rank's full batches
    used = per_rank_batches * dp * batch_size
    lost = rows - used
    removable = max_groups_removable(train_groups, group_size, dp=dp, batch_size=batch_size) if used else 0
    surviving = train_groups if drop_degenerate_groups else unequal_after_holdout
    min_unequal = max(0, surviving - removable)
    return {
        "train_groups": train_groups,
        "held_out_groups": held_out,
        "rows": rows,
        "rows_used": used,
        "rows_lost": lost,
        "max_groups_removable": removable,
        "min_unequal_groups_trained": min_unequal,
        "drop_degenerate_groups": drop_degenerate_groups,
    }


def check_arm_can_learn(report: dict, arm: str, *, test_size: float | None, dp: int, batch_size: int = 1,
                        drop_degenerate_groups: bool = False) -> dict:
    """The worst-case outlook of ``arm`` ('a' or 'b'); ``SystemExit`` when it could train on no unequal group."""
    kept, group_size = report.get("kept", 0), report.get("group_size", 0)
    unequal = report.get("unequal_reward_groups", {}).get(f"arm_{arm}", 0)
    outlook = training_outlook(kept, unequal, group_size=group_size, test_size=test_size, dp=dp, batch_size=batch_size,
                               drop_degenerate_groups=bool(drop_degenerate_groups))
    if outlook["rows_used"] == 0:
        raise SystemExit(
            f"arm {arm}: {outlook['rows']} training rows over {dp} ranks (batch {batch_size}) leave a rank with no "
            f"batch ({kept} kept groups, test_size {test_size}); collect more groups"
        )
    if outlook["min_unequal_groups_trained"] <= 0:
        raise SystemExit(
            f"arm {arm}: of {unequal} unequal-reward groups in {kept}, {outlook['held_out_groups']} held out and "
            f"{outlook['rows_lost']} rows trimmed for {dp} ranks (up to {outlook['max_groups_removable']} groups "
            f"stripped of their nonzero advantages) can remove all of them; no group is guaranteed to carry "
            f"gradient. Collect more groups"
        )
    return outlook
