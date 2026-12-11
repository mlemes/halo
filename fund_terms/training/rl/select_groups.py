# SPDX-License-Identifier: Apache-2.0
"""Rank collected rollout groups for the next RL round: keep the ones the soft reward can tell apart.

A group is eligible when the spread of arm A's reward over its completions reaches a floor that depends on the
gold verdict: 0.1 for an ``approvable`` or ``insufficient_information`` case, 0.2 for a ``not_approvable`` one.
A group whose answers all score alike teaches nothing, whatever its mean.

Within a country the eligible groups are ranked in two blocks — ``approvable`` and
``insufficient_information`` first, then ``not_approvable`` — and inside a block the case versions are
interleaved so that a long run does not train on one template only: the next group comes from the version
with the lowest taken/share ratio (ties by larger share, then version key), and each version's own order is by
descending spread, then case ID. Only train-split cases whose prompt is the rollout's one user message are
ranked; the other groups are skipped.

Usage: select_groups.py --rollouts R --cases C --out-dir D [--top N]
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import _paths  # noqa: F401
import task_score as ts
from build_groups import _text  # one definition of a completion's text
from collect_rollouts import read_jsonl
from soft_reward import reward_a

SPREAD_FLOOR = {"approvable": 0.1, "insufficient_information": 0.1, "not_approvable": 0.2}
BLOCKS = (("approvable", "insufficient_information"), ("not_approvable",))
EPS = 1e-9


def _rows(value) -> list[dict]:
    """A path to a JSONL file or an already parsed sequence of rows."""
    if isinstance(value, (str, Path)):
        return read_jsonl(value)
    return list(value)


def _prompt_matches(prompt, case: dict) -> bool:
    """The rollout carries the case's single user message and nothing else (the collector sends no history)."""
    if not isinstance(prompt, list) or len(prompt) != 1:
        return False
    message = prompt[0]
    return (
        isinstance(message, dict)
        and message.get("role") == "user"
        and message.get("content") == ts.case_prompt(case)
    )


def _interleave(buckets: dict[str, list[dict]]) -> list[dict]:
    """Take from the version with the lowest taken/share ratio until every version is exhausted; ties go to the
    larger share, then to the version key. Each bucket is already in its own order (spread, then case ID)."""
    taken = {key: 0 for key in buckets}
    out = []
    total = sum(len(rows) for rows in buckets.values())
    while len(out) < total:
        key = min(
            (key for key, rows in buckets.items() if taken[key] < len(rows)),
            key=lambda key: (taken[key] / len(buckets[key]), -len(buckets[key]), key),
        )
        out.append(buckets[key][taken[key]])
        taken[key] += 1
    return out


def _rank(rows: list[dict]) -> list[dict]:
    """One country's eligible groups: block 1 (approvable, insufficient_information), then block 2
    (not_approvable), each block with its versions interleaved; ``rank`` restarts nothing, it counts the country."""
    ranked = []
    for block in BLOCKS:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if row["gold_overall"] in block:
                buckets[f"{row['version']} {row['version_label']}"].append(row)
        buckets = {
            key: sorted(items, key=lambda row: (-row["spread"], row["case_id"]))
            for key, items in buckets.items()
        }
        ranked.extend(_interleave(buckets))
    return [
        {
            "rank": number,
            "country": row["country"],
            "case_id": row["case_id"],
            "version": row["version"],
            "version_label": row["version_label"],
            "gold_overall": row["gold_overall"],
            "spread": row["spread"],
            "rewards": row["rewards"],
        }
        for number, row in enumerate(ranked, 1)
    ]


def rank_groups(rollouts, cases) -> dict[str, list[dict]]:
    """``{country: [ranked group]}`` over the eligible groups, best first within each country.

    A group is one rollout row, priced with arm A's reward (:func:`soft_reward.reward_a`) on each completion.
    Its ``spread`` is the range of those rewards. A group is skipped when its case is missing, duplicated, not
    on the train split, of another country, not prompted exactly, or whose gold verdict none of the floors
    names; it is not eligible when its spread is under the verdict's floor.
    """
    rollouts, cases = _rows(rollouts), _rows(cases)
    by_id: dict = {}
    counts: Counter = Counter()
    for case in cases:
        by_id[case.get("id")] = case
        counts[case.get("id")] += 1
    eligible: dict[str, list[dict]] = defaultdict(list)
    for rollout in rollouts:
        case_id = rollout.get("case_id")
        if counts.get(case_id, 0) != 1:
            continue
        case = by_id[case_id]
        country = case.get("country")
        if not isinstance(country, str) or not country or case.get("split") != "train":
            continue
        if not _prompt_matches(rollout.get("prompt"), case):
            continue
        try:
            gold, prompt = ts.case_gold(case), ts.case_prompt(case)
        except ts._MALFORMED:
            continue
        overall = gold.get("overall") if isinstance(gold, dict) else None
        floor = SPREAD_FLOOR.get(overall)
        if floor is None:
            continue
        finals = [_text(completion) for completion in rollout.get("completions") or []]
        if not finals:
            continue
        rewards = [reward_a(final, gold, prompt) for final in finals]
        spread = max(rewards) - min(rewards)
        if spread + EPS < floor:
            continue
        eligible[country].append({
            "country": country,
            "case_id": case_id,
            "version": case.get("version"),
            "version_label": case.get("version_label"),
            "gold_overall": overall,
            "spread": spread,
            "rewards": rewards,
        })
    return {country: _rank(rows) for country, rows in eligible.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument(
        "--out-dir", required=True, help="holds ranked-<country>.txt (IDs, best first), ranked.jsonl and, with --top, selected.txt"
    )
    parser.add_argument("--top", type=int, help="also write selected.txt: the first N of each country, countries sorted")
    args = parser.parse_args(argv)
    ranked = rank_groups(args.rollouts, args.cases)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for country in sorted(ranked):
        (out / f"ranked-{country}.txt").write_text(
            "".join(f"{row['case_id']}\n" for row in ranked[country]), encoding="utf-8"
        )
    with (out / "ranked.jsonl").open("w", encoding="utf-8") as handle:
        for country in sorted(ranked):
            for row in ranked[country]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary: dict = {"countries": sorted(ranked), "groups": {country: len(ranked[country]) for country in sorted(ranked)}}
    if args.top is not None:
        selected = [
            row["case_id"] for country in sorted(ranked) for row in ranked[country][: max(args.top, 0)]
        ]
        (out / "selected.txt").write_text("".join(f"{case_id}\n" for case_id in selected), encoding="utf-8")
        summary["selected"] = len(selected)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
