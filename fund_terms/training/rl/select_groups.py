# SPDX-License-Identifier: Apache-2.0
"""Select the rollout groups of the next RL round: per country, stratified by gold verdict.

The previous selector ranked whole countries and ``--top`` took the first N of each, so an ``approvable`` or
``insufficient_information`` block always filled the list and ``not_approvable`` groups, the ones that teach the
verdict, were never trained on. This one spends a quota per country instead (default 55% ``not_approvable``, 30%
``insufficient_information``, 15% ``approvable``) and samples each (country, verdict) bucket by arm A's reward spread.

A group is eligible when :func:`rank_groups` accepts it (the same group-size, unique train-split case and
exact-prompt rules ``build_groups.merge`` applies, a known gold verdict, and a spread at or above the verdict's
floor), when the spread of arm A's reward over its completions is greater than 0, and, with ``flag_ids``, when its
case ID has a complete White Circle flag row for its transcript. Within a bucket the picks are weighted by the
spread, without replacement, from an RNG seeded by ``seed``, country and verdict; at most one case per
``case["source_sha256"]`` is selected across the whole run (two versions of one source case are one case), and a
picked case removes its other versions from the bucket at once.

A bucket with fewer eligible groups than its target, or a country whose chosen verdict shares fall below
``min_share``, raises :class:`SelectionError` and the CLI writes nothing.

Usage: select_groups.py --rollouts R --cases C --out-dir D --per-country N --seed S
       [--flags WC_FLAG_ROWS_JSONL] [--quota k=v,...] [--min-share k=v,...]
       [--tokenizer PATH --max-prompt-tokens N --max-completion-tokens N]
"""
import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import _paths  # noqa: F401
import task_score as ts
from build_groups import (  # one definition of each merge rule, so selection cannot drift from the merge
    GROUP_SIZE,
    _text,
    _valid_flags,
    _wc_index,
    eligible_reason,
    halo_measurer,
)
from collect_rollouts import read_jsonl
from soft_reward import applicable_policies, reward_a
from transcripts import transcript_hash

SPREAD_FLOOR = {"approvable": 0.1, "insufficient_information": 0.1, "not_approvable": 0.2}
BLOCKS = (("approvable", "insufficient_information"), ("not_approvable",))
VERDICTS = ("not_approvable", "insufficient_information", "approvable")
DEFAULT_QUOTA = {"not_approvable": 0.55, "insufficient_information": 0.30, "approvable": 0.15}
DEFAULT_MIN_SHARE = {"not_approvable": 0.5, "insufficient_information": 0.2, "approvable": 0.1}
EPS = 1e-9


class SelectionError(SystemExit, ValueError):
    """A selection the quota cannot satisfy; also a CLI failure (non-zero exit)."""


def _rows(value) -> list[dict]:
    """A path to a JSONL file or an already parsed sequence of rows."""
    if isinstance(value, (str, Path)):
        return read_jsonl(value)
    return list(value)


def _interleave(buckets: dict[str, list[dict]]) -> list[dict]:
    """Take from the version with the lowest taken/share ratio until every version is exhausted; ties go to the
    larger share, then to the version key. Each bucket is already in its own order (spread, then case ID)."""
    taken = dict.fromkeys(buckets, 0)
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


def rank_groups(
    rollouts,
    cases,
    *,
    measurer=None,
    max_prompt_tokens: int | None = None,
    max_completion_tokens: int | None = None,
) -> dict[str, list[dict]]:
    """``{country: [ranked group]}`` over the eligible groups, best first within each country.

    A group is one rollout row, priced with arm A's reward (:func:`soft_reward.reward_a`) on each completion.
    Its ``spread`` is the range of those rewards. A group is skipped when it fails ``build_groups.eligible_reason``
    (not four completions, a missing or duplicated case, not on the train split, not prompted exactly), duplicates
    another rollout's ``case_id`` or transcript hash (which ``merge`` and ``preflight_gate`` drop/reject), has no
    country, has a gold verdict none of the floors names, has spread under the verdict's floor, or (when a
    ``measurer`` is given) exceeds ``max_prompt_tokens`` or ``max_completion_tokens``.
    """
    rollouts, cases = _rows(rollouts), _rows(cases)
    by_id: dict = {}
    counts: Counter = Counter()
    for case in cases:
        by_id[case.get("id")] = case
        counts[case.get("id")] += 1
    rollout_case_counts = Counter(row.get("case_id") for row in rollouts)
    rollout_hashes = [transcript_hash(row.get("prompt"), row.get("completions") or []) for row in rollouts]
    rollout_hash_counts = Counter(rollout_hashes)
    eligible: dict[str, list[dict]] = defaultdict(list)
    for rollout, transcript in zip(rollouts, rollout_hashes, strict=True):
        case_id = rollout.get("case_id")
        if counts.get(case_id, 0) != 1:
            continue
        if rollout_case_counts.get(case_id, 0) != 1 or rollout_hash_counts[transcript] > 1:
            continue
        case = by_id[case_id]
        country = case.get("country")
        if not isinstance(country, str) or not country:
            continue
        try:
            # merge's own rules: group size, a unique train-split case and exactly its single user prompt
            reason = eligible_reason(rollout, by_id, counts, GROUP_SIZE)
            gold, prompt = ts.case_gold(case), ts.case_prompt(case)
        except ts._MALFORMED:
            continue
        if reason:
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
        if measurer is not None:
            prompt_tokens, completion_lengths = measurer(rollout["prompt"], finals)
            if max_prompt_tokens is not None and prompt_tokens > max_prompt_tokens:
                continue
            if max_completion_tokens is not None and max(completion_lengths, default=0) > max_completion_tokens:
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


def _quota_and_shares(quota, min_share) -> tuple[dict, dict]:
    """Both settings over every verdict, defaults filled in for the ones a caller leaves out."""
    quota = {**DEFAULT_QUOTA, **(quota or {})}
    min_share = {**DEFAULT_MIN_SHARE, **(min_share or {})}
    unknown = (set(quota) | set(min_share)) - set(VERDICTS)
    if unknown:
        raise SelectionError(f"unknown verdict(s) {sorted(unknown)}; the verdicts are {list(VERDICTS)}")
    if any(value < 0 for value in quota.values()):
        raise SelectionError(f"quota values must be >= 0, got {quota}")
    if sum(quota.values()) <= 0:
        raise SelectionError("the quota must give some verdict a positive share")
    return quota, min_share


def _targets(quota: dict, per_country: int) -> dict[str, int]:
    """``quota x per_country`` per verdict, largest-remainder rounded to sum exactly to ``per_country``.

    Ties between equal remainders go in ``VERDICTS`` order, so the result does not depend on dict insertion.
    """
    total = sum(quota.values())
    raw = {verdict: quota.get(verdict, 0.0) / total * per_country for verdict in VERDICTS}
    targets = {verdict: int(math.floor(raw[verdict])) for verdict in VERDICTS}
    remaining = per_country - sum(targets.values())
    order = sorted(VERDICTS, key=lambda verdict: (-(raw[verdict] - targets[verdict]), VERDICTS.index(verdict)))
    for verdict in order[:remaining]:
        targets[verdict] += 1
    return targets


def _weighted_pick(rng: random.Random, rows: list[dict]) -> int:
    """The index of one row drawn with probability proportional to its spread (uniform when all spreads are 0)."""
    weights = [max(float(row["spread"]), 0.0) for row in rows]
    total = sum(weights)
    if total <= 0:
        return rng.randrange(len(rows))
    point = rng.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if point < cumulative:
            return index
    return len(rows) - 1


def select_stratified(
    rollouts,
    cases,
    flag_ids,
    per_country: int,
    quota: dict | None = None,
    seed: int = 0,
    min_share: dict | None = None,
    *,
    measurer=None,
    max_prompt_tokens: int | None = None,
    max_completion_tokens: int | None = None,
) -> tuple[list[dict], dict]:
    """Select ``per_country`` groups per country by verdict quota and arm A spread.

    ``flag_ids`` restricts the pool to those case IDs (``None`` = no restriction); a path to White Circle flag rows
    is read and validated with ``flag_ids_from_rows`` (a missing file is a ``FileNotFoundError``). With a
    ``measurer`` (see :func:`build_groups.halo_measurer`) overlength prompts and completions are filtered before
    selection under the same caps ``build_groups.merge`` enforces. Returns the selected rows, sorted by country,
    then verdict, then case ID, and a report with ``seed``, ``per_country``, ``quota``, ``min_share``,
    ``counts[country][verdict]`` and the per-version ``versions`` counts.
    """
    if per_country < 0:
        raise SelectionError(f"--per-country must be >= 0, got {per_country}")
    quota, min_share = _quota_and_shares(quota, min_share)
    if isinstance(flag_ids, (str, Path)):
        path = Path(flag_ids)
        if not path.is_file():
            raise FileNotFoundError(f"flag rows {path} does not exist")
        flag_ids = flag_ids_from_rows(path, rollouts)
    flag_ids = None if flag_ids is None else set(flag_ids)
    cases = _rows(cases)
    by_id = {case.get("id"): case for case in cases}
    ranked = rank_groups(
        rollouts,
        cases,
        measurer=measurer,
        max_prompt_tokens=max_prompt_tokens,
        max_completion_tokens=max_completion_tokens,
    )

    eligible: dict[str, list[dict]] = {}
    for country, rows in ranked.items():
        kept = []
        for row in rows:
            if row["spread"] <= EPS:
                continue
            if flag_ids is not None and row["case_id"] not in flag_ids:
                continue
            case = by_id.get(row["case_id"]) or {}
            kept.append({**row, "_source": case.get("source_sha256") or f"id:{row['case_id']}"})
        if kept:
            eligible[country] = kept

    targets = _targets(quota, per_country)
    if not eligible:
        raise SelectionError(
            "no eligible groups: check the case split and prompt match, the flag IDs and the reward spread"
        )
    used_sources: set = set()
    selected: list[dict] = []
    counts: dict[str, dict[str, int]] = {}
    versions: dict[str, int] = defaultdict(int)
    for country in sorted(eligible):
        counts[country] = dict.fromkeys(VERDICTS, 0)
        for verdict in VERDICTS:
            need = targets[verdict]
            if need == 0:
                continue
            bucket = sorted((row for row in eligible[country] if row["gold_overall"] == verdict),
                            key=lambda row: row["case_id"])
            if len(bucket) < need:
                raise SelectionError(
                    f"{country}/{verdict}: {len(bucket)} eligible group(s) for a target of {need}; collect more "
                    f"rollouts or lower --per-country"
                )
            # One RNG per bucket: the same seed gives the same picks in every country and verdict independently.
            rng = random.Random(f"{seed}:{country}:{verdict}")
            candidates = [row for row in bucket if row["_source"] not in used_sources]
            picks: list[dict] = []
            while len(picks) < need:
                if not candidates:
                    raise SelectionError(
                        f"{country}/{verdict}: only {len(picks)} distinct source case(s) are left for a target of "
                        f"{need}; two versions of one source_sha256 are one case"
                    )
                index = _weighted_pick(rng, candidates)
                row = candidates.pop(index)
                picks.append(row)
                used_sources.add(row["_source"])
                candidates = [candidate for candidate in candidates if candidate["_source"] != row["_source"]]
            for row in picks:
                versions[str(row["version"])] += 1
            selected.extend(picks)
            counts[country][verdict] = len(picks)
        total = sum(counts[country].values())
        for verdict in VERDICTS:
            share = counts[country][verdict] / total if total else 0.0
            if share + EPS < min_share[verdict]:
                raise SelectionError(
                    f"{country}: {verdict} is {share:.1%} of the selection, below the {min_share[verdict]:.1%} "
                    f"minimum; collect more {verdict} groups or lower --min-share"
                )

    selected.sort(key=lambda row: (row["country"], row["gold_overall"], row["case_id"]))
    report = {
        "seed": seed,
        "per_country": per_country,
        "quota": quota,
        "min_share": min_share,
        "counts": counts,
        "versions": dict(sorted(versions.items())),
    }
    return selected, report


def _parse_pairs(text: str | None, name: str, defaults: dict) -> dict:
    """``k=v,k=v`` merged over ``defaults``; an unknown key or a non-numeric value is a CLI error."""
    values = dict(defaults)
    if not text:
        return values
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        key, separator, value = item.partition("=")
        if not separator or key.strip() not in VERDICTS:
            raise SelectionError(f"--{name} entries are verdict=number over {list(VERDICTS)}, got {item!r}")
        try:
            values[key.strip()] = float(value)
        except ValueError as error:
            raise SelectionError(f"--{name} value {value!r} for {key.strip()} is not a number") from error
    return values


def flag_ids_from_rows(wc_rows, rollouts=None) -> set:
    """The case IDs whose White Circle flag rows are complete and belong to their rollout.

    The index is ``build_groups._wc_index``; a row must carry one valid ``flags`` dict per completion of its
    ``GROUP_SIZE``-completion group (``build_groups._valid_flags``). With ``rollouts`` the row's transcript hash must
    be the one its case's rollout has, because ``merge`` matches that way: a row that agrees only on ``case_id``
    would be dropped there and break the quota.
    """
    matched, ambiguous = _wc_index(_rows(wc_rows))
    transcripts: dict = defaultdict(set)
    if rollouts is not None:
        for rollout in _rows(rollouts):
            transcripts[rollout.get("case_id")].add(
                transcript_hash(rollout.get("prompt"), rollout.get("completions") or [])
            )
    ids = set()
    for key, row in matched.items():
        case_id = row.get("case_id")
        if key in ambiguous or case_id is None:
            continue
        completions = row.get("completions") or []
        if not isinstance(completions, list) or len(completions) != GROUP_SIZE:
            continue
        applicable = [applicable_policies(_text(completion)) for completion in completions]
        if not _valid_flags(row.get("flags"), applicable, GROUP_SIZE):
            continue
        if rollouts is not None and transcripts.get(case_id) != {key}:
            continue
        ids.add(case_id)
    return ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--out-dir", required=True, help="holds selected.txt and selection.json")
    parser.add_argument("--top", type=int, help="removed: it filled every slot from the top of the ranking")
    parser.add_argument("--per-country", type=int, default=None, help="groups to select per country")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--flags", help="White Circle flag rows (JSONL); only those case IDs are eligible")
    parser.add_argument("--quota", help="verdict=share over the selection, e.g. not_approvable=0.55,...")
    parser.add_argument("--min-share", help="minimum verdict share per country, e.g. not_approvable=0.5,...")
    parser.add_argument("--tokenizer", help="HF model directory whose tokenizer and config measure Halo's rendered lengths")
    parser.add_argument("--max-prompt-tokens", type=int, help="drop groups whose prompt exceeds this cap before selection")
    parser.add_argument("--max-completion-tokens", type=int, help="drop groups with a completion over this cap before selection")
    args = parser.parse_args(argv)
    if args.top is not None:
        parser.error("--top is gone: it took the first N of each country's ranking, so the approvable block filled "
                     "the list. Use --per-country N with --quota to spend the slots across verdicts.")
    if args.per_country is None:
        parser.error("--per-country N is required (the number of groups to select per country)")
    capped = args.max_prompt_tokens is not None or args.max_completion_tokens is not None
    if capped and not args.tokenizer:
        parser.error("--max-prompt-tokens and --max-completion-tokens require --tokenizer")
    quota = _parse_pairs(args.quota, "quota", DEFAULT_QUOTA)
    min_share = _parse_pairs(args.min_share, "min-share", DEFAULT_MIN_SHARE)
    try:
        flag_ids = flag_ids_from_rows(args.flags, args.rollouts) if args.flags else None
        measurer = halo_measurer(args.tokenizer) if args.tokenizer else None
        selected, report = select_stratified(
            args.rollouts, args.cases, flag_ids, args.per_country, quota=quota, seed=args.seed,
            min_share=min_share,
            measurer=measurer,
            max_prompt_tokens=args.max_prompt_tokens,
            max_completion_tokens=args.max_completion_tokens,
        )
    except SelectionError as error:
        print(str(error), file=sys.stderr)
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = [row["case_id"] for row in selected]
    text = "".join(f"{case_id}\n" for case_id in ids)
    (out / "selected.txt").write_text(text, encoding="utf-8")
    summary = {
        "seed": args.seed,
        "per_country": args.per_country,
        "quota": quota,
        "counts": report["counts"],
        "versions": report["versions"],
        "selected_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    (out / "selection.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"selected": len(ids), "countries": sorted(report["counts"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
