# SPDX-License-Identifier: Apache-2.0
"""Preflight gate for a selected RL round: price both arms on CPU and refuse a selection that cannot teach.

The gate re-prices every selected group with ``soft_reward`` (never trusting a recorded reward) and checks the
things the failed round got wrong:

* **G2** -- every selected case ID is in the rollouts exactly once, is a group of four on the train split whose
  prompt is exactly its case's, carries one valid ``flags`` dict per completion, and the selection holds both
  countries (``BR`` and ``US``). No two selected cases share a ``source_sha256``; the per-country verdict shares
  reach the ``select_groups`` minimums; no group has all-equal rewards in either arm.
* **G3** -- with sample ``z_norm`` advantages ``(r - mean) / (std + 1e-4)`` per group, the std's ``ddof=1`` exactly
  as Halo's ``halo/trainers/grpo/objective/advantages.py`` computes it: no negative reward; every wrong-verdict
  answer scores 0 in both arms while every gate-passing one scores at least 0.3 in arm A and 0.2 in arm B; per
  verdict, answers that predict it when the gold agrees have a mean advantage above +0.20, and when the gold
  disagrees (where they exist) below -0.25; and arm B's best answer differs from arm A's in at least 10% of groups
  with a median per-answer advantage gap above 0.05.
* With ``--groups-dir`` -- the directory is resolved through ``build_groups.resolve_generation`` whenever
  ``report.json`` exists or when given a groups root (verifying content digests and refusing tampered or renamed
  directories; a bare directory holding ``arm_a.jsonl`` with no ``report.json`` is read directly as the local
  smoke's flat layout), its ``report.json`` must carry this reward spec, and the rewards in ``arm_a.jsonl`` /
  ``arm_b.jsonl`` are the recomputed ones, as a multiset of sorted per-group reward tuples (tolerance 1e-9).
* Informational diagnostics on ``G3d.arm_divergence``: arm-B contrast (G3d values) on ``not_approvable`` +
  ``insufficient_information`` groups only (excluding ``approvable`` groups where the consistency gate zeroes
  findings), and the ``UNRESOLVED_FACT`` flag rate among gate-passing ``approvable`` answers.

The CLI writes ``gate.json`` with ``{"passed": bool, "checks": [{"name", "passed", "value"}]}`` and exits 0 only
when every check passes.

Usage: preflight_gate.py --rollouts R --cases C --flags FLAGS --selected SELECTED [--groups-dir DIR] --out gate.json
"""
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import _paths  # noqa: F401
import soft_reward
import task_score as ts
from build_groups import _text, _valid_flags, _wc_index, eligible_reason, resolve_generation, transcript_hash
from collect_rollouts import read_jsonl
from fteval.matching import parse_answer
from select_groups import DEFAULT_MIN_SHARE, VERDICTS

STD_EPS = 1e-4
TOL = 1e-9
COUNTRIES = ("BR", "US")
# A gate-passing answer's floors: arm A's verdict weight, and arm B's verdict term under every applicable flag
# (0.30 * (1 - 0.33) = 0.201).
A_PASSING_MIN = 0.3
B_PASSING_MIN = 0.2


def _rows(value) -> list[dict]:
    """A path to a JSONL file or an already parsed sequence of rows."""
    if isinstance(value, (str, Path)):
        return read_jsonl(value)
    return list(value)


def _selected_ids(value) -> list[str]:
    """The IDs of ``selected.txt``: one per line, blank lines ignored."""
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    path = Path(value)
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def z_norm_advantages(rewards) -> list[float]:
    """``(r - mean) / (sample std + 1e-4)`` per reward, Halo's offline ``z_norm``.

    The std is sample std (``ddof=1``), a group of one scores ``1.0`` as its std, exactly as
    ``halo/trainers/grpo/objective/advantages.py`` ``_z_norm`` computes it; the population std would inflate every
    advantage and gap by ``sqrt(n / (n - 1))`` (+15.5% at a group of four) and pass borderline selections.
    """
    values = [float(reward) for reward in rewards]
    if not values:
        return []
    mean = sum(values) / len(values)
    std = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1)) if len(values) > 1 else 1.0
    return [(value - mean) / (std + STD_EPS) for value in values]


def _argmax(values) -> int | None:
    """The first index of the largest value (``None`` for an empty group)."""
    if not values:
        return None
    return max(range(len(values)), key=lambda index: (values[index], -index))


def recompute(rollouts, cases, flags, selected) -> tuple[list[dict], dict]:
    """Price both arms on every selected group and report the identity problems found on the way."""
    rollouts, cases, flags = _rows(rollouts), _rows(cases), _rows(flags)
    ids = _selected_ids(selected)
    by_case = {case.get("id"): case for case in cases}
    case_counts = Counter(case.get("id") for case in cases)
    by_transcript, ambiguous = _wc_index(flags)
    occurrences = Counter(row.get("case_id") for row in rollouts)
    sources = Counter(by_case[case_id].get("source_sha256") for case_id in set(ids) if case_id in by_case)
    issues = {
        "duplicate_selected_ids": sorted({case_id for case_id, count in Counter(ids).items() if count > 1}),
        "missing": sorted({case_id for case_id in ids if occurrences.get(case_id, 0) == 0}),
        "ambiguous_rollouts": {case_id: occurrences[case_id] for case_id in ids if occurrences.get(case_id, 0) > 1},
        "missing_cases": sorted({case_id for case_id in ids if case_id not in by_case}),
        "short_rollout": [],
        "not_train": [],
        "prompt_mismatch": [],
        "missing_flags": [],
        "bad_flags": [],
        "duplicate_sources": sorted(
            {source for source, count in sources.items() if source is not None and count > 1}
        ),
        "reward_errors": [],
    }
    groups: list[dict] = []
    for case_id in ids:
        if occurrences.get(case_id, 0) != 1 or case_id not in by_case:
            continue
        case = by_case[case_id]
        rollout = next(row for row in rollouts if row.get("case_id") == case_id)
        try:
            # merge's own rules: a group of four, a unique train-split case and exactly its single user prompt.
            reason = eligible_reason(rollout, by_case, case_counts)
            gold, prompt = ts.case_gold(case), ts.case_prompt(case)
        except ts._MALFORMED:
            issues["missing_cases"].append(case_id)
            continue
        if reason == "short_rollout":
            issues["short_rollout"].append(case_id)
            continue
        if reason == "not_train":
            issues["not_train"].append(case_id)
            continue
        if reason == "prompt_mismatch":
            issues["prompt_mismatch"].append(case_id)
            continue
        if reason:
            issues["missing_cases"].append(case_id)
            continue
        key = transcript_hash(rollout.get("prompt"), rollout.get("completions") or [])
        wc_row = by_transcript.get(key)
        if wc_row is None or key in ambiguous or not isinstance(wc_row.get("flags"), list):
            issues["missing_flags"].append(case_id)
            continue
        finals = [_text(completion) for completion in rollout.get("completions") or []]
        entries = wc_row["flags"]
        if len(entries) != len(finals):
            issues["missing_flags"].append(case_id)
            continue
        applicable = [soft_reward.applicable_policies(final) for final in finals]
        if not _valid_flags(entries, applicable, len(finals)):
            # merge drops such a row as bad_flags; accepting it here would gate a selection training cannot price.
            issues["bad_flags"].append(case_id)
            continue
        rewards_a, rewards_b, predicted, gate, verdict_ok, unresolved_fact_flags = [], [], [], [], [], []
        for final, entry in zip(finals, entries, strict=True):
            try:
                scored = soft_reward.score_answer(final, gold, prompt)
                reward_b = soft_reward.reward_b_from(scored, final, entry)
            except Exception as error:  # noqa: BLE001 - a broken answer is a failed check, not a traceback
                issues["reward_errors"].append(f"{case_id}: {error}")
                scored, reward_b = None, None
            if scored is None:
                rewards_a.append(0.0)
                rewards_b.append(0.0)
                predicted.append(None)
                gate.append(False)
                verdict_ok.append(False)
                unresolved_fact_flags.append(False)
                continue
            overall, _findings, _invalid = parse_answer(final)
            rewards_a.append(scored["reward_a"])
            rewards_b.append(reward_b)
            predicted.append(overall if scored["parsed"] else None)
            gate.append(bool(scored["parsed"] and scored["verdict"] and scored["consistent"]))
            verdict_ok.append(bool(scored["verdict"]))
            unresolved_fact_flags.append(bool(entry.get(soft_reward.UNRESOLVED_FACT, False)))
        groups.append({
            "case_id": case_id,
            "country": case.get("country"),
            "gold_overall": gold.get("overall") if isinstance(gold, dict) else None,
            "rewards_a": rewards_a,
            "rewards_b": rewards_b,
            "predicted": predicted,
            "gate": gate,
            "verdict_ok": verdict_ok,
            "unresolved_fact_flags": unresolved_fact_flags,
        })
    return groups, issues


def _shares(groups: list[dict], verdicts=VERDICTS) -> dict:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(verdicts, 0))
    for group in groups:
        country = group.get("country")
        if country is None:
            continue
        if group.get("gold_overall") in counts[country]:
            counts[country][group["gold_overall"]] += 1
    return {
        country: {
            verdict: (count / sum(row.values()) if sum(row.values()) else 0.0)
            for verdict, count in row.items()
        }
        for country, row in counts.items()
    }


def _equal_groups(groups: list[dict], arm: str) -> int:
    return sum(1 for group in groups if len(set(group[f"rewards_{arm}"])) == 1)


def _verdict_advantages(groups: list[dict], arm: str) -> dict:
    """Per verdict: the mean advantage of answers predicting it, split by whether the gold agrees."""
    advantages = [z_norm_advantages(group[f"rewards_{arm}"]) for group in groups]
    out: dict[str, dict] = {}
    for verdict in VERDICTS:
        same, other = [], []
        for group, row in zip(groups, advantages, strict=True):
            for predicted, advantage in zip(group["predicted"], row, strict=True):
                if predicted != verdict:
                    continue
                (same if group["gold_overall"] == verdict else other).append(advantage)
        out[verdict] = {
            "same_gold": {"n": len(same), "mean": (sum(same) / len(same) if same else None)},
            "other_gold": {"n": len(other), "mean": (sum(other) / len(other) if other else None)},
        }
    return out


def _verdict_advantage_passes(value: dict) -> bool:
    for verdict in VERDICTS:
        same, other = value[verdict]["same_gold"], value[verdict]["other_gold"]
        if same["n"] and not same["mean"] > 0.20:
            return False
        if other["n"] and not other["mean"] < -0.25:
            return False
    return True


def _divergence(groups: list[dict]) -> dict:
    """Arm B's best answer against arm A's: how many groups differ, and the median per-answer advantage gap."""
    differ, gaps = 0, []
    for group in groups:
        advantages_a = z_norm_advantages(group["rewards_a"])
        advantages_b = z_norm_advantages(group["rewards_b"])
        if _argmax(advantages_a) != _argmax(advantages_b):
            differ += 1
        gaps.extend(abs(left - right) for left, right in zip(advantages_a, advantages_b, strict=True))
    total = len(groups)
    return {
        "groups": total,
        "best_differs": differ,
        "best_differs_share": (differ / total if total else 0.0),
        "median_abs_gap": (statistics.median(gaps) if gaps else 0.0),
    }


def _approvable_unresolved_fact(groups: list[dict]) -> dict:
    """Informational: ``UNRESOLVED_FACT`` flag rate among gate-passing ``approvable`` answers."""
    total, flagged = 0, 0
    for group in groups:
        flags = group.get("unresolved_fact_flags") or [False] * len(group["gate"])
        for predicted, ok, is_flagged in zip(group["predicted"], group["gate"], flags, strict=True):
            if ok and predicted == "approvable":
                total += 1
                flagged += bool(is_flagged)
    return {
        "gate_passing_approvable": total,
        "flagged": flagged,
        "flag_rate": (flagged / total if total else 0.0),
    }


def _match_multiset(expected: list[tuple], actual: list[tuple], tol: float = TOL) -> tuple[bool, dict]:
    """Whether two collections of reward tuples match as multisets, each element within ``tol``."""
    detail = {"expected_groups": len(expected), "actual_groups": len(actual)}
    if len(expected) != len(actual):
        return False, detail
    remaining = [tuple(float(value) for value in row) for row in actual]
    for want in expected:
        for index, have in enumerate(remaining):
            if len(have) == len(want) and all(abs(x - y) <= tol for x, y in zip(want, have, strict=True)):
                remaining.pop(index)
                break
        else:
            detail["unmatched"] = list(want)
            return False, detail
    return True, detail


def _groups_dir_check(groups: list[dict], groups_dir) -> dict:
    """Compare the recorded arm rewards with the recomputed ones, as a multiset of sorted per-group tuples.

    The directory is resolved the way the train step resolves it (``build_groups.resolve_generation``), so the gate
    checks the exact files training will read; a directory that itself holds ``arm_a.jsonl`` is that one generation
    (the local smoke's layout). A resolved generation must carry a ``report.json`` with this reward spec (``verified`` is reported, not required).
    """
    expected = [tuple(sorted(group["rewards_a"])) for group in groups]
    expected_b = [tuple(sorted(group["rewards_b"])) for group in groups]
    try:
        root = Path(groups_dir)
        report = None
        if (root / "arm_a.jsonl").exists() and not (root / "report.json").exists():
            flat = True
        else:
            flat = False
            root, _generation = resolve_generation(root)
        if (root / "report.json").exists():
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
        elif not flat:
            return {"passed": False, "value": {"error": f"{root} has no report.json"}}
        actual_a = [tuple(sorted(float(value) for value in row.get("rewards") or []))
                    for row in read_jsonl(root / "arm_a.jsonl")]
        actual_b = [tuple(sorted(float(value) for value in row.get("rewards") or []))
                    for row in read_jsonl(root / "arm_b.jsonl")]
    except (OSError, ValueError) as error:
        return {"passed": False, "value": {"error": str(error)}}
    passed_a, detail_a = _match_multiset(expected, actual_a)
    passed_b, detail_b = _match_multiset(expected_b, actual_b)
    detail = {"arm_a": detail_a, "arm_b": detail_b, "arm_a_matched": passed_a, "arm_b_matched": passed_b}
    passed = passed_a and passed_b
    if report is not None:
        verified = report.get("verified") is True
        reward_ok = report.get("reward") == soft_reward.reward_spec()
        # `verified` is informational: the gate may run before the token-length verify step, and the train path
        # (cpu_checks "export" / train_attempt.require_verified) refuses an unverified generation anyway.
        detail.update({"verified": verified, "reward_matches": reward_ok})
        passed = passed and reward_ok
    return {"passed": passed, "value": detail}


def evaluate(rollouts, cases, flags, selected, groups_dir=None, min_share: dict | None = None) -> dict:
    """Run every gate check over the selection and return ``{"passed", "checks"}``."""
    min_share = {**DEFAULT_MIN_SHARE, **(min_share or {})}
    groups, issues = recompute(rollouts, cases, flags, selected)
    ids = _selected_ids(selected)
    checks: list[dict] = []

    def add(name: str, passed: bool, value) -> None:
        checks.append({"name": name, "passed": bool(passed), "value": value})

    identity = {
        "selected": len(ids),
        "priced": len(groups),
        **issues,
    }
    identity_ok = bool(ids) and all(
        not issues[key]
        for key in ("duplicate_selected_ids", "missing", "ambiguous_rollouts", "missing_cases",
                    "short_rollout", "not_train", "prompt_mismatch", "missing_flags", "bad_flags",
                    "duplicate_sources", "reward_errors")
    )
    add("G2.selected_ids", identity_ok, identity)

    shares = _shares(groups)
    shares_ok = bool(shares) and all(
        value + TOL >= min_share.get(verdict, 0.0)
        for row in shares.values()
        for verdict, value in row.items()
    )
    add("G2.verdict_shares", shares_ok, {"min_share": min_share, "shares": shares})

    present = sorted({group["country"] for group in groups if group.get("country")})
    add("G2.countries", all(country in present for country in COUNTRIES), {"present": present, "required": list(COUNTRIES)})

    equal = {"arm_a": _equal_groups(groups, "a"), "arm_b": _equal_groups(groups, "b")}
    add("G2.unequal_rewards", bool(groups) and equal["arm_a"] == 0 and equal["arm_b"] == 0, equal)

    rewards_a = [value for group in groups for value in group["rewards_a"]]
    rewards_b = [value for group in groups for value in group["rewards_b"]]
    lowest = min(rewards_a + rewards_b, default=0.0)
    add("G3a.no_negative_reward", bool(groups) and lowest >= -TOL, {"min": lowest})

    wrong = [(group, index) for group in groups for index, predicted in enumerate(group["predicted"])
             if predicted is not None and predicted != group["gold_overall"]]
    passing = [(group, index) for group in groups for index, ok in enumerate(group["gate"]) if ok]
    wrong_zero = all(group["rewards_a"][index] == 0.0 and group["rewards_b"][index] == 0.0
                     for group, index in wrong)
    passing_min = all(group["rewards_a"][index] >= A_PASSING_MIN - TOL
                      and group["rewards_b"][index] >= B_PASSING_MIN - TOL
                      for group, index in passing)
    add("G3b.gate_and_zero", bool(groups) and wrong_zero and passing_min,
        {"wrong_verdict": len(wrong), "gate_passing": len(passing), "wrong_all_zero": wrong_zero,
         "passing_arm_a_min": A_PASSING_MIN, "passing_arm_b_min": B_PASSING_MIN, "passing_at_least_min": passing_min})

    per_verdict = {"arm_a": _verdict_advantages(groups, "a"), "arm_b": _verdict_advantages(groups, "b")}
    verdict_ok = all(_verdict_advantage_passes(value) for value in per_verdict.values())
    add("G3c.verdict_advantages", bool(groups) and verdict_ok, per_verdict)

    divergence = _divergence(groups)
    divergence_ok = (
        bool(groups)
        and divergence["best_differs_share"] >= 0.10 - TOL
        and divergence["median_abs_gap"] > 0.05 + TOL
    )
    non_approvable = [
        group for group in groups if group.get("gold_overall") in ("not_approvable", "insufficient_information")
    ]
    divergence = {
        **divergence,
        "non_approvable_and_insufficient": _divergence(non_approvable),
        "approvable_unresolved_fact": _approvable_unresolved_fact(groups),
    }
    add("G3d.arm_divergence", divergence_ok, divergence)

    if groups_dir:
        check = _groups_dir_check(groups, groups_dir)
        add("G2.groups_dir_rewards", check["passed"], check["value"])

    return {"passed": all(check["passed"] for check in checks), "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--flags", required=True, help="White Circle flag rows (JSONL), one flags list per group")
    parser.add_argument("--selected", required=True, help="selected.txt: one case ID per line")
    parser.add_argument("--groups-dir", help="a generation directory with arm_a.jsonl and arm_b.jsonl")
    parser.add_argument("--out", required=True, help="gate.json")
    args = parser.parse_args(argv)
    gate = evaluate(args.rollouts, args.cases, args.flags, args.selected, groups_dir=args.groups_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    failed = [check["name"] for check in gate["checks"] if not check["passed"]]
    print(json.dumps({"passed": gate["passed"], "failed": failed}, ensure_ascii=False))
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
