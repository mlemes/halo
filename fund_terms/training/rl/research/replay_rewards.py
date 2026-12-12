# SPDX-License-Identifier: Apache-2.0
"""Replay saved rollout groups under the old and the current reward settings and report what a GRPO step would see.

Every completion of a saved group ({case_id, prompt, completions}, four completions) is priced under

  old_v1          pre-V5 arm A: ``0.3 * verdict + 0.7 * soft``, no gate, CREDIT (0, .5, .75, 1)
  v2_current      ``soft_reward.reward_a`` as committed (verdict/consistency gate, CREDIT 0/.5/.75/1)
  v2_strict       the same gate with CREDIT (0, .10, .35, 1.0)
  old_additive_b  pre-V5 arm B: ``old_v1 - 0.7 * wc_share`` (``soft_reward.WC_LAMBDA``), negative allowed
  v2_current_b    ``soft_reward.reward_b`` as committed

and the report says, split by country and by gold verdict with denominators: which groups carry a reward spread
(usable for training), the mean reward of right- and wrong-verdict answers and how often a wrong-verdict answer
outscores every right-verdict one, the per-answer advantages Halo would compute (``quantile_norm``, which V3 and
V4 trained on, and ``z_norm``, which V5 uses) by (gold, predicted) verdict cell, the ranking change between
``v2_current`` and ``v2_strict``, and the histogram of the matched pair levels (L1-L4) per finding type.

Three things are read from the real code paths and nothing is reimplemented:

* the gold is ``task_score.case_gold`` of the joined case, never inferred from the answers, and the prompt is
  ``task_score.case_prompt``; a group is priced only when ``build_groups.eligible_reason`` accepts it (four
  completions, a unique train-split case, exactly its single user prompt), as ``select_groups`` does;
* the pair levels are ``soft_reward.score_answer``'s (``soft_reward.pair_level`` per pair, ``soft_reward.soft_f1``
  for the greedy one-to-one assignment), and a variant credit tuple is priced from those levels, so a setting
  only changes what a level is worth, never which pairs match (``soft_reward`` is untouched);
* the advantages are ``halo.trainers.grpo.objective.advantages.compute_group_advantages``, Halo's own function,
  with ``best_completion_emphasis=1.0`` (off) and its +-10 clip, which a group of four cannot reach.

White Circle flags are joined by transcript hash with ``build_groups._wc_index`` and validated with
``build_groups._valid_flags``, as ``build_groups.merge`` does; a group without a valid flag row is priced under
the three arm A settings only and stays out of the arm B denominators.

Usage: replay_rewards.py --rollouts R --cases C [--flags F] [--old-selected S] --out-dir D [--skip-advantages]
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import _paths  # noqa: E402,F401  -- puts fund_terms/eval on sys.path before fteval is imported
import soft_reward as sr  # noqa: E402
import task_score as ts  # noqa: E402
from build_groups import GROUP_SIZE, _read_ids, _text, _valid_flags, _wc_index, eligible_reason  # noqa: E402
from collect_rollouts import read_jsonl  # noqa: E402
from fteval.matching import parse_answer  # noqa: E402
from transcripts import transcript_hash  # noqa: E402

GOLD_VERDICTS = ("not_approvable", "insufficient_information", "approvable")
CREDIT_OLD = (0.0, 0.5, 0.75, 1.0)
CREDIT_STRICT = (0.0, 0.10, 0.35, 1.0)
ARM_A = ("old_v1", "v2_current", "v2_strict")
ARM_B = ("old_additive_b", "v2_current_b")
SETTINGS = ARM_A + ARM_B
ADVANTAGE_METHODS = ("quantile_norm", "z_norm")
RANKING_PAIR = ("v2_current", "v2_strict")
UNPARSEABLE = "unparseable"
LEVELS = 4

SETTING_SPEC = {
    "old_v1": {"formula": "0.3 * verdict + 0.7 * soft", "gate": False, "credit": list(CREDIT_OLD)},
    "v2_current": {"formula": "soft_reward.reward_a", "gate": True, "credit": list(sr.CREDIT)},
    "v2_strict": {"formula": "0.3 + 0.7 * soft when the gate passes", "gate": True, "credit": list(CREDIT_STRICT)},
    "old_additive_b": {"formula": "old_v1 - 0.7 * wc_share", "gate": False, "credit": list(CREDIT_OLD)},
    "v2_current_b": {"formula": "soft_reward.reward_b", "gate": True, "credit": list(sr.CREDIT)},
}


class HaloUnavailable(RuntimeError):
    """Halo's advantage functions could not be imported, so the advantages cannot be computed here."""


def _rows(value) -> list[dict]:
    """A path to a JSONL file or an already parsed sequence of rows (``[]`` for ``None``)."""
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return read_jsonl(value)
    return list(value)


# ------------------------------------------------------------------ the reward settings of one answer


def soft_with_credit(credit, scored: dict) -> float:
    """The soft findings F1 of a scored answer with ``credit`` as the level rewards.

    ``soft_reward.soft_f1`` reads its credit tuple from the module, so the variant is priced from the levels it
    and ``soft_reward.pair_level`` assigned: ``2 * sum(credit) / (predicted + gold)``, with the invalid findings
    counted in the denominator, and ``1.0`` when both sides list no finding. The assignment itself (greedy,
    highest level first) does not depend on the credit values, so only what a level is worth changes. An answer
    that did not parse has no soft F1, as ``soft_reward.score_answer`` reports ``soft: 0.0`` for it.
    """
    if not scored["parsed"]:
        return 0.0
    total = scored["n_pred"] + scored["n_gold"]
    if total == 0:
        return 1.0
    return 2.0 * sum(credit[level - 1] for level in scored["levels"]) / total


def evaluate(final: str, gold: dict, prompt: str, flags: dict | None = None) -> tuple[dict, bool]:
    """One completion's reward under every setting, and whether pricing it failed.

    One ``soft_reward.score_answer`` prices the two gated settings and supplies the levels the two ungated ones
    read through :func:`soft_with_credit`; the old arm B is ``old_v1`` minus ``soft_reward.WC_LAMBDA * wc_share``
    (the V4 term ``soft_reward.wc_penalty`` prices), the current one is ``soft_reward.reward_b_from`` of the same
    score. ``flags`` is the completion's White Circle dict; without it the two arm B settings are left out, so a
    group that has no valid flag row cannot enter an arm B denominator. A pricing failure scores arm A 0.0 (as
    ``build_groups._price`` does) and is reported, never raised: it must not abort a replay.
    """
    predicted = None
    try:
        scored = sr.score_answer(final, gold, prompt)
        if scored["parsed"]:
            predicted = parse_answer(final)[0]
        old = sr.VERDICT_WEIGHT * scored["verdict"] + sr.FINDINGS_WEIGHT * soft_with_credit(CREDIT_OLD, scored)
        strict = (
            sr.VERDICT_WEIGHT + sr.FINDINGS_WEIGHT * soft_with_credit(CREDIT_STRICT, scored)
            if scored["parsed"] and scored["verdict"] and scored["consistent"]
            else 0.0
        )
        rewards = {"old_v1": old, "v2_current": scored["reward_a"], "v2_strict": strict}
        if flags is not None:
            rewards["old_additive_b"] = old - sr.WC_LAMBDA * sr.wc_share(final, flags)
            rewards["v2_current_b"] = sr.reward_b_from(scored, final, flags)
    except Exception:  # noqa: BLE001 - one malformed answer must not abort the replay; the caller counts it
        rewards = dict.fromkeys(ARM_A + (ARM_B if flags is not None else ()), 0.0)
        return {"final": final, "predicted": None, "right": None, "rewards": rewards, "levels": []}, True
    return {
        "final": final,
        "predicted": predicted if predicted in GOLD_VERDICTS else UNPARSEABLE,
        "right": bool(scored["verdict"]) if scored["parsed"] else None,
        "rewards": rewards,
        "levels": matched_levels(final, gold, prompt, scored),
    }, False


def matched_levels(final: str, gold: dict, prompt: str, scored: dict) -> list[tuple[str, int]]:
    """The matched pairs' ``(gold finding type, level)``, highest credit first.

    The level dict is ``soft_reward.score_answer``'s: ``soft_reward.pair_level`` over every (gold, predicted) pair
    with the same flat prompt and known IDs. The assignment is ``soft_reward.soft_f1``'s, run once per gold type:
    a predicted finding has one type, so two pairs of different gold types never contest one slot and the
    per-type runs accept exactly the pairs the joint run accepts. The credits of the per-type runs must add up to
    the answer's own soft F1, or this walk has drifted from ``soft_reward`` and the report refuses.
    """
    gold_findings = gold.get("findings")
    golds = (
        [finding for finding in gold_findings if isinstance(finding, dict)]
        if isinstance(gold_findings, list)
        else []
    )
    try:
        overall, findings, invalid = parse_answer(final)
    except ts._MALFORMED:
        return []
    if overall is None:
        return []
    findings = [finding for finding in findings if isinstance(finding, dict)]
    flat_prompt, known = ts._flat(prompt), frozenset(ts._known_ids(golds))
    levels = {
        (gi, pi): sr.pair_level(predicted, gold_finding, prompt, flat_prompt, known)
        for gi, gold_finding in enumerate(golds)
        for pi, predicted in enumerate(findings)
    }
    matched, credited, total = [], 0.0, len(findings) + invalid + len(golds)
    kinds = {gold_finding.get("type") for gold_finding in golds if isinstance(gold_finding.get("type"), str)}
    for kind in sorted(kinds):
        one_type = {key: level for key, level in levels.items() if golds[key[0]].get("type") == kind}
        _soft, got = sr.soft_f1(findings, golds, invalid, one_type)
        credited += sum(CREDIT_OLD[level - 1] for level in got)
        matched.extend((kind, level) for level in got)
    implied = 1.0 if total == 0 else 2.0 * credited / total
    if not math.isclose(implied, scored["soft"], abs_tol=1e-9):
        raise RuntimeError(
            f"the per-type level walk implies soft {implied!r}, score_answer reports {scored['soft']!r}: "
            "the reward matcher moved, so the level histogram and the rewards no longer describe one answer"
        )
    return sorted(matched, key=lambda pair: -pair[1])


# ------------------------------------------------------------------ loading the groups


def load_groups(rollouts, cases, flags=None, old_ids=None) -> tuple[list[dict], dict]:
    """Price every saved group and report what could not be priced.

    A group is one rollout row, priced with :func:`evaluate` per completion. It is skipped when
    ``build_groups.eligible_reason`` refuses it (not four completions, a missing or duplicated case, not on the
    train split, not prompted exactly), when the case's gold does not parse or names no known verdict. Its White
    Circle flags are joined by transcript hash (``build_groups._wc_index``) and validated per completion
    (``build_groups._valid_flags``); a group without them is kept for arm A and counted as ``missing_flags`` /
    ``bad_flags`` / ``ambiguous_flags``. With ``old_ids`` every group records whether it was in that selection.
    A case that names no country is kept under ``?``, so it still counts in the verdict cells (``select_groups``
    drops it instead, because it cannot spend a country's quota).
    """
    rollouts, cases = _rows(rollouts), _rows(cases)
    cases_by_id: dict = {}
    case_counts: Counter = Counter()
    for case in cases:
        cases_by_id[case.get("id")] = case
        case_counts[case.get("id")] += 1
    matched, ambiguous = _wc_index(_rows(flags)) if flags is not None else ({}, set())
    old_ids = None if old_ids is None else set(old_ids)
    dropped: Counter = Counter()
    groups, scoring_errors = [], 0
    for rollout in rollouts:
        case_id = rollout.get("case_id")
        reason = eligible_reason(rollout, cases_by_id, case_counts, GROUP_SIZE)
        if reason:
            dropped[reason] += 1
            continue
        case = cases_by_id[case_id]
        try:
            gold, prompt = ts.case_gold(case), ts.case_prompt(case)
        except (ts._MALFORMED, IndexError):
            dropped["bad_case"] += 1
            continue
        overall = gold.get("overall") if isinstance(gold, dict) else None
        if overall not in GOLD_VERDICTS:
            dropped["unknown_gold"] += 1
            continue
        finals = [_text(completion) for completion in rollout.get("completions") or []]
        flag_rows = None
        if flags is not None:
            key = transcript_hash(rollout.get("prompt"), rollout.get("completions") or [])
            row = matched.get(key) if key not in ambiguous else None
            applicable = [sr.applicable_policies(final) for final in finals]
            if key in ambiguous:
                dropped["ambiguous_flags"] += 1
            elif row is None:
                dropped["missing_flags"] += 1
            elif _valid_flags(row.get("flags"), applicable, GROUP_SIZE):
                flag_rows = row["flags"]
            else:
                dropped["bad_flags"] += 1
        answers = []
        for index, final in enumerate(finals):
            answer, failed = evaluate(final, gold, prompt, flag_rows[index] if flag_rows else None)
            scoring_errors += failed
            answers.append(answer)
        groups.append({
            "case_id": case_id,
            "country": case.get("country") or "?",
            "gold_overall": overall,
            "selected": None if old_ids is None else case_id in old_ids,
            "answers": answers,
        })
    report = {
        "read": len(rollouts),
        "kept": len(groups),
        "dropped": dict(sorted(dropped.items())),
        "scoring_errors": scoring_errors,
        "group_size": GROUP_SIZE,
        "flags_read": flags is not None,
    }
    return groups, report


# ------------------------------------------------------------------ the metrics


def _mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _split(groups, key) -> dict[str, list[dict]]:
    """``{key: groups}`` in sorted key order, so the report does not depend on input order."""
    out: dict[str, list[dict]] = defaultdict(list)
    for group in groups:
        out[key(group)].append(group)
    return dict(sorted(out.items()))


def _carries(group: dict, setting: str) -> bool:
    """Whether every answer of the group was priced under ``setting`` (arm B needs a flag row)."""
    return all(setting in answer["rewards"] for answer in group["answers"])


def block(groups, setting: str) -> dict:
    """One cell of the report: what ``setting`` does over these groups, with its denominators.

    ``spread_positive`` counts the groups whose four rewards are not all equal (Halo's offline GRPO trains a
    group for its advantage, and drops an all-alike one as degenerate); ``wrong_outscores_right`` counts the
    groups that hold a right-verdict answer and where some wrong-verdict answer scores strictly above every
    right-verdict one, which is the ordering the reward is supposed to avoid. A group's answers are all priced or
    all left out, so the arm B cells exclude the groups without a flag row instead of counting zeros for them. An
    answer that did not parse has no verdict to be right or wrong: it counts in the spread and the mean reward,
    but in neither verdict column.
    """
    rewards, right, wrong, spreads = [], [], [], []
    usable, with_right, wrong_beats = 0, 0, 0
    for group in groups:
        if not _carries(group, setting):
            continue
        usable += 1
        values = [answer["rewards"][setting] for answer in group["answers"]]
        rewards.extend(values)
        spreads.append(max(values) - min(values))
        good = [answer["rewards"][setting] for answer in group["answers"] if answer["right"] is True]
        bad = [answer["rewards"][setting] for answer in group["answers"] if answer["right"] is False]
        right.extend(good)
        wrong.extend(bad)
        if good:
            with_right += 1
            if bad and max(bad) > max(good):
                wrong_beats += 1
    spread_positive = sum(1 for spread in spreads if spread > 0.0)
    return {
        "groups": usable,
        "answers": len(rewards),
        "mean_reward": _mean(rewards),
        "spread_positive": spread_positive,
        "spread_positive_share": spread_positive / usable if usable else None,
        "verdict_right": {"answers": len(right), "mean_reward": _mean(right)},
        "verdict_wrong": {"answers": len(wrong), "mean_reward": _mean(wrong)},
        "wrong_outscores_right": {
            "groups": wrong_beats,
            "of": with_right,
            "share": wrong_beats / with_right if with_right else None,
        },
    }


def reward_report(groups) -> dict:
    """The per-setting blocks, over all groups and split by country, gold verdict and both."""
    return {
        setting: {
            "all": block(groups, setting),
            "by_country": {
                cell: block(rows, setting) for cell, rows in _split(groups, lambda g: g["country"]).items()
            },
            "by_gold_verdict": {
                cell: block(rows, setting) for cell, rows in _split(groups, lambda g: g["gold_overall"]).items()
            },
            "by_country_verdict": {
                cell: block(rows, setting)
                for cell, rows in _split(groups, lambda g: f'{g["country"]}|{g["gold_overall"]}').items()
            },
        }
        for setting in SETTINGS
    }


def halo_advantage_function():
    """Halo's own ``compute_group_advantages``, imported from the trainer (never reimplemented here).

    The module imports torch, accelerate and scipy, so a checkout without them cannot run this section; the flag
    ``--skip-advantages`` records the omission in the report instead of substituting a local formula, which would
    compare Halo's advantages with a look-alike.
    """
    try:
        from halo.trainers.grpo.objective.advantages import compute_group_advantages
    except Exception as error:  # noqa: BLE001 - the operator needs the import error itself, not a rewriting of it
        raise HaloUnavailable(
            f"cannot import halo.trainers.grpo.objective.advantages ({error!r}): run this inside the Halo image, "
            "or pass --skip-advantages to write the report without the advantages"
        ) from error
    return compute_group_advantages


def _cell(gold: str, predicted: str | None) -> str:
    return f"{gold}|{predicted or UNPARSEABLE}"


def advantage_report(groups, setting: str, compute) -> dict:
    """``quantile_norm`` and ``z_norm`` advantages per answer under ``setting``, by (gold, predicted) verdict cell.

    The advantages are Halo's: ``compute`` is ``compute_group_advantages`` and is called as the trainer calls it,
    ``compute(rewards, method, 1.0)``, over the group's four rewards in completion order. ``by_cell`` is the
    review's question -- what one (gold, predicted) cell is worth -- and ``agree``/``disagree`` sum it over the
    cells where the prediction is the gold and where it is not.
    """
    out: dict[str, dict] = {}
    for method in ADVANTAGE_METHODS:
        cells: dict[str, list[tuple[float, float]]] = defaultdict(list)
        agree, disagree, usable = [], [], 0
        for group in groups:
            if not _carries(group, setting):
                continue
            usable += 1
            rewards = [float(answer["rewards"][setting]) for answer in group["answers"]]
            for answer, advantage in zip(group["answers"], compute(rewards, method, 1.0), strict=True):
                pair = (advantage, answer["rewards"][setting])
                cells[_cell(group["gold_overall"], answer["predicted"])].append(pair)
                (agree if answer["right"] else disagree).append(pair)
        out[method] = {
            "groups": usable,
            "answers": len(agree) + len(disagree),
            "by_cell": {
                cell: {
                    "answers": len(pairs),
                    "mean_advantage": _mean(pair[0] for pair in pairs),
                    "mean_reward": _mean(pair[1] for pair in pairs),
                }
                for cell, pairs in sorted(cells.items())
            },
            "agree": {"answers": len(agree), "mean_advantage": _mean(pair[0] for pair in agree)},
            "disagree": {"answers": len(disagree), "mean_advantage": _mean(pair[0] for pair in disagree)},
        }
    return out


def _best(values) -> int | None:
    """The first index of the largest value (``None`` for no answer)."""
    return max(range(len(values)), key=lambda index: (values[index], -index)) if values else None


def kendall_tau_b(left, right) -> float:
    """Kendall's tau-b between two reward orderings of one group (no scipy: tie-corrected by hand).

    ``(concordant - discordant) / sqrt((n0 - ties_left) * (n0 - ties_right))``, ``0.0`` when every pair is tied on
    one side. Ties are the rule rather than a corner here: two answers of one group share a reward whenever they
    agree on the verdict and the findings. A pair tied on one side is neither concordant nor discordant, so it
    lowers tau without counting as a disagreement.
    """
    pairs = list(combinations(range(len(left)), 2))
    if not pairs:
        return 0.0
    concordant = discordant = ties_left = ties_right = 0
    for i, j in pairs:
        left_gap, right_gap = left[i] - left[j], right[i] - right[j]
        ties_left += left_gap == 0
        ties_right += right_gap == 0
        if left_gap and right_gap:
            if left_gap * right_gap > 0:
                concordant += 1
            else:
                discordant += 1
    total = len(pairs)
    denominator = math.sqrt((total - ties_left) * (total - ties_right))
    return (concordant - discordant) / denominator if denominator else 0.0


def _ranking(groups) -> dict:
    """The ranking of ``RANKING_PAIR``'s two settings: how often the best answer changes, and how far it moves."""
    left, right = RANKING_PAIR
    rows, best_changes, discordant, pairs = [], 0, 0, 0
    for group in groups:
        if not (_carries(group, left) and _carries(group, right)):
            continue
        ours = [answer["rewards"][left] for answer in group["answers"]]
        theirs = [answer["rewards"][right] for answer in group["answers"]]
        rows.append(kendall_tau_b(ours, theirs))
        best_changes += _best(ours) != _best(theirs)
        for i, j in combinations(range(len(ours)), 2):
            left_gap, right_gap = ours[i] - ours[j], theirs[i] - theirs[j]
            if left_gap and right_gap:
                pairs += 1
                discordant += left_gap * right_gap < 0
    disturbed = sum(1 for tau in rows if tau < 1.0 - 1e-12)
    return {
        "left": left,
        "right": right,
        "groups": len(rows),
        "best_changes": best_changes,
        "best_changes_share": best_changes / len(rows) if rows else None,
        "mean_kendall_tau_b": _mean(rows),
        "min_kendall_tau_b": min(rows) if rows else None,
        "groups_below_perfect": disturbed,
        "groups_below_perfect_share": disturbed / len(rows) if rows else None,
        "ordered_pairs": pairs,
        "discordant_pairs": discordant,
        "discordant_share": discordant / pairs if pairs else None,
    }


def ranking_report(groups) -> dict:
    """The ranking change between ``RANKING_PAIR``'s settings, over all groups and per gold verdict."""
    return {
        "all": _ranking(groups),
        "by_gold_verdict": {
            cell: _ranking(rows) for cell, rows in _split(groups, lambda g: g["gold_overall"]).items()
        },
    }


def level_histogram(groups) -> dict:
    """Matched pair levels per finding type: how often L3 credit is awarded, and how often L4.

    Counted over the pairs the greedy assignment actually credits (an unmatched pair earns nothing and is not
    here); a pair's type is its gold finding's type, which is the prediction's type too, since only same-type
    pairs reach a level. ``l3_share`` and ``l4_share`` are shares of the matched pairs of that type.
    """
    counts: dict[str, Counter] = defaultdict(Counter)
    for group in groups:
        for answer in group["answers"]:
            for kind, level in answer["levels"]:
                counts[kind][f"L{level}"] += 1

    def summarize(counter: Counter) -> dict:
        matched = sum(counter.values())
        row = {"matched_pairs": matched}
        for level in range(1, LEVELS + 1):
            row[f"L{level}"] = counter[f"L{level}"]
            row[f"L{level}_share"] = counter[f"L{level}"] / matched if matched else None
        return row

    out = {kind: summarize(counter) for kind, counter in sorted(counts.items())}
    out["all"] = summarize(sum(counts.values(), Counter()))
    return out


def _runs(groups) -> list[dict]:
    """The two replays of the review: the V3/V4 selection under the old settings, and every group under V5's.

    Their reward blocks are written without Halo; ``--skip-advantages`` only leaves out the advantage tables, so a
    ``--old-selected`` replay still reports what the old settings paid. Without ``--old-selected`` no group is
    marked selected, so the first run prices nothing and the report says so with ``cases: 0``.
    """
    return [
        {"label": "old_selected", "settings": ["old_v1", "old_additive_b"],
         "cases": [group for group in groups if group["selected"] is True]},
        {"label": "all_groups", "settings": ["v2_current", "v2_strict"], "cases": groups},
    ]


# ------------------------------------------------------------------ the report


def replay(rollouts, cases, flags=None, old_ids=None, *, skip_advantages: bool = False) -> dict:
    """Price the groups and build the whole report; ``skip_advantages`` records why the advantages are missing."""
    groups, loaded = load_groups(rollouts, cases, flags, old_ids)
    runs = _runs(groups)
    report = {
        "inputs": loaded,
        "settings": SETTING_SPEC,
        "rewards": reward_report(groups),
        "runs": [
            {
                "label": run["label"],
                "cases": len(run["cases"]),
                "settings": run["settings"],
                "rewards": {setting: block(run["cases"], setting) for setting in run["settings"]},
            }
            for run in runs
        ],
        "ranking": ranking_report(groups),
        "levels": level_histogram(groups),
    }
    if skip_advantages:
        report["advantages"] = {
            "skipped": "the advantages need Halo's module (torch, scipy): rerun without --skip-advantages, in the image"
        }
        return report
    compute = halo_advantage_function()
    for written, run in zip(report["runs"], runs, strict=True):
        written["advantages"] = {
            setting: advantage_report(run["cases"], setting, compute) for setting in run["settings"]
        }
    report["advantages"] = {
        "halo": {
            "function": "halo.trainers.grpo.objective.advantages.compute_group_advantages",
            "methods": list(ADVANTAGE_METHODS),
            "best_completion_emphasis": 1.0,
        },
    }
    return report


def _fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _share(count, of) -> str:
    return f"{count}/{of}" if of else "0/0"


def markdown(report: dict) -> str:
    """The one-page summary: the numbers the JSON holds, no number it does not."""
    inputs = report["inputs"]
    lines = [
        "# Replaying saved rollout groups under five reward settings",
        "",
        f"{inputs['kept']} of {inputs['read']} groups priced (group size {inputs['group_size']}); "
        f"dropped: {json.dumps(inputs['dropped'])}; scoring errors: {inputs['scoring_errors']}.",
        "Gold is the joined case's (`task_score.case_gold`), never inferred from the answers.",
        "",
        "| setting | formula | gate | credit |",
        "|---|---|---|---|",
    ]
    for name, spec in report["settings"].items():
        lines.append(f"| `{name}` | {spec['formula']} | {'yes' if spec['gate'] else 'no'} | {spec['credit']} |")
    lines += [
        "",
        "The JSON's `runs` repeat sections 1 and 2 per replay: the `--old-selected` groups under `old_v1` and the",
        "old additive arm B, and every group under `v2_current` and `v2_strict`.",
        "",
        "## 1. Groups with a reward spread (usable for training)",
        "",
        "| setting | groups | spread > 0 | share | spread > 0 by gold verdict |",
        "|---|---|---|---|---|",
    ]
    for name in SETTINGS:
        cell = report["rewards"][name]["all"]
        by_verdict = report["rewards"][name]["by_gold_verdict"]
        parts = []
        for verdict in GOLD_VERDICTS:
            cell_of_verdict = by_verdict.get(verdict, {})
            parts.append(
                f"{verdict[:2]} {_share(cell_of_verdict.get('spread_positive', 0), cell_of_verdict.get('groups', 0))}"
            )
        shares = ", ".join(parts)
        lines.append(
            f"| `{name}` | {cell['groups']} | {cell['spread_positive']} | "
            f"{_fmt(cell['spread_positive_share'])} | {shares} |"
        )
    lines += [
        "",
        "## 2. Reward by verdict correctness",
        "",
        "| setting | mean reward, right verdict (n) | mean reward, wrong verdict (n) | wrong outscores every right |",
        "|---|---|---|---|",
    ]
    for name in SETTINGS:
        cell = report["rewards"][name]["all"]
        beats = cell["wrong_outscores_right"]
        lines.append(
            f"| `{name}` | {_fmt(cell['verdict_right']['mean_reward'])} ({cell['verdict_right']['answers']}) | "
            f"{_fmt(cell['verdict_wrong']['mean_reward'])} ({cell['verdict_wrong']['answers']}) | "
            f"{_share(beats['groups'], beats['of'])} ({_fmt(beats['share'])}) |"
        )
    lines += ["", "## 3. Advantages (Halo's own functions)", ""]
    if "skipped" in report["advantages"]:
        lines.append(f"Skipped: {report['advantages']['skipped']}.")
    else:
        lines += [
            "Per-answer mean advantage where the prediction agrees (A) and disagrees (D) with the gold; the full",
            "(gold, predicted) cell table is in the JSON.",
            "",
            "| run | setting | method | A (n) | D (n) |",
            "|---|---|---|---|---|",
        ]
        for run in report["runs"]:
            for setting, per_method in run["advantages"].items():
                for method, cell in per_method.items():
                    lines.append(
                        f"| {run['label']} | `{setting}` | `{method}` | "
                        f"{_fmt(cell['agree']['mean_advantage'])} ({cell['agree']['answers']}) | "
                        f"{_fmt(cell['disagree']['mean_advantage'])} ({cell['disagree']['answers']}) |"
                    )
    ranking = report["ranking"]["all"]
    lines += [
        "",
        f"## 4. Ranking change, `{ranking['left']}` → `{ranking['right']}`",
        "",
        f"Best answer changes in {_share(ranking['best_changes'], ranking['groups'])} groups "
        f"({_fmt(ranking['best_changes_share'])}); mean Kendall tau-b {_fmt(ranking['mean_kendall_tau_b'])} "
        f"(min {_fmt(ranking['min_kendall_tau_b'])}), {_share(ranking['groups_below_perfect'], ranking['groups'])} "
        f"groups not perfectly ordered; {_share(ranking['discordant_pairs'], ranking['ordered_pairs'])} ordered "
        f"pairs discordant ({_fmt(ranking['discordant_share'])}).",
        "",
        "## 5. Matched pair levels per finding type",
        "",
        "| finding type | matched | L1 | L2 | L3 | L4 | L3 share | L4 share |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for kind, row in report["levels"].items():
        counts = " | ".join(str(row[f"L{level}"]) for level in range(1, LEVELS + 1))
        lines.append(
            f"| {kind} | {row['matched_pairs']} | {counts} | {_fmt(row['L3_share'])} | {_fmt(row['L4_share'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", required=True, help="saved rollout rows: {case_id, prompt, completions}")
    parser.add_argument("--cases", required=True, help="the train case rows the rollouts came from")
    parser.add_argument("--flags", help="White Circle flag rows (JSONL); arm B is priced only for these groups")
    parser.add_argument(
        "--old-selected", help="selected.txt of the V3/V4 round: those groups are replayed under old_v1"
    )
    parser.add_argument("--out-dir", required=True, help="writes replay_rewards.json and replay_rewards.md here")
    parser.add_argument("--skip-advantages", action="store_true", help="write the report without Halo's advantages")
    args = parser.parse_args(argv)
    try:
        report = replay(
            read_jsonl(args.rollouts),
            read_jsonl(args.cases),
            read_jsonl(args.flags) if args.flags else None,
            _read_ids(args.old_selected) if args.old_selected else None,
            skip_advantages=args.skip_advantages,
        )
    except HaloUnavailable as error:
        print(f"replay_rewards.py: {error}", file=sys.stderr)
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay_rewards.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "replay_rewards.md").write_text(markdown(report), encoding="utf-8")
    headline = {
        "kept": report["inputs"]["kept"],
        "spread_positive": {name: report["rewards"][name]["all"]["spread_positive"] for name in SETTINGS},
        "advantages": "skipped" if "skipped" in report["advantages"] else "computed",
    }
    print(json.dumps(headline))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
