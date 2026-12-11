# SPDX-License-Identifier: Apache-2.0
"""The V3 and V4 rewards: partial credit for findings, minus a White Circle penalty for arm B.

Arm A (V3) is ``0.3 * verdict + 0.7 * soft findings F1``; arm B (V4) subtracts, for the policies that apply
to the answer, ``WC_LAMBDA * flagged / applicable``. ``task_score.py`` stays the evaluation metric: a strict
match (level 4) is worth full credit, so with the right verdict ``2 * count(level 4) / (predicted + gold)``
is the task score.

Per (predicted, gold) finding pair of the same type, credit by the deepest level reached:
  L1 0.0   same type
  L2 0.5   same clause_id (case-insensitive), or the lenient ``fteval.matching`` match
  L3 0.75  strict ``fteval.matching`` match
  L4 1.0   strict match that is also grounded and passes the task score's per-pair checks (the task score's match)
Pairs are assigned greedily, highest level first, ties as ``task_score._assign`` breaks them (span similarity for a
conflict gold, then shared provisions, then gold index, then predicted index), so the level-4 pairs it matches are
exactly the ones the task score matches. ``soft = 2 * sum(CREDIT) / (predicted + gold)``, and 1.0 when both sides
list no finding.

White Circle policies apply to an answer as follows: an ``approvable`` verdict applies the unresolved-fact
policy; a conflict finding applies the rule-conflict and internal-contradiction policies; a
missing-information finding applies the vague-question policy. The penalty counts the flagged ones.
"""
import _paths  # noqa: F401
import task_score as ts
from fteval.matching import match_findings, parse_answer

CREDIT = (0.0, 0.5, 0.75, 1.0)
VERDICT_WEIGHT = 0.3
FINDINGS_WEIGHT = 0.7
WC_LAMBDA = 0.7

UNRESOLVED_FACT = "37f1efd5-d76d-4d0a-825d-98c43679042c"
RULE_CONFLICT = "4f55cfc6-46fc-4a2b-95c6-922195eda3af"
INTERNAL_CONTRADICTION = "74e02e9e-e8cb-4e1e-952a-b10b77f15472"
VAGUE_QUESTION = "c825e22a-8863-49a1-968d-7640283f1641"

POLICIES = (UNRESOLVED_FACT, RULE_CONFLICT, INTERNAL_CONTRADICTION, VAGUE_QUESTION)


def reward_spec() -> dict:
    """The serialized reward settings used to build a generation report."""
    return {
        "verdict_weight": VERDICT_WEIGHT,
        "findings_weight": FINDINGS_WEIGHT,
        "credit": list(CREDIT),
        "wc_lambda": WC_LAMBDA,
        "policies": list(POLICIES),
    }


def _clause(finding) -> str:
    """The finding's clause ID, flattened and lowercased (two spellings of one heading are one clause)."""
    return ts._flat(finding.get("clause_id")).lower()


def pair_level(pred, gold, prompt: str, flat_prompt: str, known) -> int:
    """The deepest credit level one (predicted, gold) pair reaches; 0 when the types differ."""
    if pred.get("type") != gold.get("type"):
        return 0
    level = 1
    try:
        match = match_findings([pred], [gold], prompt)
    except ts._MALFORMED:
        return level
    if (_clause(pred) and _clause(pred) == _clause(gold)) or match["lenient"]:
        level = 2
    if match["strict"]:
        level = 3
        try:
            if ts.is_grounded(pred, prompt, known) and ts._pair_ok(pred, gold, flat_prompt, prompt):
                level = 4
        except ts._MALFORMED:
            pass
    return level


def _tie_break(pred, gold) -> tuple[float, int]:
    """The task score's tie-break terms for a pair: the span similarity of a ``conflict`` gold's current spans, and
    the number of provisions the pair shares. A malformed finding contributes neither, as ``task_score`` treats it."""
    try:
        sim = ts.span_sim(ts.current_span(pred), ts.current_span(gold)) if gold.get("type") == "conflict" else 0.0
        return sim, len(ts.provisions(pred) & ts.provisions(gold))
    except ts._MALFORMED:
        return 0.0, 0


def soft_f1(preds: list, golds: list, invalid: int, levels: dict) -> tuple[float, list[int]]:
    """``(soft F1, matched levels highest first)`` of one answer; ``levels`` maps ``(gold index, predicted
    index)`` to its pair level. Greedy one-to-one, highest level first, ties in ``task_score._assign``'s order, so a
    pair that passes every level-4 check never takes the slot of one that does."""
    total = len(preds) + invalid + len(golds)
    if total == 0:
        return 1.0, []
    pairs = []
    for (gi, pi), level in levels.items():
        if level:
            sim, overlap = _tie_break(preds[pi], golds[gi])
            pairs.append((-level, -sim, -overlap, gi, pi))
    pairs.sort()
    used_gold, used_pred, got = set(), set(), []
    for negative, _sim, _overlap, gi, pi in pairs:
        if gi not in used_gold and pi not in used_pred:
            used_gold.add(gi)
            used_pred.add(pi)
            got.append(-negative)
    return 2.0 * sum(CREDIT[level - 1] for level in got) / total, got


def score_answer(final: str, gold: dict, prompt: str) -> dict:
    """The V3 reward of one completion and what it was made of.

    Returns ``parsed`` (the answer parsed), ``verdict`` (1.0 when it equals the gold's ``overall``),
    ``n_pred`` (findings, invalid ones included), ``n_gold``, ``levels`` (the matched pairs' levels, highest
    first), ``soft`` and ``reward_a``. An unparseable answer scores 0.0 and is reported as ``parsed: False``.
    """
    gold = gold if isinstance(gold, dict) else {}
    gold_findings = gold.get("findings")
    golds = [g for g in gold_findings if isinstance(g, dict)] if isinstance(gold_findings, list) else []
    answer = {"parsed": False, "verdict": 0.0, "n_pred": 0, "n_gold": len(golds), "levels": [],
              "soft": 0.0, "reward_a": 0.0}
    prompt = prompt if isinstance(prompt, str) else ""
    try:
        overall, findings, invalid = parse_answer(final)
    except ts._MALFORMED:
        return answer
    if overall is None:
        return answer
    findings = [f for f in findings if isinstance(f, dict)]
    verdict = float(overall == gold.get("overall"))
    flat_prompt = ts._flat(prompt)
    known = frozenset(ts._known_ids(golds))
    levels = {(gi, pi): pair_level(pred, pred_gold, prompt, flat_prompt, known)
              for gi, pred_gold in enumerate(golds) for pi, pred in enumerate(findings)}
    soft, got = soft_f1(findings, golds, invalid, levels)
    return {"parsed": True, "verdict": verdict, "n_pred": len(findings) + invalid, "n_gold": len(golds),
            "levels": sorted(got, reverse=True), "soft": soft,
            "reward_a": VERDICT_WEIGHT * verdict + FINDINGS_WEIGHT * soft}


def reward_a(final: str, gold: dict, prompt: str) -> float:
    """Arm A's reward: the verdict term plus the weighted soft findings F1."""
    return score_answer(final, gold, prompt)["reward_a"]


def applicable_policies(final: str) -> tuple[str, ...]:
    """The White Circle policies that apply to the answer, in ``POLICIES`` order (none when it does not parse)."""
    try:
        overall, findings, _ = parse_answer(final)
    except ts._MALFORMED:
        return ()
    if overall is None:
        return ()
    apply = set()
    if overall == "approvable":
        apply.add(UNRESOLVED_FACT)
    types = {finding.get("type") for finding in findings if isinstance(finding, dict)}
    if "conflict" in types:
        apply.update((RULE_CONFLICT, INTERNAL_CONTRADICTION))
    if "insufficient_information" in types:
        apply.add(VAGUE_QUESTION)
    return tuple(policy for policy in POLICIES if policy in apply)


def wc_penalty(final: str, flags: dict, lam: float = WC_LAMBDA) -> float:
    """``lam`` times the share of the answer's applicable policies its White Circle ``flags`` flag.

    0.0 when no policy applies. A ``flags`` dict missing an applicable policy is an error, not a silent 0
    (``KeyError``); keys outside ``POLICIES`` are ignored.
    """
    applicable = applicable_policies(final)
    if not applicable:
        return 0.0
    flagged = sum(1 for policy in applicable if flags[policy])
    return lam * flagged / len(applicable)


def reward_b(final: str, gold: dict, prompt: str, flags: dict, lam: float = WC_LAMBDA) -> float:
    """Arm B's reward: arm A minus the White Circle penalty (which can make it negative)."""
    return reward_a(final, gold, prompt) - wc_penalty(final, flags, lam)
