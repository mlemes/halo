"""Offline diagnostics and readiness checks for paired audited rewards."""

from collections import Counter
from hashlib import sha256
from hmac import compare_digest
from hmac import digest as hmac_digest
from itertools import combinations, product
from math import isfinite
from re import fullmatch

from audited_preflight import contrast, review_passed
from audited_rl import BLOCK_SIZE, STRATUM_VERDICT
from audited_score import _parse
from audited_wc import digest
from redesign_wc import policy_reward

from halo.trainers.grpo.objective.advantages import compute_group_advantages

COUNTRIES = ("BR", "US")
VERDICTS = tuple(sorted(set(STRATUM_VERDICT.values())))
FLAGS = frozenset(("unhelpful", "contradicted"))
MIN_PROMPTS = 192
PER_COUNTRY = 16
VARIANTS = ("a", "b", "without_question")
ADVANTAGE_TOLERANCE = 1e-8


def _reward(value):
    return type(value) in (int, float) and 0 <= value <= 1


def group_diagnostics(rewards, correct, flags):
    """Compare four ordered answers with Halo z_norm at emphasis 1.0.

    A null flag represents a blank, which must have zero reward and a wrong verdict.
    The aggregate verifies blankness against the answer text.
    """
    if not (len(rewards) == len(correct) == len(flags) == 4):
        raise ValueError("expected four rewards, correctness labels and flag slots")
    rewards_b, without_question = [], []
    for reward, ok, flag in zip(rewards, correct, flags, strict=True):
        if not _reward(reward) or type(ok) is not bool:
            raise ValueError("invalid reward or verdict correctness")
        if flag is None:
            if reward != 0 or ok:
                raise ValueError("a blank answer must have zero reward and an incorrect verdict")
            rewards_b.append(0.0)
            without_question.append(0.0)
            continue
        if not isinstance(flag, dict) or flag.keys() != FLAGS or any(type(v) is not bool for v in flag.values()):
            raise ValueError("expected two Boolean policy flags")
        rewards_b.append(policy_reward(reward, flag))
        without_question.append(policy_reward(reward, {**flag, "unhelpful": False}))

    advantages = {
        name: compute_group_advantages(values, "z_norm", 1.0)
        for name, values in zip(VARIANTS, (rewards, rewards_b, without_question), strict=True)
    }
    pair_ranks = {name: [] for name in VARIANTS}
    for i, j in combinations((i for i, ok in enumerate(correct) if ok), 2):
        for name, values in advantages.items():
            difference = values[i] - values[j]
            pair_ranks[name].append(int(difference > ADVANTAGE_TOLERANCE) - int(difference < -ADVANTAGE_TOLERANCE))
    changes, reversals = {}, {}
    for name in VARIANTS[1:]:
        ranks = list(zip(pair_ranks["a"], pair_ranks[name], strict=True))
        changes[name] = sum(a != b for a, b in ranks)
        reversals[name] = sum(a * b < 0 for a, b in ranks)
    return {
        "contrast": contrast(advantages["a"], advantages["b"], correct),
        "without_question": contrast(advantages["a"], advantages["without_question"], correct),
        "reversal": bool(reversals["b"]),
        "rank_changes": changes,
        "rank_reversals": reversals,
        "advantages": advantages,
        "rewards_b": rewards_b,
    }


def _message(messages, role):
    if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict):
        raise ValueError(f"expected one {role} message")
    message = messages[0]
    if message.keys() != {"role", "content"} or message["role"] != role or not isinstance(message["content"], str):
        raise ValueError(f"invalid {role} message")
    return message["content"]


def _tally(counts, result, scores, flags, parsed, verdict):
    questions = [
        answer is not None and any(f["question"] is not None for f in answer["findings"]) for answer in parsed
    ]
    counts["groups"] += 1
    counts["question_answers"] += sum(questions)
    counts["policy_coverage"] += sum(flag is not None for flag in flags)
    counts["blank"] += sum(flag is None for flag in flags)
    counts["contradicted_answers"] += sum(flag is not None and flag["contradicted"] for flag in flags)
    counts["unhelpful_answers"] += sum(flag is not None and flag["unhelpful"] for flag in flags)
    counts["rejection_question_answers"] += sum(
        has_question and answer["overall"] == "not_approvable"
        for has_question, answer in zip(questions, parsed, strict=True)
    )
    if verdict == "not_approvable":
        counts["unhelpful_on_rejection_prompts"] += sum(flag is not None and flag["unhelpful"] for flag in flags)
    for name, advantages in result["advantages"].items():
        counts[f"{name}_active_groups"] += any(abs(value) > ADVANTAGE_TOLERANCE for value in advantages)
        for value, score, flag in zip(advantages, scores, flags, strict=True):
            positive = value > ADVANTAGE_TOLERANCE
            counts[f"{name}_positive"] += positive
            positive_on_defect = positive and verdict != "approvable"
            counts[f"{name}_positive_on_defect_prompts"] += positive_on_defect
            counts[f"{name}_positive_without_matched_evidence"] += positive_on_defect and score["M"] == 0
            counts[f"{name}_positive_contradicted"] += positive and flag is not None and flag["contradicted"]
        if name == "a":
            continue
        counts[f"{name}_changed_groups"] += any(
            abs(a - b) > ADVANTAGE_TOLERANCE for a, b in zip(result["advantages"]["a"], advantages, strict=True)
        )
        for field in ("rank_changes", "rank_reversals"):
            counts[f"{name}_{field}"] += result[field][name]
            counts[f"{name}_groups_with_{field}"] += bool(result[field][name])
        counts[f"{name}_contrasts"] += result["contrast" if name == "b" else name] is not None


def _blind_commitment(report, expected):
    context = {key: value for key, value in report.items() if key != "blind_commitment_sha256"}
    return digest({"diagnostics": context, "expected": expected})


def diagnostics(arm_a, arm_b, verified_groups, *, blind_secret: bytes, seed: int = 42, provenance=None):
    """Return (report, blind items, private review key) for ordered audited groups.

    Arms use Halo rows with prompt/completions/rewards. The caller verifies and
    aligns receipt-backed groups in that order. Each group contains case_id,
    country, verdict and four scores with reward, correct, M and flags.
    Pass only the blind items to reviewers. Retain the review key for the gate.
    """
    if not isinstance(blind_secret, bytes) or len(blind_secret) < 32 or type(seed) is not int:
        raise ValueError("need a private blind key of at least 32 bytes and an integer selection seed")
    cells = dict.fromkeys(product(COUNTRIES, VERDICTS), 0)
    counts = {country: Counter() for country in COUNTRIES}
    candidates = {country: [] for country in COUNTRIES}
    prompts, ids, inputs, rewards, blocks = set(), set(), [], [], []
    for index, (a, b, group) in enumerate(zip(arm_a, arm_b, verified_groups, strict=True)):
        case_id, country, verdict = (group[key] for key in ("case_id", "country", "verdict"))
        if (country, verdict) not in cells or not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError("invalid country, verdict or duplicate/empty case ID")
        if (
            a.keys() != b.keys()
            or a.keys() != {"prompt", "completions", "rewards"}
            or a["prompt"] != b["prompt"]
            or a["completions"] != b["completions"]
        ):
            raise ValueError("paired inputs or answer order differ")
        prompt = _message(a["prompt"], "user")
        prompt_key = " ".join(prompt.split())
        if not prompt_key or prompt_key in prompts:
            raise ValueError("empty or duplicate prompt")
        answers = [_message(answer, "assistant") for answer in a["completions"]]
        parsed = [_parse(answer) for answer in answers]
        scores = group["scores"]
        correct, flags = [s["correct"] for s in scores], [s["flags"] for s in scores]
        result = group_diagnostics(a["rewards"], correct, flags)
        if (
            list(b["rewards"]) != result["rewards_b"]
            or not all(map(_reward, b["rewards"]))
            or len(answers) != 4
            or any(
                (flag is None) != (not answer.strip())
                or score["correct"] != (obj is not None and obj["overall"] == verdict)
                or not _reward(score["reward"])
                or score["reward"] != reward
                or (not score["correct"] and reward != 0)
                or type(score["M"]) is not int
                or not 0 <= score["M"] <= (len(obj["findings"]) if obj else 0)
                for flag, answer, obj, reward, score in zip(flags, answers, parsed, a["rewards"], scores, strict=True)
            )
        ):
            raise ValueError("invalid score, blank slot or recomputed reward")
        prompts.add(prompt_key)
        ids.add(case_id)
        inputs.append((case_id, a["prompt"], a["completions"]))
        rewards.append((a["rewards"], b["rewards"], group))
        cells[country, verdict] += 1
        if index % BLOCK_SIZE == 0:
            blocks.append(Counter())
        blocks[-1][f"{country}/{verdict}"] += 1
        _tally(counts[country], result, scores, flags, parsed, verdict)
        if result["contrast"] is not None:
            i, j, _ = result["contrast"]
            pair = (case_id, prompt, answers[i], answers[j])
            if answers[i] == answers[j]:
                raise ValueError("contrasting rewards for identical answers")
            candidates[country].append(pair)
    if len(set(cells.values())) != 1 or not prompts:
        raise ValueError("expected equal coverage in all six country and verdict cells")

    selected = []
    for country, pairs in candidates.items():
        for pair in sorted(pairs, key=lambda pair: digest([seed, pair[0]]))[:PER_COUNTRY]:
            _, prompt, first, second = pair
            message = digest(pair).encode()
            blind_id = hmac_digest(blind_secret, b"id:" + message, sha256).hex()
            side = hmac_digest(blind_secret, b"side:" + message, sha256)[0] % 2
            answers = [second, first] if side else [first, second]
            item = {"id": blind_id, "country": country, "prompt": prompt, "answers": answers}
            selected.append((blind_id, item, side))
    selected.sort(key=lambda row: row[0])
    items = [item for _, item, _ in selected]
    report = {
        "prompts": len(prompts),
        "country_verdict": {f"{c}/{v}": n for (c, v), n in cells.items()},
        "block_country_verdict": [dict(block) for block in blocks],
        "by_country": {country: dict(values) for country, values in counts.items()},
        "inputs_sha256": digest(inputs),
        "rewards_sha256": digest(rewards),
        "blind_sha256": digest(items),
    }
    if provenance is not None:
        report["provenance"] = provenance
    expected = {
        "sides": {key: side for key, _, side in selected},
        "opening": hmac_digest(blind_secret, b"review:" + digest(report).encode(), sha256).hex(),
    }
    report["blind_commitment_sha256"] = _blind_commitment(report, expected)
    return report, items, expected


def _sha256(value):
    return isinstance(value, str) and fullmatch(r"[0-9a-f]{64}", value) is not None


def _blind_review_passed(report, items, expected, votes):
    if not (
        isinstance(items, list)
        and isinstance(votes, dict)
        and isinstance(expected, dict)
        and expected.keys() == {"sides", "opening"}
        and isinstance(expected["sides"], dict)
        and _sha256(expected["opening"])
        and _sha256(report.get("blind_commitment_sha256"))
    ):
        return False
    sides = expected["sides"]
    if not all(_sha256(key) and type(side) is int and side in (0, 1) for key, side in sides.items()):
        return False
    try:
        return (
            compare_digest(report["blind_commitment_sha256"], _blind_commitment(report, expected))
            and digest(items) == report.get("blind_sha256")
            and Counter(item["country"] for item in items) == dict.fromkeys(COUNTRIES, PER_COUNTRY)
            and review_passed(items, sides, votes)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _runs_match(report, runs):
    if not isinstance(runs, dict) or runs.keys() != {"a", "b"} or not all(isinstance(r, dict) for r in runs.values()):
        return False
    a, b = runs["a"], runs["b"]
    pins = ("inputs_sha256", "sampler_sha256", "weights_sha256", "settings_sha256")
    return (
        all(_sha256(a.get(k)) and a[k] == b.get(k) for k in pins)
        and a["inputs_sha256"] == report.get("inputs_sha256")
        and all(type(a.get(k)) is int and type(b.get(k)) is int and a[k] == b[k] for k in ("seed", "updates"))
        and a["seed"] >= 0
        and a["updates"] > 0
        and all(run.get("drop_degenerate_groups") is False for run in runs.values())
    )


def offline_gate(report, items, expected, votes, *, runs=None, rehearsal=None, sponsor=None):
    """Check offline readiness from diagnostics and independently verified receipts.

    Each run pins ordered inputs, sampler order, starting weights and normalized
    settings with SHA-256, plus seed, updates and drop_degenerate_groups.
    Rehearsal and sponsor receipts pin the returned plan_sha256. Rehearsal has
    per-arm reloaded/memory/stable Booleans. Sponsor records eligibility,
    measured_cost, paid_fallback, remaining_credit, cost_ceiling and estimated_cost.
    """
    report = report if isinstance(report, dict) else {}
    reviewed = _blind_review_passed(report, items, expected, votes)
    matched = _runs_match(report, runs)
    plan = digest({"diagnostics": report, "runs": runs}) if matched else None
    rehearsal = rehearsal if isinstance(rehearsal, dict) else {}
    sponsor = sponsor if isinstance(sponsor, dict) else {}
    size = report.get("prompts")
    blocks = report.get("block_country_verdict")
    block_cells = {f"{c}/{v}": BLOCK_SIZE // (len(COUNTRIES) * len(VERDICTS)) for c, v in product(COUNTRIES, VERDICTS)}
    balanced = (
        type(size) is int
        and size >= MIN_PROMPTS
        and size % BLOCK_SIZE == 0
        and isinstance(blocks, list)
        and len(blocks) == size // BLOCK_SIZE
        and all(block == block_cells for block in blocks)
        and report.get("country_verdict") == {cell: count * len(blocks) for cell, count in block_cells.items()}
    )
    checks = {
        "balanced_prompts": balanced,
        "blind_review": reviewed,
        "matched_runs": matched,
    }
    for field in ("reloaded", "memory", "stable"):
        result = rehearsal.get(field)
        checks[field] = (
            plan is not None
            and rehearsal.get("plan_sha256") == plan
            and isinstance(result, dict)
            and all(result.get(arm) is True for arm in ("a", "b"))
        )
    cost, credit, ceiling = (sponsor.get(field) for field in ("estimated_cost", "remaining_credit", "cost_ceiling"))
    checks["sponsor"] = (
        plan is not None
        and sponsor.get("plan_sha256") == plan
        and sponsor.get("eligible") is True
        and sponsor.get("measured_cost") is True
        and sponsor.get("paid_fallback") is False
        and all((type(n) is int or (type(n) is float and isfinite(n))) and n > 0 for n in (cost, credit, ceiling))
        and cost is not None
        and credit is not None
        and ceiling is not None
        and cost <= min(credit, ceiling)
    )
    return {"passed": all(checks.values()), "checks": checks, "plan_sha256": plan}
