# SPDX-License-Identifier: Apache-2.0
"""Blind V6 audit, bilingual adjudication and CPU-only scorer replay."""

import argparse
import hashlib
import json
import re
import secrets
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import audited_rl
import audited_score
import redesign_score
import redesign_wc
from audited_rl import _parse_jsonl, _unique_object, _write_jsonl
from audited_wc import digest

from fund_terms.results import signal_v6

_PINNED_CODE = {
    "signal_v6.py": "6e7eab51613de981bde9e14f26650c4f651ab63f6433cceb424ec6832544a13e",
    "audited_preflight.py": "73de1877d1e26c4b918550d1cdb03aa51579cc4c50e83dbbaa3323a4c68e7f20",
    "collect_rollouts.py": "1e0a2f6e876c6c61f3fb3a33b92e67e9a96087cb75621706725dd632b4baf0df",
    "audited_score.py": "454208b0f893f0fbaddd96ddbd517d7b69a2d085a73c5a75cd5e4ccef0adf8d3",
    "audited_wc.py": "7f76fd86925ef4613e78f0b7eb3d4e79d29a0e824308d1d2c7ba29c8c78bbd28",
    "audited_rl.py": "17104a793867cf5546ef153abefda9c3278352e2cc67e6319b4162b94cc8ac6b",
    "citations.py": "391a38b8a1e708d25d031deee4990e2577aa12868148bdad2f65b0f92953dcaf",
    "task_score.py": "d01156df21051cf007510199565a4c1fa1829098231629aaa32148a040e72fea",
}
_AUDIT_COUNTS = {"zero": 181, "positive": 26}
_MIN_POSSIBLE = 16
_SCHEMA = "v6-redesign-1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[0-9a-f]{32}")
_EQUIVALENT = {"equivalent_question", "equivalent_repair"}
_FINDING_LABELS = _EQUIVALENT | {"partial", "wrong_target", "baseless", "uncertain"}


@dataclass(frozen=True)
class Group:
    case_id: str
    country: str
    prompt: str
    gold: dict
    answers: list[str]
    old_scores: list[dict]


def _verify_pinned_sources():
    for name, sha in audited_rl.reward_spec().items():
        if sha != _PINNED_CODE[name]:
            raise ValueError(f"unexpected legacy reward source hash for {name}")
    rl = Path(__file__).resolve().parent
    for path in (Path(signal_v6.__file__), rl / "audited_preflight.py", rl / "collect_rollouts.py"):
        if hashlib.sha256(path.read_bytes()).hexdigest() != _PINNED_CODE[path.name]:
            raise ValueError(f"unexpected frozen source hash for {path.name}")


def load_release(train, rollouts):
    """Validate and read the original ordered V6 train-only release."""
    _verify_pinned_sources()
    rows, sha = _parse_jsonl(rollouts)
    cases = audited_rl.load_pool(train, audited_rl.DEFAULT_POOL, 4)
    prompts = audited_rl._prompts(cases)
    manifests, manifest_sha = _parse_jsonl(Path(str(rollouts) + ".manifest.json"))
    expected = audited_rl._manifest(prompts, "v6-sft", signal_v6.REVISION, signal_v6.EXPORT)
    if sha != signal_v6.ROLLOUTS or manifests != [dict(expected, rollouts_sha256=sha)]:
        raise ValueError("expected the exact V6 rollout release and manifest")
    groups = []
    for case, row, prompt in zip(cases, rows, prompts, strict=True):
        answers = audited_rl._validate_rollout(row, prompt, "v6-sft", signal_v6.REVISION)
        text = prompt["prompt"][0]["content"]
        gold = json.loads(case["messages"][1]["content"], object_pairs_hook=_unique_object)
        scores = [audited_score.task_score(text, gold, answer) for answer in answers]
        groups.append(Group(case["id"], case["country"], text, gold, answers, scores))
    identity = {
        "train_sha256": expected["train_sha256"],
        "pool_sha256": expected["pool_sha256"],
        "rollouts_sha256": sha,
        "manifest_sha256": manifest_sha,
        "source_sha256": {
            **_PINNED_CODE,
            **{
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (Path(__file__), Path(redesign_score.__file__), Path(redesign_wc.__file__))
            },
        },
    }
    return groups, identity, signal_v6.possible


def _cohort(groups):
    selected = {}
    for group in groups:
        if not group.gold["findings"]:
            continue
        for slot, score in enumerate(group.old_scores):
            if score["correct"]:
                selected[group.case_id, slot] = (group, score["reward"])
    return selected


def _counts(cohort):
    result = dict.fromkeys(_AUDIT_COUNTS, 0)
    for _, reward in cohort.values():
        result["positive" if reward > 0 else "zero"] += 1
    if result != _AUDIT_COUNTS:
        raise ValueError(f"legacy audit cohort differs from the pin ({result})")
    return result


def _blind_row(identifier, group, slot):
    return {"id": identifier, "country": group.country, "prompt": group.prompt, "answer": group.answers[slot]}


def create_audit(out, groups, identity):
    cohort = _cohort(groups)
    counts = _counts(cohort)
    ids = set()
    items = []
    for (case_id, slot), (group, reward) in cohort.items():
        identifier = secrets.token_hex(16)
        if identifier in ids:
            raise RuntimeError("blind ID collision")
        ids.add(identifier)
        items.append(
            (
                _blind_row(identifier, group, slot),
                {"id": identifier, "case_id": case_id, "slot": slot, "reward": reward},
            )
        )
    secrets.SystemRandom().shuffle(items)
    blind, key = zip(*items, strict=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(mode=0o700)
    (out / "private").mkdir(mode=0o700)
    metadata = {
        "schema": _SCHEMA,
        "inputs": identity,
        "cohort": counts,
        "blind_sha256": _write_jsonl(out / "review/blind.jsonl", blind),
        "key_sha256": _write_jsonl(out / "private/key.jsonl", key),
    }
    summary = dict(metadata, audit_sha256=digest(metadata))
    _write_jsonl(out / "summary.json", [summary])
    return summary


def verify_audit(out, expected_sha, groups, identity):
    cohort = _cohort(groups)
    counts = _counts(cohort)
    summaries, _ = _parse_jsonl(out / "summary.json")
    blind, blind_sha = _parse_jsonl(out / "review/blind.jsonl")
    key, key_sha = _parse_jsonl(out / "private/key.jsonl")
    metadata = {
        "schema": _SCHEMA,
        "inputs": identity,
        "cohort": counts,
        "blind_sha256": blind_sha,
        "key_sha256": key_sha,
    }
    if digest(metadata) != expected_sha or summaries != [dict(metadata, audit_sha256=expected_sha)]:
        raise ValueError("audit digest or frozen input identity differs")
    checked = {}
    for public, private in zip(blind, key, strict=True):
        identifier, case_id, slot = private.get("id"), private.get("case_id"), private.get("slot")
        if (
            set(private) != {"id", "case_id", "slot", "reward"}
            or not isinstance(identifier, str)
            or not _ID.fullmatch(identifier)
            or identifier in checked
            or not isinstance(case_id, str)
            or type(slot) is not int
            or (case_id, slot) not in cohort
            or not audited_rl._reward_number(private["reward"])
        ):
            raise ValueError("audit key has a malformed, duplicate or unexpected entry")
        group, reward = cohort.pop((case_id, slot))
        if reward != private["reward"] or public != _blind_row(identifier, group, slot):
            raise ValueError(f"{identifier}: audit prompt, completion or old reward differs")
        checked[identifier] = (group, slot)
    if cohort:
        raise ValueError("audit is missing pinned answers")
    return checked


def _predictions(answer):
    parsed = audited_score._parse(answer)
    if parsed is None:
        raise ValueError("expected a valid audited answer for review")
    return parsed["findings"]


def review_context(checked):
    """Build a reference packet without exposing old reward or rollout order."""
    context = {}
    for identifier, (group, slot) in checked.items():
        answer = group.answers[slot]
        predictions = _predictions(answer)
        score = redesign_score.task_score(group.prompt, group.gold, answer)
        context[identifier] = {
            "id": identifier,
            "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
            "finding_count": len(predictions),
            "references": [
                {
                    "index": index,
                    "sha256": redesign_score.reference_identity(group.prompt, group.gold, index),
                    "finding": ref,
                }
                for index, ref in enumerate(group.gold["findings"])
            ],
            "review_flags": score["review_flags"],
        }
    return context


def _check_judgment(row, item, group, slot, *, resolution):
    fields = {"id", "answer_sha256", "quality", "findings"} | ({"reason"} if resolution else set())
    quality = row.get("quality")
    if (
        set(row) != fields
        or row["answer_sha256"] != item["answer_sha256"]
        or quality not in ("good", "bad", "uncertain")
        or not isinstance(row["findings"], list)
        or len(row["findings"]) != item["finding_count"]
        or (resolution and (not isinstance(row["reason"], str) or not row["reason"].strip()))
    ):
        raise ValueError(f"{item['id']}: invalid or mismatched judgment")
    predictions = _predictions(group.answers[slot])
    for index, finding in enumerate(row["findings"]):
        if not isinstance(finding, dict) or set(finding) != {"label", "reference", "quotes"}:
            raise ValueError(f"{item['id']}: expected a judgment for finding {index}")
        label, reference, quotes = finding["label"], finding["reference"], finding["quotes"]
        if not isinstance(label, str) or label not in _FINDING_LABELS or not isinstance(quotes, dict):
            raise ValueError(f"{item['id']}: invalid finding judgment {index}")
        pred = predictions[index]
        issues = [flag for flag in item["review_flags"] if flag["finding"] == index]
        ambiguous = {flag["id"]: flag for flag in issues if flag["status"] == "ambiguous"}
        if set(quotes) != set(ambiguous):
            raise ValueError(f"{item['id']}: missing or unexpected attribution judgment {index}")
        for issue_id, decision in quotes.items():
            redesign_score.validate_quote_decision(group.prompt, pred, ambiguous[issue_id], decision)
        if label in _EQUIVALENT:
            references = item["references"]
            kind = "equivalent_question" if pred["type"] == audited_score.MISSING else "equivalent_repair"
            if not isinstance(reference, dict) or set(reference) != {"index", "sha256"}:
                raise ValueError(f"{item['id']}: equivalent action needs a reference index and SHA-256")
            target = reference["index"]
            if (
                label != kind
                or type(target) is not int
                or not 0 <= target < len(references)
                or reference["sha256"] != references[target]["sha256"]
                or pred["type"] != references[target]["finding"]["type"]
            ):
                raise ValueError(f"{item['id']}: equivalent action reference differs")
            if pred["edit"] is not None:
                span = pred["edit"]["current_span"]
                ref_span = references[target]["finding"]["edit"]["current_span"]
                if span != ref_span or audited_score._normal(span) == audited_score._action(pred):
                    raise ValueError(f"{item['id']}: equivalent repair needs the exact original span and a change")
            if any(flag["status"] == "false_attribution" for flag in issues) or "unsupported" in quotes.values():
                raise ValueError(f"{item['id']}: unsupported finding cannot be equivalent")
        elif reference is not None:
            raise ValueError(f"{item['id']}: unexpected reference for {label}")


def _read_votes(bundle, audit_sha, context, checked, *, resolution=False):
    if not isinstance(bundle, list) or not bundle or not all(isinstance(row, dict) for row in bundle):
        raise ValueError("expected a JSONL judgment header followed by judgment objects")
    header, *rows = bundle
    fields = {"audit_sha256", "reviewer", "languages", "independent"}
    reviewer = header.get("reviewer")
    if (
        set(header) != fields
        or header["audit_sha256"] != audit_sha
        or not isinstance(reviewer, str)
        or not reviewer.strip()
        or header["languages"] not in (["en", "pt"], ["pt", "en"])
        or header["independent"] is not True
    ):
        raise ValueError("expected a named independent bilingual reviewer and the exact audit digest")
    votes = {}
    for row in rows:
        identifier = row.get("id")
        if not isinstance(identifier, str) or identifier not in context or identifier in votes:
            raise ValueError("duplicate or unexpected judgment ID")
        _check_judgment(row, context[identifier], *checked[identifier], resolution=resolution)
        votes[identifier] = row
    if not resolution and votes.keys() != context.keys():
        raise ValueError("missing bilingual judgments")
    return reviewer.strip().casefold(), votes


def _uncertain(row):
    return row["quality"] == "uncertain" or any(
        finding["label"] == "uncertain" or "uncertain" in finding["quotes"].values() for finding in row["findings"]
    )


def adjudicate(audit_sha, checked, vote_a, vote_b, resolutions=None):
    """Verify complete independent judgments and resolve every disagreement explicitly."""
    context = review_context(checked)
    reviewer_a, a = _read_votes(vote_a, audit_sha, context, checked)
    reviewer_b, b = _read_votes(vote_b, audit_sha, context, checked)
    if reviewer_a == reviewer_b:
        raise ValueError("the two judgment files must come from different reviewers")
    resolved = {}
    if resolutions is not None:
        adjudicator, resolved = _read_votes(resolutions, audit_sha, context, checked, resolution=True)
        if adjudicator in (reviewer_a, reviewer_b):
            raise ValueError("the resolution needs a third independent bilingual reviewer")
    required = {identifier for identifier in context if a[identifier] != b[identifier] or _uncertain(a[identifier])}
    if resolved.keys() != required or any(_uncertain(row) for row in resolved.values()):
        missing = sorted(required - resolved.keys())
        extra = sorted(resolved.keys() - required)
        raise ValueError(f"unresolved judgments or invalid resolutions (missing={missing}, unexpected={extra})")

    decisions = {identifier: resolved.get(identifier, a[identifier]) for identifier in context}
    seen = {}
    variants = defaultdict(lambda: defaultdict(set))
    reviews = {}
    for identifier, decision in decisions.items():
        group, slot = checked[identifier]
        answer = group.answers[slot]
        annotation = (decision["quality"], decision["findings"])
        if seen.setdefault((group.case_id, answer), annotation) != annotation:
            raise ValueError("identical answers to one case have inconsistent adjudications")
        predictions = _predictions(answer)
        finding_reviews, quote_decisions = {}, {}
        for index, finding in enumerate(decision["findings"]):
            label, target = finding["label"], finding["reference"]
            finding_reviews[index] = (label, target["index"] if target else None)
            quote_decisions.update(finding["quotes"])
            if label in _EQUIVALENT:
                action = audited_score._action(predictions[index])
                original = audited_score._action(group.gold["findings"][target["index"]])
                if action != original:
                    variants[group.case_id][target["sha256"]].add(action)
        reviews[group.case_id, slot] = (decision["quality"], finding_reviews, quote_decisions)
    frozen = {
        case_id: {reference: sorted(actions) for reference, actions in refs.items()}
        for case_id, refs in variants.items()
    }
    return frozen, reviews


def load_approval(path, expected_sha, audit_sha, checked):
    """Verify a frozen approval against its audit and recover variants and review decisions."""
    approvals, sha = _parse_jsonl(path)
    if sha != expected_sha or len(approvals) != 1:
        raise ValueError("approval file differs from the pinned SHA-256")
    (approval,) = approvals
    if (
        set(approval) != {"schema", "audit_sha256", "review_a", "review_b", "resolutions", "variants"}
        or approval["schema"] != _SCHEMA
        or approval["audit_sha256"] != audit_sha
    ):
        raise ValueError("approval refers to a different audit")
    variants, reviews = adjudicate(
        audit_sha, checked, approval["review_a"], approval["review_b"], approval["resolutions"]
    )
    if approval["variants"] != variants:
        raise ValueError("approved variants differ from the verified judgments")
    return variants, reviews


def score_slot(group, slot, variants, reviews):
    """Score a frozen rollout slot using approved variants and verified quote decisions."""
    review = reviews.get((group.case_id, slot))
    if review is None and group.gold["findings"] and group.old_scores[slot]["correct"]:
        raise ValueError(f"{group.case_id}/{slot}: missing adjudicated judgment")
    return redesign_score.task_score(
        group.prompt,
        group.gold,
        group.answers[slot],
        variants=variants.get(group.case_id),
        quote_decisions=review[2] if review else None,
    )


def replay(groups, possible, variants, reviews):
    """Report both ceilings and apply the original per-country gate to the permissive one."""
    by_country, by_verdict, mixed = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    unresolved = []
    unresolved_bad_positives = []
    preference_errors = []
    for group in groups:
        scores = []
        compared = {"good": [], "bad": []}
        tally = Counter(groups=1, old_zero_good=0, old_zero_bad=0)
        for slot, (answer, old) in enumerate(zip(group.answers, group.old_scores, strict=True)):
            score = score_slot(group, slot, variants, reviews)
            quality, findings, _ = reviews.get((group.case_id, slot), (None, {}, {}))
            old_positive, positive = old["reward"] > 0, score["reward"] > 0
            baseline_error = quality == "bad" and old_positive
            control_error = quality == "bad" and positive
            scores.append(score)
            if quality in compared:
                compared[quality].append(slot)
            if control_error:
                unresolved_bad_positives.append(
                    {"case_id": group.case_id, "slot": slot, "old_reward": old["reward"], "reward": score["reward"]}
                )
            if quality and not old_positive:
                tally[f"old_zero_{quality}"] += 1
            for label, _ in findings.values():
                tally[f"review_label:{label}"] += 1
                if not old_positive:
                    tally[f"old_zero_label:{label}"] += 1
            for issue in score["review_flags"]:
                if issue["status"] == "ambiguous" and issue["decision"] is None:
                    unresolved.append({"case_id": group.case_id, "slot": slot, "issue": issue["id"]})
            pred = audited_score._parse(answer)
            false_approval = (
                group.gold["overall"] != "approvable" and pred is not None and pred["overall"] == "approvable"
            )
            tally.update(
                Counter(
                    valid=int(score["valid"]),
                    correct=int(score["correct"]),
                    false_approvals=int(false_approval),
                    old_positive=int(old_positive),
                    positive=int(positive),
                    recovered=int(not old_positive and positive),
                    lost=int(old_positive and not positive),
                    locations=score["L"],
                    evidence=score["M"],
                    actions=score["U"],
                    quote_rejections=sum(
                        flag["status"] == "false_attribution" or flag["decision"] is False
                        for flag in score["review_flags"]
                    ),
                    ambiguous_quotes=sum(flag["status"] == "ambiguous" for flag in score["review_flags"]),
                    good_positives=int(quality == "good" and old_positive),
                    bad_positives=int(baseline_error),
                    baseline_errors=int(baseline_error),
                    control_errors=int(control_error),
                )
            )
            if (
                pred
                and pred["overall"] == "not_approvable"
                and any(f["type"] == audited_score.MISSING for f in pred["findings"])
            ):
                tally["mixed_answer_questions"] += sum(f["type"] == audited_score.MISSING for f in pred["findings"])
        for bad in compared["bad"]:
            for good in compared["good"]:
                if scores[bad]["reward"] > scores[good]["reward"]:
                    preference_errors.append({"case_id": group.case_id, "favored": bad, "better": good})
        rewards = {s["reward"] for s in scores}
        correct_rewards = [s["reward"] for s in scores if s["correct"]]
        is_possible = possible(scores)
        tally.update(
            Counter(
                possible=int(is_possible),
                possible_action=int(is_possible and bool(group.gold["findings"])),
                ties=int(len(rewards) == 1),
                old_ties=int(len({s["reward"] for s in group.old_scores}) == 1),
                correct_pair_ties=sum(count * (count - 1) // 2 for count in Counter(correct_rewards).values()),
                correct_pairs=len(correct_rewards) * (len(correct_rewards) - 1) // 2,
            )
        )
        by_country[group.country].update(tally)
        by_verdict[f"{group.country}/{group.gold['overall']}"].update(tally)
        types = {ref["type"] for ref in group.gold["findings"]}
        if audited_score.MISSING in types and len(types) > 1:
            mixed[group.country].update(tally)
    below_minimum = [
        country for country in ("BR", "US") if by_country.get(country, {}).get("possible", 0) < _MIN_POSSIBLE
    ]
    return {
        "schema": _SCHEMA,
        "by_country": by_country,
        "by_country_verdict": by_verdict,
        "mixed_reference_questions": mixed,
        "unresolved": unresolved,
        "unresolved_bad_positives": unresolved_bad_positives,
        "min_possible_per_country": _MIN_POSSIBLE,
        "below_minimum": below_minimum,
        "preference_errors": preference_errors,
        "blocked": bool(unresolved or below_minimum or preference_errors),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "audit": "Write the blind review packet and print its digest.",
        "review-context": "Write answer digests, reference identities and quote issues for reviewers.",
        "adjudicate": "Freeze concordant bilingual judgments and print the approval digest.",
        "replay": "Report the four-slot ceiling and exit 2 when it is blocked.",
    }
    for command, description in descriptions.items():
        sub = subcommands.add_parser(command, help=description, description=description)
        for arg in ("train", "rollouts", "out"):
            sub.add_argument(f"--{arg}", type=Path, required=True)
        if command != "audit":
            sub.add_argument("--audit", type=Path, required=True)
            sub.add_argument("--audit-sha256", required=True)
        if command == "adjudicate":
            for arg in ("review-a", "review-b", "resolutions"):
                sub.add_argument(f"--{arg}", type=Path, required=arg != "resolutions")
            sub.epilog = (
                "Each JSONL starts with audit_sha256, reviewer, languages [en, pt], and independent true. "
                "Each judgment has id, answer_sha256, quality (good/bad/uncertain), and findings in answer order. "
                "Each finding has label (equivalent_question/equivalent_repair/partial/wrong_target/baseless/uncertain), "
                "reference (null or {index, sha256} for equivalents), and quotes "
                "(ambiguous issue ID to filing/rule:<ID>/nonliteral/unsupported/uncertain). "
                "Each resolution also has reason."
            )
        if command == "replay":
            sub.add_argument("--approval", type=Path, required=True)
            sub.add_argument("--approval-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        groups, identity, possible = load_release(args.train, args.rollouts)
        if args.command == "audit":
            print(create_audit(args.out, groups, identity)["audit_sha256"])  # noqa: T201
            return 0
        if not _SHA256.fullmatch(args.audit_sha256):
            raise ValueError("expected the exact audit SHA-256")
        checked = verify_audit(args.audit, args.audit_sha256, groups, identity)
        if args.command == "review-context":
            _write_jsonl(args.out, review_context(checked).values())
            return 0
        if args.command == "adjudicate":
            approval = {
                "schema": _SCHEMA,
                "audit_sha256": args.audit_sha256,
                "review_a": _parse_jsonl(args.review_a)[0],
                "review_b": _parse_jsonl(args.review_b)[0],
                "resolutions": _parse_jsonl(args.resolutions)[0] if args.resolutions else None,
            }
            approval["variants"], _ = adjudicate(
                args.audit_sha256, checked, approval["review_a"], approval["review_b"], approval["resolutions"]
            )
            print(_write_jsonl(args.out, [approval]))  # noqa: T201
            return 0
        variants, reviews = load_approval(args.approval, args.approval_sha256, args.audit_sha256, checked)
        report = replay(groups, possible, variants, reviews)
        _write_jsonl(args.out, [dict(report, audit_sha256=args.audit_sha256, approval_sha256=args.approval_sha256)])
        return 2 if report["blocked"] else 0
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
