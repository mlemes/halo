# SPDX-License-Identifier: Apache-2.0
"""Check paired influence on approved training answers without contacting any service."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import redesign
import redesign_calibration
from audited_rl import _unique_object, _write_jsonl
from redesign_intervention import diagnostics, offline_gate
from redesign_wc import digest, policy_reward, require_count, require_fields, verify_receipt


def analyze(groups, scores, calibration, run, *, blind_secret, pins=None):
    """Join independently verified calibration and task scores to every policy event."""
    require_fields(run, ("condition", "budget", "groups"), "influence")
    condition = run["condition"]
    if (
        calibration["passed"] is not True
        or calibration["synthetic"] is not False
        or condition != calibration["condition"]
        or condition not in ("new_original", "new_excerpt")
    ):
        raise ValueError("need a confirmed two-policy condition on real training data")
    identity = calibration["identities"][condition]
    seen = set(calibration["event_ids"])
    budget = require_fields(run["budget"], ("events", "cost_microusd"), "influence budget")
    for name, value in budget.items():
        require_count(value, name)
    usage = Counter(events=0, cost_microusd=0)
    arm_a, arm_b, verified = [], [], []
    for group, row, records in zip(groups, scores, run["groups"], strict=True):
        require_fields(records, ("case_id", "answers_sha256", "slots"), "influence group")
        if records["case_id"] != group.case_id or records["answers_sha256"] != digest(group.answers):
            raise ValueError("receipt group or answer order differs from the pinned release")
        pair = {
            "prompt": [{"role": "user", "content": group.prompt}],
            "completions": [[{"role": "assistant", "content": answer}] for answer in group.answers],
        }
        checked, rewards = [], []
        for answer, score, slot in zip(group.answers, row, records["slots"], strict=True):
            require_fields(slot, ("receipt", "excerpt"), "answer")
            receipt = verify_receipt(group.prompt, answer, slot["receipt"], identity, excerpt=slot["excerpt"])
            flags = None
            if isinstance(slot["excerpt"], dict) and slot["excerpt"].get("mode") == "full_source":
                usage["full_source_answers"] += 1
            if receipt is not None:
                if seen.intersection(receipt.event_ids):
                    raise ValueError("repeated receipt event in calibration or influence")
                seen.update(receipt.event_ids)
                flags = receipt.flags
                usage.update(events=receipt.events, retries=receipt.retries, cost_microusd=receipt.cost_microusd)
                if any(usage[name] > limit for name, limit in budget.items()):
                    raise ValueError("influence exceeds the event or cost budget")
            checked.append({**score, "flags": flags})
            rewards.append(policy_reward(score["reward"], flags) if flags is not None else 0.0)
        arm_a.append({**pair, "rewards": [score["reward"] for score in row]})
        arm_b.append({**pair, "rewards": rewards})
        verified.append(
            {"case_id": group.case_id, "country": group.country, "verdict": group.gold["overall"], "scores": checked}
        )
    provenance = {"condition": condition, "usage": usage, "budget": budget, "pins": pins}
    return diagnostics(arm_a, arm_b, verified, blind_secret=blind_secret, provenance=provenance)


def _input(path, expected_sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("influence inputs differ from the frozen SHA-256")
    return json.loads(raw, object_pairs_hook=_unique_object)


def evaluate(args):
    groups, identity, possible = redesign.load_release(args.train, args.rollouts)
    checked = redesign.verify_audit(args.audit, args.audit_sha256, groups, identity)
    variants, reviews = redesign.load_approval(args.approval, args.approval_sha256, args.audit_sha256, checked)
    ceiling = redesign.replay(groups, possible, variants, reviews)
    if ceiling["blocked"]:
        raise ValueError("reviewed replay blocked by the ceiling, attributions or reversed preferences")
    calibration = redesign_calibration.load_calibration(args.train, args.calibration, args.calibration_sha256)
    run = _input(args.influence, args.influence_sha256)
    scores = [[redesign.score_slot(group, i, variants, reviews) for i in range(4)] for group in groups]
    pins = {
        key: getattr(args, key)
        for key in ("audit_sha256", "approval_sha256", "calibration_sha256", "influence_sha256")
    }
    pins["bad_positive_count"] = len(ceiling["unresolved_bad_positives"])
    report, items, expected = analyze(
        groups, scores, calibration, run, blind_secret=args.blind_key.read_bytes(), pins=pins
    )
    votes = json.loads(args.votes.read_bytes(), object_pairs_hook=_unique_object) if args.votes else None
    plan = json.loads(args.plan.read_bytes(), object_pairs_hook=_unique_object) if args.plan else {}
    if not isinstance(plan, dict) or plan.keys() - {"runs", "rehearsal", "sponsor"}:
        raise ValueError("plan must contain only runs, rehearsal and sponsor")
    gate = offline_gate(report, items, expected, votes, **plan)
    args.out.mkdir(mode=0o700, parents=True)
    _write_jsonl(args.out / "review/blind.jsonl", items)
    _write_jsonl(args.out / "private/diagnostics.json", [{"report": report, "gate": gate}])
    return 0 if gate["passed"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "rollouts", "blind-key", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "approval", "calibration", "influence"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--votes", type=Path, help="Blind ID to preferred answer index (0/1) or tie (-1)")
    parser.add_argument("--plan", type=Path, help="Run pins, rehearsal and sponsor receipts")
    args = parser.parse_args(argv)
    try:
        return evaluate(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
