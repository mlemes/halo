# SPDX-License-Identifier: Apache-2.0
"""Offline composition of task scores, calibration and audited interventions."""

import copy
import json
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import redesign_influence as influence
from audited_score import task_score
from redesign import Group
from redesign_wc import VerifiedReceipt, digest, require_utc

COUNTRIES = ("BR", "US")
VERDICTS = ("approvable", "insufficient_information", "not_approvable")


def _fixture():
    groups, scores, receipts = [], [], []
    for country, verdict in product(COUNTRIES, VERDICTS):
        case_id = country + "/" + verdict
        prompt = f"{case_id}\n[REGULATORY CONTEXT]\n[term] State the deadline.\n[DOCUMENT]\n[c] Payment in 80 days."
        gap = verdict == VERDICTS[1]
        finding = {
            "type": verdict if gap else "regulatory_violation",
            "clause_id": "c",
            "document_evidence_ids": ["c"],
            "provision_ids": ["term"],
            "explanation": "There is an issue.",
            "question": "When is payment due?" if gap else None,
            "edit": None if gap else {"current_span": "80 days", "replacement_span": "7 days"},
        }
        gold = {"overall": verdict, "findings": [] if verdict == "approvable" else [finding]}
        answers = [json.dumps(gold), "invalid", "invalid", "  "]
        base = [task_score(prompt, gold, answer) for answer in answers]
        groups.append(Group(case_id, country, prompt, gold, answers, base))
        scores.append(base)
        slots = [
            {"receipt": case_id + str(i) if answer.strip() else None, "excerpt": None}
            for i, answer in enumerate(answers)
        ]
        receipts.append({"case_id": case_id, "answers_sha256": digest(answers), "slots": slots})
    calibration = {
        "passed": True,
        "synthetic": False,
        "condition": "new_original",
        "identities": {"new_original": {"condition": "new_original"}},
        "event_ids": ["old-id"],
    }
    run = {"condition": "new_original", "groups": receipts, "budget": {"events": 36, "cost_microusd": 18}}
    return groups, scores, calibration, run


def _verified(prompt, answer, receipt, identity, *, excerpt):
    if not answer.strip():
        assert receipt is None
        return None
    flags = {"unhelpful": False, "contradicted": True}
    now = require_utc("2026-12-13T06:00:00Z")
    return VerifiedReceipt(flags, (receipt,), 2, 0, 1, 100, 25, 130, 130, ("test",), now, now)


def test_every_nonblank_slot_is_checked_and_ties_are_kept():
    with patch("redesign_influence.verify_receipt", side_effect=_verified) as verify:
        report, items, key = influence.analyze(*_fixture(), blind_secret=b"x" * 32)
    assert verify.call_count == 24
    assert report["prompts"] == 6
    assert report["provenance"]["usage"]["cost_microusd"] == 18
    assert not key["sides"] and not items


@pytest.mark.parametrize(
    "mutant", ["missing", "swapped", "duplicate", "cross_stage", "budget", "failed", "selector", "synthetic"]
)
def test_no_coverage_budget_or_calibration_bypass(mutant):
    groups, scores, calibration, run = copy.deepcopy(_fixture())
    first = run["groups"][0]
    if mutant == "missing":
        first["slots"].pop()
    elif mutant == "swapped":
        first["answers_sha256"] = "a" * 64
    elif mutant == "duplicate":
        first["slots"][0]["receipt"] = first["slots"][1]["receipt"]
    elif mutant == "cross_stage":
        first["slots"][0]["receipt"] = "old-id"
    elif mutant == "budget":
        run["budget"]["cost_microusd"] -= 1
    elif mutant == "selector":
        run["condition"] = "new_excerpt"
    elif mutant == "failed":
        calibration["passed"] = False
    else:
        calibration["synthetic"] = True
    with patch("redesign_influence.verify_receipt", side_effect=_verified), pytest.raises(ValueError):
        influence.analyze(groups, scores, calibration, run, blind_secret=b"x" * 32)


def test_ceiling_stops_before_policy_or_receipt_inputs(tmp_path):
    args = SimpleNamespace(
        train=None,
        rollouts=None,
        audit=None,
        audit_sha256="a",
        approval=None,
        approval_sha256="b",
        out=tmp_path / "unexpected",
    )
    with (
        patch.object(influence.redesign, "load_release", return_value=([], {}, None)),
        patch.object(influence.redesign, "verify_audit", return_value={}),
        patch.object(influence.redesign, "load_approval", return_value=({}, {})),
        patch.object(influence.redesign, "replay", return_value={"blocked": True}),
        patch.object(influence.redesign_calibration, "load_calibration") as load,
        pytest.raises(ValueError, match="reviewed replay"),
    ):
        influence.evaluate(args)
    load.assert_not_called()
    assert not args.out.exists()
