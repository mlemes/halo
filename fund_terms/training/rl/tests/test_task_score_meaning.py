# SPDX-License-Identifier: Apache-2.0
"""Review round 2 (H3): a pair scores only when it sits on the gold's stretch of the filing, is backed by the filing's
own words, and moves toward compliance; other wording of the same fix still scores."""
import json

import pytest

import task_score as ts

PROMPT = (
    "[REGULATORY CONTEXT]\n[r-1] The management fee must not exceed two percent a year.\n\n"
    "[r-2] The manager must name the custodian.\n\n[DOCUMENT]\n"
    "Management fee: the fee is five percent a year of net assets.\n\n"
    "Redemption: quotas are redeemed in thirty days.\n\n"
    "Review date: 2024-05-01"
)
FEE_CLAUSE = "Management fee: the fee is five percent a year of net assets."
GOLD_CONFLICT = {
    "type": "conflict", "clause_id": "MANAGEMENT_FEE", "document_evidence_ids": [FEE_CLAUSE],
    "provision_ids": ["r-1"], "explanation": "too high",
    "edit": {"current_span": "five percent a year", "replacement_span": "two percent a year"}, "question": None,
}
GOLD_MISSING = {
    "type": "insufficient_information", "clause_id": "CUSTODIAN", "document_evidence_ids": [],
    "provision_ids": ["r-2"], "explanation": "no custodian",
    "edit": None, "question": "Which institution is the custodian of the fund?",
}


def conflict(current="five percent a year", replacement="two percent a year", evidence=(FEE_CLAUSE,), clause="FEE"):
    return {**GOLD_CONFLICT, "clause_id": clause, "document_evidence_ids": list(evidence),
            "edit": {"current_span": current, "replacement_span": replacement}}


def missing(question, clause="CUSTODIAN", evidence=()):
    return {**GOLD_MISSING, "question": question, "clause_id": clause, "document_evidence_ids": list(evidence)}


def score(findings, gold_findings, overall="not_approvable"):
    raw = "```json\n" + json.dumps({"overall": overall, "findings": findings}) + "\n```"
    return ts.task_score(raw, {"overall": overall, "findings": gold_findings}, PROMPT)


def test_gold_itself_scores_one():
    assert score([GOLD_CONFLICT], [GOLD_CONFLICT]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "current, replacement",
    [
        ("five percent a year", "no more than two percent a year"),
        ("the fee is five percent a year of net assets", "the fee is two percent a year of net assets"),
    ],
)
def test_equivalent_alternative_edit_scores(current, replacement):
    assert score([conflict(current, replacement)], [GOLD_CONFLICT]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "replacement",
    [
        "ten percent a year",  # opposite: moves away from the rule
        "five percent a year",  # no change
        "thirty days",  # another clause's wording
        "Redemption: quotas are redeemed in thirty days.",  # the current text of another clause
    ],
)
def test_opposite_or_worsening_edit_does_not_score(replacement):
    assert score([conflict(replacement=replacement)], [GOLD_CONFLICT]) == 0.0


def test_edit_on_another_clause_does_not_score():
    other = conflict(current="quotas are redeemed in thirty days", evidence=("Redemption: quotas are redeemed in thirty days.",))
    assert score([other], [GOLD_CONFLICT]) == 0.0


def test_conflict_with_empty_evidence_or_invented_quote_does_not_score():
    assert score([conflict(evidence=())], [GOLD_CONFLICT]) == 0.0
    assert score([conflict(evidence=("Clause 9: the fee is zero.",))], [GOLD_CONFLICT]) == 0.0


def test_evidence_must_overlap_the_gold_evidence():
    unrelated = ("Redemption: quotas are redeemed in thirty days.",)
    assert score([conflict(evidence=unrelated)], [GOLD_CONFLICT]) == 0.0


def test_reintroducing_the_gold_current_span_does_not_score():
    worse = conflict(current="the fee is five percent", replacement="the fee is five percent a year plus more")
    assert score([worse], [GOLD_CONFLICT]) == 0.0


def test_question_about_the_gold_missing_item_scores():
    assert score([missing("Who is the custodian of the fund?")], [GOLD_MISSING], "insufficient_information") == 1.0
    named = missing("Please clarify the point under r-2.")  # round 3 (H3): naming the provision alone is not asking
    assert score([named], [GOLD_MISSING], "insufficient_information") == 0.0


@pytest.mark.parametrize("question", ["What is the weather today?", "q?", "Please clarify the redemption schedule."])
def test_unrelated_question_does_not_score(question):
    assert score([missing(question)], [GOLD_MISSING], "insufficient_information") == 0.0


def test_deletion_gold_scores_a_deletion_and_not_an_addition():
    gold = conflict(current="of net assets", replacement="")
    assert score([conflict(current="of net assets", replacement="")], [gold]) == pytest.approx(1.0)
    assert score([conflict(current="of net assets", replacement="of all assets and more")], [gold]) == 0.0
