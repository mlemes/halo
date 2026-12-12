# SPDX-License-Identifier: Apache-2.0
"""Review round 3 (H1, H2, H3, M1): edits compare numbers, units, comparator direction and negation; evidence must be
a recognized slug or a passage at the gold's locus; a question must ask for the gold's missing fact; the exact gold
scores 1.0 even when its replacement wording is on another filing line."""
import copy
import json
from pathlib import Path

import pytest

import task_score as ts

CASES = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "cases.jsonl"

pytestmark = pytest.mark.skipif(
    not CASES.is_file(), reason="eval fixtures are not in git (see eval/fixtures/make_fixtures.py)"
)


@pytest.fixture(scope="module")
def case():
    return json.loads(CASES.read_text(encoding="utf-8").splitlines()[4])


@pytest.fixture(scope="module")
def gold_odd(case):
    full = ts.case_gold(case)
    return {"overall": full["overall"], "findings": [full["findings"][0]]}


def _passage(case):
    prompt = ts.case_prompt(case)
    start = prompt.index("However, the Fund may accept all shares tendered")
    return prompt[start : prompt.index("The Fund will accept the total", start)].strip()


def run(case, gold, finding):
    raw = json.dumps({"overall": gold["overall"], "findings": [finding]})
    return ts.task_score(raw, gold, ts.case_prompt(case))


def variant(gold_odd, case, replacement=None, evidence=None, clause=None):
    finding = copy.deepcopy(gold_odd["findings"][0])
    finding["document_evidence_ids"] = [_passage(case)] if evidence is None else evidence
    if replacement is not None:
        finding["edit"]["replacement_span"] = replacement
    if clause:
        finding["clause_id"] = clause
    return finding


def test_gold_itself_scores_one(case, gold_odd):
    assert run(case, gold_odd, gold_odd["findings"][0]) == 1.0


def test_opposite_comparator_does_not_score(case, gold_odd):
    assert run(case, gold_odd, variant(gold_odd, case, "no fewer than 99 shares")) == 0.0


@pytest.mark.parametrize("replacement", ["less than 99 shares", "fewer than 99 shares", "menos de 99 shares"])
def test_equivalent_comparator_still_scores(case, gold_odd, replacement):
    assert run(case, gold_odd, variant(gold_odd, case, replacement)) == 1.0


@pytest.mark.parametrize("replacement", ["fewer than 100 shares", "fewer than 99 percent", "99 shares", "not fewer than 99 shares"])
def test_changed_number_unit_or_direction_does_not_score(case, gold_odd, replacement):
    assert run(case, gold_odd, variant(gold_odd, case, replacement)) == 0.0


def test_fabricated_clause_with_one_character_evidence_does_not_score(case, gold_odd):
    assert run(case, gold_odd, variant(gold_odd, case, evidence=["a"], clause="made.up")) == 0.0


def test_recognized_slug_evidence_scores(case, gold_odd):
    assert run(case, gold_odd, variant(gold_odd, case, evidence=["offer.6"])) == 1.0


def test_short_fragment_evidence_does_not_score(case, gold_odd):
    assert run(case, gold_odd, variant(gold_odd, case, evidence=["shares"])) == 0.0


def test_evidence_passage_far_from_the_locus_does_not_score(case, gold_odd):
    other = "The Fund will accept the total number of Shares tendered in connection with required minimum distributions"
    assert run(case, gold_odd, variant(gold_odd, case, evidence=[other])) == 0.0


@pytest.fixture(scope="module")
def gold_question(case):
    full = ts.case_gold(case)
    return {"overall": full["overall"], "findings": [full["findings"][3]]}


def test_gold_question_scores_one(case, gold_question):
    assert run(case, gold_question, gold_question["findings"][0]) == 1.0


@pytest.mark.parametrize(
    "question",
    ["What is the weather under sec-23c-3-b-1?", "Please clarify the point under sec-23c-3-b-1.", "q? sec-23c-3-b-1"],
)
def test_question_naming_the_provision_but_unrelated_does_not_score(case, gold_question, question):
    finding = {**gold_question["findings"][0], "question": question}
    assert run(case, gold_question, finding) == 0.0


def test_paraphrased_question_about_the_missing_fact_scores(case, gold_question):
    question = "Is the contingent deferred sales charge deducted from the repurchase proceeds, and is it paid to the Fund?"
    finding = {**gold_question["findings"][0], "question": question}
    assert run(case, gold_question, finding) == 1.0


def test_gold_replacement_already_on_another_line_scores(case):
    # gold's replacement wording is the whole text of another filing line (M1)
    prompt = ts.case_prompt(case)
    line = "Management fee: the fee is two percent a year of net assets."
    prompt = prompt.replace("Review date:", line + "\n\nManagement fee: the fee is five percent a year of net assets.\n\nReview date:")
    gold = {"overall": "not_approvable", "findings": [{
        "type": "conflict", "clause_id": "fee", "document_evidence_ids": ["fee"], "provision_ids": ["sec-23c-3-b-1"],
        "explanation": "x", "question": None,
        "edit": {"current_span": "Management fee: the fee is five percent a year of net assets.", "replacement_span": line},
    }]}
    raw = json.dumps({"overall": "not_approvable", "findings": [gold["findings"][0]]})
    assert ts.task_score(raw, gold, prompt) == 1.0
