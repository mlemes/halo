# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the task reward and the case selection."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_rollouts import select_cases, stratum  # noqa: E402
import soft_reward  # noqa: E402
from task_score import case_gold, case_prompt, score_case_completions, task_score  # noqa: E402

PROMPT = """Você é um revisor.

[CONTEXTO REGULATÓRIO]
# Ruleset t@2026-01-01

[redação aplicável à data de revisão | versão: v1]

[r-1] Um fundo deve cobrar taxa justa.
[r-2] O resgate ocorre em D+1.

[DOCUMENTO]
[c-1] O fundo paga o resgate em D+0.
[c-2] A taxa é de 90%.

Data de revisão: 2026-01-15"""

CONFLICT = {
    "type": "conflict",
    "clause_id": "c-1",
    "document_evidence_ids": ["c-1"],
    "provision_ids": ["r-2"],
    "edit": {"current_span": "O fundo paga o resgate em D+0.", "replacement_span": "O fundo paga o resgate em D+1."},
}
MISSING = {
    "type": "insufficient_information",
    "clause_id": "c-2",
    "document_evidence_ids": [],
    "provision_ids": ["r-1"],
    "question": "Qual é a taxa?",
}


def case(findings, overall="not_approvable", case_id="case-1", split="train"):
    gold = {"overall": overall, "findings": findings}
    return {
        "id": case_id,
        "split": split,
        "review_date": "2026-01-15",
        "messages": [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": json.dumps(gold)}],
    }


def raw(findings, overall="not_approvable"):
    return json.dumps({"overall": overall, "findings": findings})


def test_helpers_read_the_right_messages():
    one = case([CONFLICT])
    assert case_prompt(one) == PROMPT
    assert case_gold(one)["overall"] == "not_approvable"


def test_perfect_answer_scores_one():
    one = case([CONFLICT, MISSING])
    assert task_score(raw([CONFLICT, MISSING]), case_gold(one), PROMPT) == 1.0


def test_wrong_verdict_scores_zero():
    one = case([CONFLICT])
    assert task_score(raw([CONFLICT], overall="approvable"), case_gold(one), PROMPT) == 0.0


def test_unparseable_scores_zero():
    one = case([CONFLICT])
    assert task_score("not json at all", case_gold(one), PROMPT) == 0.0


def test_missing_finding_halves_strict_f1():
    one = case([CONFLICT, MISSING])
    assert task_score(raw([CONFLICT]), case_gold(one), PROMPT) == 2.0 * 1 / (1 + 2)


TIE_PROMPT = """Você é um revisor.

[CONTEXTO REGULATÓRIO]
# Ruleset t@2026-01-01

[r-1] Um fundo deve cobrar taxa justa.
[r-2] O resgate ocorre em D+1.
[r-3] A taxa é divulgada.

[DOCUMENTO]
[c-1] O fundo paga o resgate em D+0.
[c-2] A taxa é de 90%.

Data de revisão: 2026-01-15"""


def gap(provisions, question):
    return {"type": "insufficient_information", "clause_id": "c-1", "document_evidence_ids": [],
            "provision_ids": provisions, "question": question}


def test_the_soft_findings_tie_order_is_the_task_scores():
    """Provision overlap, not index order, decides which pair takes a slot: gold 0 with {r-1,r-2} and gold 1 with
    {r-3}, predicted 0 with {r-1,r-3} and predicted 1 with {r-1,r-2}. Every pair but (1, 1) passes the level-4 checks,
    so ascending (gold, predicted) index order matches only (0, 0) and one pair, while the task score's overlap-first
    order matches (0, 1) and (1, 0)."""
    gold = {"overall": "not_approvable",
            "findings": [gap(["r-1", "r-2"], "Qual é a taxa justa?"), gap(["r-3"], "Qual é a taxa divulgada?")]}
    answer = raw([gap(["r-1", "r-3"], "Qual é a taxa divulgada?"), gap(["r-1", "r-2"], "Qual é a taxa justa?")])

    scored = soft_reward.score_answer(answer, gold, TIE_PROMPT)
    level4 = sum(1 for level in scored["levels"] if level == 4)

    assert level4 == 2
    assert 2.0 * level4 / (scored["n_pred"] + scored["n_gold"]) == task_score(answer, gold, TIE_PROMPT) == 1.0


def test_extra_finding_halves_strict_f1():
    one = case([CONFLICT])
    extra = {
        "type": "conflict",
        "clause_id": "c-2",
        "document_evidence_ids": ["c-2"],
        "provision_ids": ["r-1"],
        "edit": {"current_span": "A taxa é de 90%.", "replacement_span": "A taxa é de 1%."},
    }
    assert task_score(raw([CONFLICT, extra]), case_gold(one), PROMPT) == 2.0 * 1 / (2 + 1)


def test_invalid_findings_count_as_predictions():
    one = case([CONFLICT])
    assert task_score(raw([CONFLICT, {"type": "bogus"}]), case_gold(one), PROMPT) == 2.0 * 1 / (2 + 1)


def test_clean_case():
    one = case([], overall="approvable")
    assert task_score(raw([], overall="approvable"), case_gold(one), PROMPT) == 1.0
    assert task_score(raw([MISSING], overall="approvable"), case_gold(one), PROMPT) == 0.0
    assert task_score(raw([], overall="not_approvable"), case_gold(one), PROMPT) == 0.0


def test_completions_are_scored_one_by_one():
    one = case([CONFLICT])
    assert score_case_completions([raw([CONFLICT]), "garbage"], one) == [1.0, 0.0]


def test_strata():
    assert stratum(case([], overall="approvable")) == "clean"
    assert stratum(case([CONFLICT])) == "conflict"
    assert stratum(case([CONFLICT, MISSING])) == "missing_evidence"


def bucket_cases():
    cases = []
    for index in range(6):
        cases.append(case([], overall="approvable", case_id=f"clean-{index}"))
        cases.append(case([CONFLICT], case_id=f"conflict-{index}"))
        cases.append(case([MISSING], overall="insufficient_information", case_id=f"missing-{index}"))
    cases.append(case([], overall="approvable", case_id="validation-only", split="validation"))
    return cases


def test_selection_balances_strata_and_skips_other_splits():
    selected = select_cases(bucket_cases(), 4, seed=0)
    assert len(selected) == 4
    counts = {name: sum(stratum(one) == name for one in selected) for name in ("clean", "conflict", "missing_evidence")}
    assert counts == {"clean": 2, "conflict": 1, "missing_evidence": 1}
    assert all(one["split"] == "train" for one in selected)


def test_short_stratum_yields_its_share():
    cases = [one for one in bucket_cases() if stratum(one) != "conflict"][:3]
    cases += [case([CONFLICT], case_id="only-conflict")]
    cases.append(case([], overall="approvable", case_id="clean-extra"))
    selected = select_cases(cases, 5, seed=1)
    counts = {name: sum(stratum(one) == name for one in selected) for name in ("clean", "conflict", "missing_evidence")}
    assert counts == {"clean": 3, "conflict": 1, "missing_evidence": 1}


def test_selection_is_deterministic_per_seed():
    cases = bucket_cases()
    first = [one["id"] for one in select_cases(cases, 6, seed=3)]
    assert first == [one["id"] for one in select_cases(cases, 6, seed=3)]
    assert first != [one["id"] for one in select_cases(cases, 6, seed=4)]


def test_selection_caps_and_edges():
    cases = bucket_cases()
    assert len(select_cases(cases, 100, seed=0)) == 18
    assert select_cases(cases, 0, seed=0) == []
