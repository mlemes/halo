import json

import pytest

import task_score as ts
from conftest import CONFLICT_SPAN, make_case

PROMPT = ("[CONTEXTO REGULATÓRIO]\n[r-1] rule one\n\n[r-2] rule two\n\n[DOCUMENTO]\n"
          f"[c-1] Clause: {CONFLICT_SPAN} applies.\ntext\nData de revisão: 2024-05-01")
SPAN2 = "epsilon zeta eta theta"
EVIDENCE = f"Clause: {CONFLICT_SPAN} applies."
QUESTION = "Which custodian does the manager disclose?"


def conflict(prov=("r-1",), span=CONFLICT_SPAN):
    return {"type": "conflict", "clause_id": "c", "document_evidence_ids": [EVIDENCE], "provision_ids": list(prov),
            "explanation": "e", "edit": {"current_span": span, "replacement_span": "r"}, "question": None}


def missing(prov=("r-2",)):
    return {"type": "insufficient_information", "clause_id": "c", "document_evidence_ids": [],
            "provision_ids": list(prov), "explanation": "e", "edit": None, "question": QUESTION}


def raw(overall, findings):
    return "```json\n" + json.dumps({"overall": overall, "findings": findings}) + "\n```"


def gold(overall, findings):
    return {"overall": overall, "findings": findings}


NA = "not_approvable"


def sc(pred_overall, pred, gold_overall, gold_f):
    return ts.task_score(raw(pred_overall, pred), gold(gold_overall, gold_f), PROMPT)


def test_unparseable_is_zero():
    assert ts.task_score("hello", gold("approvable", []), PROMPT) == 0
    assert ts.task_score("", gold("approvable", []), PROMPT) == 0


def test_wrong_overall_is_zero_even_with_matching_findings():
    assert sc("insufficient_information", [conflict()], NA, [conflict()]) == 0


def test_both_empty_is_one():
    assert sc("approvable", [], "approvable", []) == 1.0


def test_perfect_single_match():
    assert sc(NA, [conflict()], NA, [conflict()]) == pytest.approx(1.0)


def test_extra_prediction_lowers_f1():
    assert sc(NA, [conflict(), conflict(("r-2",), SPAN2)], NA, [conflict()]) == pytest.approx(2 / 3)


def test_missed_gold_lowers_f1():
    assert sc(NA, [conflict()], NA, [conflict(), conflict(("r-2",), SPAN2)]) == pytest.approx(2 / 3)


def test_two_vs_two_one_match():
    p = [conflict(), conflict(("r-2",), "totally different words here")]
    g = [conflict(), conflict(("r-2",), SPAN2)]
    assert sc(NA, p, NA, g) == pytest.approx(0.5)


def test_pred_empty_gold_nonempty_is_zero():
    assert sc(NA, [], NA, [conflict()]) == 0


def test_pred_nonempty_gold_empty_is_zero():
    assert sc("approvable", [conflict()], "approvable", []) == 0


def test_invalid_findings_count_as_predictions():
    p = [conflict(), {"type": "bogus"}]
    assert sc(NA, p, NA, [conflict()]) == pytest.approx(2 / 3)


def test_only_invalid_findings_with_gold_is_zero():
    assert sc(NA, [{"type": "bogus"}], NA, [conflict()]) == 0


def test_provision_not_in_prompt_fails_strict():
    assert sc(NA, [conflict(("r-1", "r-99"))], NA, [conflict()]) == 0


def test_bracketed_provision_ids_match():
    assert sc(NA, [conflict(("[r-1]",))], NA, [conflict()]) == pytest.approx(1.0)


def test_span_mismatch_fails():
    assert sc(NA, [conflict(span="nothing in common whatsoever")], NA, [conflict()]) == 0


def test_span_outside_the_prompt_is_not_grounded():
    # A near copy of the quoted span scores high on similarity, but it quotes nothing the
    # document says: without the verbatim check it would still match.
    assert sc(NA, [conflict(span=CONFLICT_SPAN + " epsilon")], NA, [conflict()]) == 0


def test_finding_without_clause_is_not_grounded():
    bare = {"type": "insufficient_information", "provision_ids": ["r-2"]}
    assert sc("insufficient_information", [bare], "insufficient_information", [missing()]) == 0.0
    assert sc("insufficient_information", [missing()], "insufficient_information", [missing()]) == pytest.approx(1.0)


def test_ungrounded_finding_still_counts_as_a_prediction():
    bare = {"type": "conflict", "clause_id": "c", "document_evidence_ids": []}
    assert sc(NA, [conflict(), bare], NA, [conflict()]) == pytest.approx(2 / 3)


def test_conflict_needs_a_different_replacement_span():
    empty = conflict()
    empty["edit"] = {"current_span": CONFLICT_SPAN, "replacement_span": ""}
    assert sc(NA, [empty], NA, [conflict()]) == 0
    same = conflict()
    same["edit"] = {"current_span": CONFLICT_SPAN, "replacement_span": CONFLICT_SPAN}
    assert sc(NA, [same], NA, [conflict()]) == 0
    spaced = conflict()
    spaced["edit"] = {"current_span": CONFLICT_SPAN, "replacement_span": f"  {CONFLICT_SPAN}  "}
    assert sc(NA, [spaced], NA, [conflict()]) == 0


def test_missing_evidence_matches_on_provision():
    assert sc("insufficient_information", [missing()], "insufficient_information", [missing()]) == pytest.approx(1.0)
    assert sc("insufficient_information", [missing(("r-1",))], "insufficient_information", [missing()]) == 0


def test_think_block_and_prose_tolerated():
    r = "<think>hmm</think> Here: " + raw(NA, [conflict()])
    assert ts.task_score(r, gold(NA, [conflict()]), PROMPT) == pytest.approx(1.0)


def test_case_helpers(conflict_case):
    assert ts.case_prompt(conflict_case) == conflict_case["messages"][0]["content"]
    g = ts.case_gold(conflict_case)
    assert isinstance(g, dict) and g["overall"] == NA and len(g["findings"]) == 1


def test_score_case_completions(conflict_case):
    good = raw(NA, json.loads(conflict_case["messages"][1]["content"])["findings"])
    out = ts.score_case_completions([good, "garbage", raw("approvable", [])], conflict_case)
    assert out == [pytest.approx(1.0), 0, 0]


def test_malformed_answers_score_zero_without_raising():
    case = make_case("malformed-0", "missing_evidence")
    good = raw("insufficient_information", json.loads(case["messages"][1]["content"])["findings"])
    finding = json.loads(case["messages"][1]["content"])["findings"][0]
    answers = [
        good,
        '```json\n{"overall": [], "findings": []}\n```',
        '```json\n{"overall": "insufficient_information", "findings": {}}\n```',
        raw("insufficient_information", [dict(finding, provision_ids={"r-2": True})]),
        raw("insufficient_information", [dict(finding, clause_id="")]),
        raw("insufficient_information", [dict(finding, document_evidence_ids="c-2")]),
        raw("insufficient_information", [{**finding, "question": None}]),
        '{"overall": ["insufficient_information"], "findings": []}',
    ]
    assert ts.score_case_completions(answers, case) == [pytest.approx(1.0)] + [0.0] * (len(answers) - 1)


def test_score_range_clean_case(clean_case):
    out = ts.score_case_completions([raw("approvable", []), raw(NA, [conflict()])], clean_case)
    assert out == [1.0, 0]
    assert all(0 <= x <= 1 for x in out)
