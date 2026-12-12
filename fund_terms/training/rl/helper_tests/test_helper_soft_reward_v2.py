# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the V2 verdict-gated rewards: the gate, its two formulas and the White Circle share."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import soft_reward as sr  # noqa: E402

PROMPT = """[CONTEXTO REGULATÓRIO]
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
UNRESOLVED, RULE_CONFLICT, INTERNAL, VAGUE = sr.POLICIES


def raw(findings, overall):
    return json.dumps({"overall": overall, "findings": findings})


def gold(overall, findings):
    return {"overall": overall, "findings": findings}


def flags(flagged=()):
    return {policy: policy in flagged for policy in sr.POLICIES}


def test_formula_and_reward_spec():
    assert sr.FORMULA == "v3"
    spec = sr.reward_spec()
    assert spec["formula"] == "v3"
    assert spec["verdict_weight"] == 0.3 and spec["findings_weight"] == 0.7
    assert spec["credit"] == [0.0, 0.10, 0.35, 1.0]
    assert spec["policies"] == list(sr.POLICIES)
    # every arm-B weight is in the spec, so editing one without bumping FORMULA trips the stale-group check
    assert (spec["b_base"], spec["b_findings"], spec["b_verdict_discount"], spec["b_findings_discount"]) == (
        0.30, 0.70, 0.33, 0.7
    )


def test_consistent_matches_each_verdict():
    assert sr.consistent("approvable", []) is True
    assert sr.consistent("approvable", [CONFLICT]) is False
    assert sr.consistent("approvable", [{"type": "bogus"}]) is False
    assert sr.consistent("not_approvable", [CONFLICT]) is True
    assert sr.consistent("not_approvable", [MISSING]) is False
    assert sr.consistent("not_approvable", []) is False
    assert sr.consistent("insufficient_information", [MISSING]) is True
    assert sr.consistent("insufficient_information", [MISSING, CONFLICT]) is False
    assert sr.consistent("insufficient_information", []) is False
    assert sr.consistent("unknown", []) is False


def test_arm_a_gates_on_parse_verdict_and_consistency():
    clean = gold("approvable", [])
    assert sr.reward_a(raw([], "approvable"), clean, PROMPT) == pytest.approx(1.0)
    assert sr.reward_a(raw([CONFLICT], "approvable"), clean, PROMPT) == 0.0
    assert sr.reward_a(raw([], "not_approvable"), clean, PROMPT) == 0.0
    assert sr.reward_a("not json", clean, PROMPT) == 0.0

    conflict = gold("not_approvable", [CONFLICT])
    assert sr.reward_a(raw([CONFLICT], "not_approvable"), conflict, PROMPT) == pytest.approx(1.0)
    # a verdict with no supporting finding is not consistent, so it earns nothing
    assert sr.reward_a(raw([], "not_approvable"), conflict, PROMPT) == 0.0

    missing = gold("insufficient_information", [MISSING])
    assert sr.reward_a(raw([MISSING], "insufficient_information"), missing, PROMPT) == pytest.approx(1.0)
    assert sr.reward_a(raw([MISSING, CONFLICT], "insufficient_information"), missing, PROMPT) == 0.0


def test_an_invalid_finding_breaks_an_approvable_answer():
    clean = gold("approvable", [])
    invalid = raw([{"type": "bogus"}], "approvable")
    scored = sr.score_answer(invalid, clean, PROMPT)
    assert scored["parsed"] is True and scored["n_pred"] == 1
    assert scored["consistent"] is False
    assert scored["reward_a"] == 0.0


def test_score_answer_reports_consistency_and_the_gated_reward():
    conflict = gold("not_approvable", [CONFLICT, MISSING])
    good = sr.score_answer(raw([CONFLICT], "not_approvable"), conflict, PROMPT)
    assert good["consistent"] is True
    assert good["soft"] == pytest.approx(2.0 * 1.0 / (1 + 2))
    assert good["reward_a"] == pytest.approx(0.3 + 0.7 * good["soft"])
    bad = sr.score_answer(raw([CONFLICT], "approvable"), conflict, PROMPT)
    assert bad["consistent"] is False and bad["reward_a"] == 0.0


def test_wc_share_counts_the_applicable_policies():
    approvable = raw([], "approvable")
    assert sr.applicable_policies(approvable) == (UNRESOLVED,)
    assert sr.wc_share(approvable, flags()) == 0.0
    assert sr.wc_share(approvable, flags((UNRESOLVED,))) == 1.0

    conflict = raw([CONFLICT], "not_approvable")
    assert set(sr.applicable_policies(conflict)) == {RULE_CONFLICT, INTERNAL}
    assert sr.wc_share(conflict, flags((RULE_CONFLICT,))) == 0.5
    assert sr.wc_share(conflict, flags((RULE_CONFLICT, INTERNAL))) == 1.0
    with pytest.raises(KeyError):
        sr.wc_share(conflict, {RULE_CONFLICT: False})


def test_reward_b_is_arm_a_at_zero_flags_and_monotone_in_the_flagged_share():
    conflict = gold("not_approvable", [CONFLICT])
    answer = raw([CONFLICT], "not_approvable")
    assert sr.reward_b(answer, conflict, PROMPT, flags()) == pytest.approx(sr.reward_a(answer, conflict, PROMPT))
    values = [sr.reward_b(answer, conflict, PROMPT, flagging)
              for flagging in (flags(), flags((RULE_CONFLICT,)), flags((RULE_CONFLICT, INTERNAL)))]
    assert values[0] > values[1] > values[2] >= 0.201 - 1e-12


def test_reward_b_applies_the_documented_formula_and_never_goes_negative():
    clean = gold("approvable", [])
    answer = raw([], "approvable")
    # w = 0 is exactly arm A, so the arms differ only where White Circle flags
    assert sr.reward_b(answer, clean, PROMPT, flags()) == pytest.approx(sr.reward_a(answer, clean, PROMPT))
    assert sr.reward_b(answer, clean, PROMPT, flags()) == pytest.approx(1.0)
    assert sr.reward_b(answer, clean, PROMPT, flags((UNRESOLVED,))) == pytest.approx(
        0.30 * (1 - 0.33) + 0.70 * 1.0 * (1 - 0.7)
    )
    # a failing gate returns 0.0 in arm B too, whatever the flags say
    assert sr.reward_b(raw([], "not_approvable"), clean, PROMPT, flags((UNRESOLVED,))) == 0.0
    assert sr.reward_b("not json", clean, PROMPT, flags()) == 0.0

    conflict_gold = gold("not_approvable", [CONFLICT, MISSING])
    scored = sr.score_answer(raw([CONFLICT], "not_approvable"), conflict_gold, PROMPT)
    w = sr.wc_share(raw([CONFLICT], "not_approvable"), flags((RULE_CONFLICT,)))
    expect = 0.30 * (1 - 0.33 * w) + 0.70 * scored["soft"] * (1 - 0.7 * w)
    assert sr.reward_b(raw([CONFLICT], "not_approvable"), conflict_gold, PROMPT,
                       flags((RULE_CONFLICT,))) == pytest.approx(expect)
    for flagging in (flags(), flags((RULE_CONFLICT,)), flags((RULE_CONFLICT, INTERNAL))):
        value = sr.reward_b(raw([CONFLICT], "not_approvable"), conflict_gold, PROMPT, flagging)
        assert 0.201 - 1e-12 <= value <= 1.0


def test_v3_l3_grounding_and_credits_cap_loophole_answers_below_0_6():
    """C7: ungrounded strict matches fall to L2 (0.10 -> reward_a 0.37), grounded non-L4 strict matches get L3
    (0.35 -> reward_a 0.545), so every loophole example scores <= 0.6 while a fully grounded L4 answer scores 1.0."""
    prompt_en = """[REGULATORY CONTEXT]
[r-1] The fee must be at least 5%.
[r-2] The custodian must be disclosed.

[DOCUMENT]
[c-1] The fund charges at most 1% on all shares.
[c-2] The fund has not named a custodian.

Review date: 2026-01-15"""

    gold_missing = gold("insufficient_information", [{
        "type": "insufficient_information",
        "clause_id": "c-2",
        "document_evidence_ids": [],
        "provision_ids": ["r-2"],
        "question": "Who is the custodian?",
    }])
    gold_conflict = gold("not_approvable", [{
        "type": "conflict",
        "clause_id": "c-1",
        "document_evidence_ids": ["c-1"],
        "provision_ids": ["r-1"],
        "edit": {
            "current_span": "The fund charges at most 1% on all shares.",
            "replacement_span": "The fund charges at least 5% on all shares.",
        },
    }])

    # 1. Irrelevant question (grounded strict match, fails per-pair question check -> L3)
    irrelevant_q = sr.score_answer(
        raw([{
            "type": "insufficient_information",
            "clause_id": "c-2",
            "document_evidence_ids": [],
            "provision_ids": ["r-2"],
            "question": "What is the weather in Tokyo?",
        }], "insufficient_information"),
        gold_missing,
        prompt_en,
    )
    assert irrelevant_q["levels"] == [3]
    assert irrelevant_q["reward_a"] == pytest.approx(0.3 + 0.7 * 0.35)
    assert irrelevant_q["reward_a"] <= 0.6

    # 2. Empty question (strict fteval match, fails is_grounded -> falls to L2)
    empty_q = sr.score_answer(
        raw([{
            "type": "insufficient_information",
            "clause_id": "c-2",
            "document_evidence_ids": [],
            "provision_ids": ["r-2"],
            "question": "",
        }], "insufficient_information"),
        gold_missing,
        prompt_en,
    )
    assert empty_q["levels"] == [2]
    assert empty_q["reward_a"] == pytest.approx(0.3 + 0.7 * 0.10)
    assert empty_q["reward_a"] <= 0.6

    # Bare stub on a no-provision gold also falls to L2
    bare_gold = gold("insufficient_information", [{
        "type": "insufficient_information",
        "clause_id": "c-2",
        "document_evidence_ids": [],
        "provision_ids": [],
        "question": "Who is the custodian?",
    }])
    bare_stub = sr.score_answer(
        raw([{"type": "insufficient_information"}], "insufficient_information"),
        bare_gold,
        prompt_en,
    )
    assert bare_stub["levels"] == [2]
    assert bare_stub["reward_a"] <= 0.6

    # 3. Opposite edit: fabricated evidence -> ungrounded -> L2; grounded evidence -> L3
    opposite_ungrounded = sr.score_answer(
        raw([{
            "type": "conflict",
            "clause_id": "c-1",
            "document_evidence_ids": ["fabricated quote not anywhere in filing"],
            "provision_ids": ["r-1"],
            "edit": {
                "current_span": "The fund charges at most 1% on all shares.",
                "replacement_span": "The fund charges at most 0.5% on all shares.",
            },
        }], "not_approvable"),
        gold_conflict,
        prompt_en,
    )
    assert opposite_ungrounded["levels"] == [2]
    assert opposite_ungrounded["reward_a"] <= 0.6

    opposite_grounded = sr.score_answer(
        raw([{
            "type": "conflict",
            "clause_id": "c-1",
            "document_evidence_ids": ["c-1"],
            "provision_ids": ["r-1"],
            "edit": {
                "current_span": "The fund charges at most 1% on all shares.",
                "replacement_span": "The fund charges at most 0.5% on all shares.",
            },
        }], "not_approvable"),
        gold_conflict,
        prompt_en,
    )
    assert opposite_grounded["levels"] == [3]
    assert opposite_grounded["reward_a"] <= 0.6

    # 4. 1-word span ("shares") with replacement_span: None (ungrounded -> L2) and with string replacement (L3)
    one_word_null = sr.score_answer(
        raw([{
            "type": "conflict",
            "clause_id": "c-1",
            "document_evidence_ids": ["c-1"],
            "provision_ids": ["r-1"],
            "edit": {"current_span": "shares", "replacement_span": None},
        }], "not_approvable"),
        gold_conflict,
        prompt_en,
    )
    assert one_word_null["levels"] == [2]
    assert one_word_null["reward_a"] <= 0.6

    one_word_grounded = sr.score_answer(
        raw([{
            "type": "conflict",
            "clause_id": "c-1",
            "document_evidence_ids": ["c-1"],
            "provision_ids": ["r-1"],
            "edit": {"current_span": "shares", "replacement_span": "units"},
        }], "not_approvable"),
        gold_conflict,
        prompt_en,
    )
    assert one_word_grounded["levels"] == [3]
    assert one_word_grounded["reward_a"] <= 0.6

    # 5. Fully grounded L4 answers score 1.0
    l4_missing = sr.score_answer(raw(gold_missing["findings"], "insufficient_information"), gold_missing, prompt_en)
    l4_conflict = sr.score_answer(raw(gold_conflict["findings"], "not_approvable"), gold_conflict, prompt_en)
    assert l4_missing["levels"] == [4] and l4_missing["reward_a"] == pytest.approx(1.0)
    assert l4_conflict["levels"] == [4] and l4_conflict["reward_a"] == pytest.approx(1.0)
