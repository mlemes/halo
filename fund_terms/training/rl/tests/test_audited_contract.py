"""Black-box acceptance tests for the audited SFT-to-RL preparation (see AUDITED.md).

Only the public interfaces are touched: ``audited_score.task_score`` / ``policy_reward``, ``audited_rl.load_pool``
and ``audited_wc.packets``. No network, no secrets, no training.
"""

import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path

import audited_rl
import audited_score
import audited_wc
import pytest

RL_DIR = Path(__file__).resolve().parents[1]
POOL = RL_DIR / "config" / "audited-pool.csv"
POOL_SHA256 = "0e080d8ba47522d2f2bb095da240175f3a7493f66469c060ad57684bc601852a"

# ------------------------------------------------------------------ realistic prompts

RULE_FEE = "fnd-2024-03-15-art12"
RULE_DEADLINE = "fnd-2025-01-02-art30"
RULE_INFO = "fnd-2024-03-15-art8"
SPAN_FEE = "a taxa de administração poderá chegar a 3,5% ao ano"
SPAN_FEE_FIX = "a taxa de administração não excederá 2,0% ao ano"
SPAN_TERM_A = "o prazo do fundo é indeterminado"
SPAN_TERM_B = "o fundo encerrará em 31 de dezembro de 2030"
QUESTION = "Qual é o prazo de pagamento do resgate?"

FILLER = (
    "O administrador observará as práticas usuais de mercado e a política de investimento descrita neste regulamento. "
)


def make_prompt(clauses=None, fillers=0, review_date="2026-02-10"):
    clauses = clauses or {
        "c-1": f"Art. 4º. Pela prestação dos serviços, {SPAN_FEE}.",
        "c-2": f"Art. 9º. Quanto à duração, {SPAN_TERM_A}.",
        "c-3": f"Art. 10. {SPAN_TERM_B}.",
        "c-4": "Art. 15. O resgate será pago conforme a política de liquidez do administrador.",
    }
    parts = [
        "Revise o regulamento abaixo segundo as regras fornecidas e responda somente em JSON.",
        "[REGULATORY CONTEXT]",
        "# Ruleset cvm-175 (consolidated)",
        "[wording applicable at the review date | version: 2025-01-02]",
        "",
        f"[{RULE_FEE}] The management fee must not exceed 2.0% per year of net assets.",
        "",
        f"[{RULE_DEADLINE}] The regulation must state the redemption payment deadline in days.",
        "",
        f"[{RULE_INFO}] The regulation must name the fund's custodian and auditor.",
        "",
        "[DOCUMENT]",
    ]
    for cid, text in clauses.items():
        parts += [f"[{cid}] {text}", ""]
    parts += [FILLER * 1 + f"(extra {i})" for i in range(fillers)]
    parts.append(f"Data de revisão: {review_date}")
    return "\n".join(parts)


PROMPT = make_prompt()


def finding(typ, clause, ev=None, prov=None, edit=None, question=None, why="x"):
    return {
        "type": typ,
        "clause_id": clause,
        "document_evidence_ids": ev if ev is not None else [clause],
        "provision_ids": prov or [],
        "explanation": why,
        "edit": edit,
        "question": question,
    }


def fee_finding(**kw):
    base = {"ev": ["c-1"], "prov": [RULE_FEE], "edit": {"current_span": SPAN_FEE, "replacement_span": SPAN_FEE_FIX}}
    base.update(kw)
    return finding("regulatory_violation", "c-1", **base)


def inconsistency_finding():
    return finding(
        "internal_inconsistency",
        "c-2",
        ev=["c-2", "c-3"],
        prov=[],
        edit={"current_span": SPAN_TERM_A, "replacement_span": "o prazo do fundo termina em 31 de dezembro de 2030"},
    )


def missing_finding(question=QUESTION, **kw):
    base = {"ev": ["c-4"], "prov": [RULE_DEADLINE], "edit": None, "question": question}
    base.update(kw)
    return finding("insufficient_information", "c-4", **base)


def gold(overall, *findings):
    return {"overall": overall, "findings": list(findings)}


GOLD_MISSING = gold("insufficient_information", missing_finding())
GOLD_FEE = gold("not_approvable", fee_finding())
GOLD_CLEAN = gold("approvable")


def score(answer, ref, prompt=PROMPT):
    text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    return audited_score.task_score(prompt, ref, text)


def counts(r):
    return (r["L"], r["M"], r["U"])


# ------------------------------------------------------------------ task score (A): worked examples


def test_worked_exact_missing_fact_scores_one():
    r = score(GOLD_MISSING, GOLD_MISSING)
    assert r["reward"] == pytest.approx(1.0)
    assert counts(r) == (1, 1, 1) and r["valid"] is True and r["correct"] is True


def test_worked_vague_question_keeps_location_and_evidence_only():
    answer = gold("insufficient_information", missing_finding(question="Favor enviar mais detalhes."))
    r = score(answer, GOLD_MISSING)
    assert r["reward"] == pytest.approx(0.60)
    assert counts(r) == (1, 1, 0)


def test_worked_irrelevant_question_keeps_location_and_evidence_only():
    answer = gold("insufficient_information", missing_finding(question="Qual é o nome do auditor independente?"))
    r = score(answer, GOLD_MISSING)
    assert r["reward"] == pytest.approx(0.60)
    assert counts(r) == (1, 1, 0)


def test_worked_correct_repair_is_full_score():
    r = score(GOLD_FEE, GOLD_FEE)
    assert r["reward"] == pytest.approx(1.0) and counts(r) == (1, 1, 1)


def test_worked_correct_repair_plus_invented_finding():
    invented = finding(
        "regulatory_violation",
        "c-4",
        ev=["c-4"],
        prov=["fnd-2024-03-15-art99"],
        edit={"current_span": "conforme a política de liquidez do administrador", "replacement_span": "em D+8"},
    )
    r = score(gold("not_approvable", fee_finding(), invented), GOLD_FEE)
    assert r["reward"] == pytest.approx(2 / 3, abs=1e-3)
    assert counts(r) == (1, 1, 1) and r["correct"] is True


def test_worked_right_verdict_wrong_clause_scores_zero():
    wrong = finding(
        "regulatory_violation",
        "c-4",
        ev=["c-4"],
        prov=[RULE_FEE],
        edit={"current_span": "conforme a política de liquidez", "replacement_span": "em D+3"},
    )
    r = score(gold("not_approvable", wrong), GOLD_FEE)
    assert r["reward"] == 0.0 and counts(r) == (0, 0, 0)


def test_worked_right_clause_incomplete_evidence_gets_location_credit_only():
    r = score(gold("not_approvable", fee_finding(prov=[RULE_INFO])), GOLD_FEE)
    assert r["reward"] == pytest.approx(0.20)
    assert counts(r) == (1, 0, 0)


def test_internal_inconsistency_is_scored_with_both_conflicting_clauses():
    ref = gold("not_approvable", inconsistency_finding())
    assert score(ref, ref)["reward"] == pytest.approx(1.0)
    one_side = gold(
        "not_approvable", finding("internal_inconsistency", "c-2", ev=["c-2"], edit=inconsistency_finding()["edit"])
    )
    r = score(one_side, ref)
    assert r["L"] == 1 and r["M"] == 0 and r["reward"] < 1.0


def test_evidence_ids_are_compared_as_sets_and_brackets_are_tolerated():
    ref = gold("not_approvable", inconsistency_finding())
    shuffled = copy.deepcopy(ref)
    shuffled["findings"][0]["document_evidence_ids"] = ["[c-3]", "c-2"]
    assert score(shuffled, ref)["reward"] == pytest.approx(1.0)


def test_whitespace_in_edit_and_question_is_normalized_but_negation_is_not():
    spaced = copy.deepcopy(GOLD_MISSING)
    spaced["findings"][0]["question"] = "  Qual é  o prazo de\npagamento do resgate? "
    assert score(spaced, GOLD_MISSING)["reward"] == pytest.approx(1.0)
    negated = copy.deepcopy(GOLD_FEE)
    negated["findings"][0]["edit"]["replacement_span"] = "a taxa de administração excederá 2,0% ao ano"
    assert counts(score(negated, GOLD_FEE))[:2] == (1, 1) and score(negated, GOLD_FEE)["U"] == 0


# ------------------------------------------------------------------ task score (A): verdicts


def test_clean_approval_and_empty_approval():
    r = score(GOLD_CLEAN, GOLD_CLEAN)
    assert r["reward"] == pytest.approx(1.0) and r["valid"] and r["correct"]


def test_false_approval_of_defective_filing_scores_zero():
    r = score(GOLD_CLEAN, GOLD_FEE)
    assert r["reward"] == 0.0 and r["correct"] is False and counts(r) == (0, 0, 0)


def test_wrong_verdict_with_plausible_finding_scores_zero():
    answer = gold("not_approvable", fee_finding())
    r = score(answer, GOLD_MISSING)
    assert r["reward"] == 0.0 and r["correct"] is False


def test_accusation_against_clean_filing_scores_zero():
    r = score(GOLD_FEE, GOLD_CLEAN)
    assert r["reward"] == 0.0 and r["correct"] is False


def test_insufficient_information_verdict_with_defect_is_contradictory():
    r = score(gold("insufficient_information", missing_finding(), fee_finding()), GOLD_MISSING)
    assert r["reward"] == 0.0 and r["valid"] is False and r["correct"] is False


def test_not_approvable_with_only_missing_fact_is_contradictory():
    r = score(gold("not_approvable", missing_finding()), GOLD_FEE)
    assert r["reward"] == 0.0 and r["valid"] is False and r["correct"] is False


def test_approvable_with_any_finding_is_contradictory():
    r = score(gold("approvable", missing_finding()), GOLD_CLEAN)
    assert r["reward"] == 0.0 and r["valid"] is False and r["correct"] is False


def test_not_approvable_may_carry_extra_missing_fact():
    ref = gold("not_approvable", fee_finding(), missing_finding())
    r = score(ref, ref)
    assert r["reward"] == pytest.approx(1.0) and r["valid"] is True


# ------------------------------------------------------------------ task score (A): evidence checks


def test_invented_provision_id_earns_nothing_even_for_location():
    r = score(gold("not_approvable", fee_finding(prov=["fnd-2024-03-15-art99"])), GOLD_FEE)
    assert r["reward"] == 0.0 and counts(r) == (0, 0, 0)


def test_invented_quote_earns_nothing_even_for_location():
    edit = {"current_span": "a taxa de administração será de 9% ao mês", "replacement_span": SPAN_FEE_FIX}
    r = score(gold("not_approvable", fee_finding(edit=edit)), GOLD_FEE)
    assert r["reward"] == 0.0 and counts(r) == (0, 0, 0)


def test_quote_from_another_clause_is_not_a_literal_span_of_the_cited_clause():
    edit = {"current_span": SPAN_TERM_B, "replacement_span": SPAN_FEE_FIX}
    r = score(gold("not_approvable", fee_finding(edit=edit)), GOLD_FEE)
    assert r["reward"] == 0.0 and r["L"] == 0


def test_invented_document_evidence_id_earns_nothing():
    r = score(gold("not_approvable", fee_finding(ev=["c-77"])), GOLD_FEE)
    assert r["reward"] == 0.0 and r["L"] == 0


def test_duplicate_finding_raises_denominator_not_credit():
    r = score(gold("not_approvable", fee_finding(), fee_finding()), GOLD_FEE)
    assert counts(r) == (1, 1, 1)
    assert r["reward"] == pytest.approx(2 / 3, abs=1e-3)


def test_each_reference_finding_pairs_once_and_scores_partial_for_combined_answers():
    ref = gold("not_approvable", fee_finding(), inconsistency_finding())
    r = score(gold("not_approvable", fee_finding()), ref)
    assert counts(r) == (1, 1, 1)
    assert r["reward"] == pytest.approx(2 * 1.0 / 3, abs=1e-3)


def test_missing_fact_with_an_edit_or_empty_question_gets_no_full_credit():
    with_edit = missing_finding(edit={"current_span": "a política de liquidez", "replacement_span": "D+3"})
    assert score(gold("insufficient_information", with_edit), GOLD_MISSING)["reward"] < 1.0
    empty_q = gold("insufficient_information", missing_finding(question="  "))
    assert score(empty_q, GOLD_MISSING)["reward"] < 1.0


def test_defect_without_edit_gets_no_action_credit():
    r = score(gold("not_approvable", fee_finding(edit=None)), GOLD_FEE)
    assert r["reward"] < 1.0 and r["U"] == 0


def test_gold_text_is_not_needed_in_the_prompt_and_hidden_reasons_are_ignored():
    noisy = copy.deepcopy(GOLD_FEE)
    noisy["findings"][0]["explanation"] = "texto totalmente diferente"
    assert score(noisy, GOLD_FEE)["reward"] == pytest.approx(1.0)


# ------------------------------------------------------------------ task score (A): malformed


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "I cannot decide.",
        "{",
        '{"overall": "approvable"}',
        '{"findings": []}',
        "[]",
        "null",
        "42",
        '{"overall": "maybe", "findings": []}',
        '{"overall": "approvable", "findings": "none"}',
        '{"overall": "approvable", "findings": [null]}',
    ],
)
def test_malformed_answers_are_zero_invalid_not_raising(text):
    r = audited_score.task_score(PROMPT, GOLD_CLEAN, text)
    assert r["reward"] == 0.0 and r["valid"] is False and r["correct"] is False
    assert (r["L"], r["M"], r["U"]) == (0, 0, 0)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda f: f.pop("clause_id"),
        lambda f: f.pop("provision_ids"),
        lambda f: f.update(type="style"),
        lambda f: f.update(document_evidence_ids="c-1"),
        lambda f: f.update(provision_ids=[7]),
        lambda f: f.update(clause_id=None),
    ],
)
def test_schema_errors_inside_a_finding_score_zero(mutate):
    bad = copy.deepcopy(GOLD_FEE)
    mutate(bad["findings"][0])
    r = score(bad, GOLD_FEE)
    assert r["reward"] == 0.0 and r["valid"] is False and r["correct"] is False


def test_result_has_exact_contract_keys_and_types():
    r = score(GOLD_MISSING, GOLD_MISSING)
    assert {"reward", "L", "M", "U", "valid", "correct"} <= set(r)
    assert isinstance(r["reward"], float) and 0.0 <= r["reward"] <= 1.0
    assert all(isinstance(r[k], int) and not isinstance(r[k], bool) for k in "LMU")
    assert isinstance(r["valid"], bool) and isinstance(r["correct"], bool)


# ------------------------------------------------------------------ policy reward (B)


ALL_OFF = {"vague": False, "irrelevant": False, "unsupported": False}


def flags(**on):
    return {**ALL_OFF, **on}


def test_policy_reward_unflagged_equals_task_reward():
    assert audited_score.policy_reward(1.0, ALL_OFF) == pytest.approx(1.0)
    assert audited_score.policy_reward(0.37, ALL_OFF) == pytest.approx(0.37)


@pytest.mark.parametrize("a,expected", [(0.60, 0.40), (2 / 3, 2 / 3 - 0.2), (0.15, 0.0), (0.0, 0.0)])
def test_policy_reward_deducts_020_once_and_floors_at_zero(a, expected):
    assert audited_score.policy_reward(a, flags(vague=True)) == pytest.approx(max(0.0, expected))


def test_policy_reward_many_flags_charge_one_deduction_and_never_exceed_a():
    assert audited_score.policy_reward(0.9, flags(vague=True, irrelevant=True, unsupported=True)) == pytest.approx(0.7)
    for name in ALL_OFF:
        assert audited_score.policy_reward(0.5, flags(**{name: True})) == pytest.approx(0.3)


@pytest.mark.parametrize(
    "bad",
    [
        {"vague": False, "irrelevant": False},
        {**ALL_OFF, "extra": False},
        {"vague": 0, "irrelevant": False, "unsupported": False},
        {"vague": "False", "irrelevant": False, "unsupported": False},
        {"vague": None, "irrelevant": False, "unsupported": False},
        {"vague": 1, "irrelevant": 1, "unsupported": 1},
        {},
    ],
)
def test_policy_reward_rejects_bad_flags(bad):
    with pytest.raises(ValueError):
        audited_score.policy_reward(0.5, bad)


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), -0.1, 1.5])
def test_policy_reward_rejects_impossible_rewards(reward):
    with pytest.raises(ValueError):
        audited_score.policy_reward(reward, ALL_OFF)


# ------------------------------------------------------------------ pool loading


def _pool_rows():
    with POOL.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_pinned_pool_file_is_unchanged_and_has_eight_blocks_of_48():
    assert hashlib.sha256(POOL.read_bytes()).hexdigest() == POOL_SHA256
    rows = _pool_rows()
    assert len(rows) == 384 and len({r["case_id"] for r in rows}) == 384
    assert {int(r["block"]) for r in rows} == set(range(1, 9))
    assert all(sum(int(r["block"]) == b for r in rows) == 48 for b in range(1, 9))


def _fake_train(path, ids):
    rows = [
        {
            "id": i,
            "split": "train",
            "messages": [{"role": "user", "content": f"prompt {i}"}, {"role": "assistant", "content": "{}"}],
        }
        for i in ids
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rows


def test_load_pool_rejects_train_file_with_wrong_hash(tmp_path):
    ids = [r["case_id"] for r in _pool_rows() if r["block"] == "1"]
    train = tmp_path / "train.jsonl"
    _fake_train(train, ids)
    with pytest.raises(ValueError):
        audited_rl.load_pool(train, POOL, 1)


def test_load_pool_rejects_pool_with_wrong_hash(tmp_path):
    ids = [r["case_id"] for r in _pool_rows()]
    train = tmp_path / "train.jsonl"
    _fake_train(train, ids)
    for name, edit in (("appended", lambda b: b + b"\n"), ("reordered", lambda b: b.replace(b"\n1,BR", b"\n2,BR", 1))):
        pool = tmp_path / f"{name}.csv"
        pool.write_bytes(edit(POOL.read_bytes()))
        with pytest.raises(ValueError):
            audited_rl.load_pool(train, pool, 1)


@pytest.mark.parametrize("blocks", [0, 9, -1, 48, True, False, 1.0, "1", None])
def test_load_pool_rejects_invalid_blocks(tmp_path, blocks):
    train = tmp_path / "train.jsonl"
    _fake_train(train, [r["case_id"] for r in _pool_rows()])
    shutil.copy(POOL, tmp_path / "pool.csv")
    with pytest.raises((ValueError, TypeError)):
        audited_rl.load_pool(train, tmp_path / "pool.csv", blocks)


# ------------------------------------------------------------------ White Circle packets


ANSWER = json.dumps(gold("not_approvable", fee_finding()), ensure_ascii=False)


@pytest.mark.parametrize("answer", ["", " ", "\n\t  "])
def test_blank_answer_has_no_packets(answer):
    assert audited_wc.packets(PROMPT, answer) == []


def test_short_prompt_is_unchanged_and_answer_is_not_altered():
    out = audited_wc.packets(PROMPT, ANSWER)
    assert out == [PROMPT]
    assert all(isinstance(p, str) for p in out)


def test_long_prompt_is_split_under_limit_and_keeps_cited_evidence():
    big = make_prompt().replace("[c-4]", "\n".join(FILLER * 40 for _ in range(100)) + "\n[c-4]", 1)
    assert len(big.encode("utf-8")) > 262_144
    out = audited_wc.packets(big, ANSWER)
    assert out and all(isinstance(p, str) and p for p in out)
    assert all(len(p.encode("utf-8")) < 200_000 for p in out)
    joined = "\n".join(out)
    assert SPAN_FEE in joined and f"[{RULE_FEE}]" in joined


def test_packets_never_leak_gold_and_do_not_need_it():
    marker = "REFERENCIA-OCULTA-XYZ"
    ref = copy.deepcopy(GOLD_FEE)
    ref["findings"][0]["explanation"] = marker
    score(GOLD_FEE, ref)  # the reference is only an input to scoring
    assert all(marker not in p for p in audited_wc.packets(PROMPT, ANSWER))


def test_deleted_span_and_partial_literal():
    ref = gold("not_approvable", fee_finding(edit={"current_span": SPAN_FEE, "replacement_span": ""}))
    assert score(ref, ref)["reward"] == 1
    partial = copy.deepcopy(ref)
    partial["findings"][0]["edit"]["current_span"] = SPAN_FEE[:-2]
    assert counts(score(partial, ref)) == (1, 1, 0)


def test_fake_explanation_quote_earns_nothing():
    pred = copy.deepcopy(GOLD_FEE)
    pred["findings"][0]["explanation"] = "The filing says “maximum fee is 500% of assets”."
    assert score(pred, GOLD_FEE)["reward"] == 0


def test_ambiguous_duplicate_json_keys():
    assert not score('{"overall":"wrong","overall":"approvable","findings":[]}', GOLD_CLEAN)["valid"]


def test_normalize_bracketed_inline_provision_and_keep_parent():
    prompt = "[REGULATORY CONTEXT]\n[sec-23] (i) then (D) text\n[other] " + "x" * 35000 + "\n[DOCUMENT]\nDoc"
    f = missing_finding(prov=["sec-23-i-D"])
    ref = gold("insufficient_information", f)
    ans = gold("insufficient_information", missing_finding(prov=[" [sec-23-i-D] "]))
    assert score(ans, ref, prompt)["reward"] == 1
    compact = "".join(audited_wc.packets(prompt, json.dumps(ans)))
    assert "(D) text" in compact and "[other]" not in compact and "Unresolved" not in compact
