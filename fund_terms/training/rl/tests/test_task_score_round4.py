# SPDX-License-Identifier: Apache-2.0
"""Review round 4 (H1-H5, M7, M8): an edit is credited only when its quantity and negation facts (comparator, signed
exact value, unit; language-specific negation) equal the gold's and a retained fact stays unchanged; evidence is a
recognized ID or an exact document passage of at least 40 characters at the gold's locus (no fuzzy branch); a question
shares at least half the gold question's content terms; a failing completion scores 0 and is counted."""
import json

import pytest

import task_score as ts

EN = (
    "[REGULATORY CONTEXT]\n[r-1] The minimum holding is fifty shares.\n\n[DOCUMENT]\n"
    "[c-1] Minimum holding: an investor must hold no more than 40 shares by 31 December 2026, and the manager may "
    "charge a fee of 2% a year.\n\n"
    "[c-2] Website: the manager publishes the annual report on its website every March, as the filing requires.\n\n"
    "Review date: 2024-05-01"
)
PT = (
    "[CONTEXTO REGULATÓRIO]\n[r-1] Vedada a aquisição de ativos de partes relacionadas.\n\n[DOCUMENTO]\n"
    "[c-1] Partes relacionadas: o Fundo pode adquirir ativos de partes relacionadas no Brasil, conforme o regulamento.\n\n"
    "Data de revisão: 2024-05-01"
)
LINE = "Minimum holding: an investor must hold no more than 40 shares by 31 December 2026, and the manager may charge a fee of 2% a year."
CUR = "no more than 40 shares by 31 December 2026"


def finding(current, replacement, evidence=(LINE,), clause="c-1", provisions=("r-1",)):
    return {"type": "conflict", "clause_id": clause, "document_evidence_ids": list(evidence), "provision_ids": list(provisions),
            "explanation": "x", "edit": {"current_span": current, "replacement_span": replacement}, "question": None}


def run(pred, gold, prompt=EN, overall="not_approvable"):
    raw = "```json\n" + json.dumps({"overall": overall, "findings": [pred]}, ensure_ascii=False) + "\n```"
    return ts.task_score(raw, {"overall": overall, "findings": [gold]}, prompt)


GOLD = finding(CUR, "at least 50 shares by 31 December 2026")


def test_the_gold_scores_one_and_equivalent_wordings_too():
    assert run(GOLD, GOLD) == 1.0
    for wording in ("not fewer than 50 shares by 31 December 2026", "50 shares or more by 31 December 2026",
                    "at least fifty shares by 31 December 2026", "no less than 50 shares by 31 December 2026"):
        assert run(finding(CUR, wording), GOLD) == 1.0, wording


@pytest.mark.parametrize(
    "replacement",
    [
        "at most 50 shares by 31 December 2026",  # H1: comparator reversed, same number
        "at most 60 shares by 31 December 2026",  # H1
        "at most 50 dollars by 31 December 2026",  # H1: unit
        "at least 50 shares by 31 December 2027",  # H1: a retained fact changed
        "at least 50 shares by 31 December 2026 and 30 shares more",  # an extra quantity
        "at least 5 shares by 31 December 2026",
    ],
)
def test_changed_comparator_unit_number_or_retained_fact_does_not_score(replacement):
    assert run(finding(CUR, replacement), GOLD) == 0.0


def test_a_retained_fact_inside_a_wider_span_must_stay():
    wide = "no more than 40 shares by 31 December 2026, and the manager may charge a fee of 2% a year"
    same = "at least 50 shares by 31 December 2026, and the manager may charge a fee of 2% a year"
    changed = "at least 50 shares by 31 December 2026, and the manager may charge a fee of 3% a year"
    assert run(finding(wide, same), GOLD) == 1.0
    assert run(finding(wide, changed), GOLD) == 0.0


def test_sign_is_kept():  # H3
    gold = finding("a fee of 2% a year", "a fee of -40% a year")
    assert run(finding("a fee of 2% a year", "a fee of -40% a year"), gold) == 1.0
    assert run(finding("a fee of 2% a year", "a fee of 40% a year"), gold) == 0.0
    assert run(finding("a fee of 2% a year", "a fee of 1-40% a year"), gold) == 0.0  # a range is not a sign


def test_compound_number_words_are_one_value():  # M7
    gold = finding(CUR, "at least ninety-nine shares by 31 December 2026")
    assert run(finding(CUR, "at least 99 shares by 31 December 2026"), gold) == 1.0
    assert run(finding(CUR, "at least ninety nine shares by 31 December 2026"), gold) == 1.0
    assert run(finding(CUR, "at least 90 shares by 31 December 2026"), gold) == 0.0
    assert run(finding(CUR, "at least 9 shares by 31 December 2026"), gold) == 0.0
    assert ts._facts(ts._numberize("noventa e nove por cento"), "pt") == ts._facts("99 por cento", "pt")
    assert ts._facts("dois mil e vinte e seis", "pt") == ts._facts("2026", "pt")


def test_huge_numeral_is_a_value_not_an_error():  # M8
    big = "9" * 309
    gold = finding(CUR, f"at least {big} shares by 31 December 2026")
    assert run(finding(CUR, f"at least {big} shares by 31 December 2026"), gold) == 1.0
    assert run(finding(CUR, f"at least {big[:-1]}8 shares by 31 December 2026"), gold) == 0.0


def test_a_scoring_exception_scores_zero_and_is_counted(monkeypatch):  # M8
    def boom(*args, **kwargs):
        raise OverflowError("int too large")

    monkeypatch.setattr(ts, "_assign", boom)
    raw = json.dumps({"overall": "not_approvable", "findings": [GOLD]})
    assert ts.task_score_safe(raw, {"overall": "not_approvable", "findings": [GOLD]}, EN) == (0.0, True)
    assert ts.task_score_safe("not json", {"overall": "approvable", "findings": []}, EN) == (0.0, False)


def test_merge_counts_scoring_errors_and_does_not_abort(monkeypatch):
    import build_groups as bg
    from conftest import good_final, make_case, make_rollout
    from test_build_groups_review import priced

    case = make_case("err-0", "conflict")
    rollout = make_rollout(case, [good_final(case)] * 4)

    def boom(*args, **kwargs):
        raise OverflowError("int too large")

    monkeypatch.setattr(bg, "score_answer", boom)  # the merge prices both arms from one soft_reward.score_answer
    arm_a, _, report = bg.merge([rollout], [case], [priced(rollout)])
    assert report["kept"] == 1 and report["scoring_errors"] == 4 and arm_a[0]["rewards"] == [0.0] * 4


# ---- negation is language-specific and bound to its phrase (H2)


PT_GOLD = finding("pode adquirir ativos de partes relacionadas no Brasil", "não pode adquirir ativos de partes relacionadas no Brasil",
                  evidence=("Partes relacionadas: o Fundo pode adquirir ativos de partes relacionadas no Brasil, conforme o regulamento.",))


def test_pt_no_is_a_contraction_not_a_negation():
    ev = PT_GOLD["document_evidence_ids"]
    assert run(PT_GOLD, PT_GOLD, PT) == 1.0
    keeps = finding("pode adquirir ativos de partes relacionadas no Brasil", "pode adquirir ativos de partes relacionadas no Brasil", evidence=ev)
    assert run(keeps, PT_GOLD, PT) == 0.0
    nem = finding("pode adquirir ativos de partes relacionadas no Brasil", "nem pode adquirir ativos de partes relacionadas no Brasil", evidence=ev)
    assert run(nem, PT_GOLD, PT) == 0.0  # another negator binds to another phrase


def test_the_reversed_pt_edit_does_not_score():
    ev = ("Partes relacionadas: o Fundo pode adquirir ativos de partes relacionadas no Brasil, conforme o regulamento.",)
    gold = finding("não pode adquirir ativos de partes relacionadas no Brasil", "pode adquirir ativos de partes relacionadas no Brasil", evidence=ev)
    prompt = PT.replace("o Fundo pode adquirir", "o Fundo não pode adquirir")
    ev2 = (ev[0].replace("o Fundo pode", "o Fundo não pode"),)
    gold = {**gold, "document_evidence_ids": list(ev2)}
    reversed_ = finding("não pode adquirir ativos de partes relacionadas no Brasil", "não pode adquirir ativos de partes relacionadas no Brasil no Brasil", evidence=ev2)
    assert run(gold, gold, prompt) == 1.0
    assert run(reversed_, gold, prompt) == 0.0


def test_english_no_is_a_determiner_negation_only_in_english():
    prompt = EN.replace("fee of 2% a year", "fee of 2% a year with no cap")
    line = LINE.replace("fee of 2% a year", "fee of 2% a year with no cap")
    gold = finding("with no cap", "with a cap", evidence=(line,))
    assert run(gold, gold, prompt) == 1.0
    assert run(finding("with no cap", "with no limit", evidence=(line,)), gold, prompt) == 0.0


# ---- evidence (H4)


def test_a_fabricated_bag_of_words_quote_does_not_score():
    fake = finding(CUR, "at least 50 shares by 31 December 2026", evidence=("shares worth than less",))
    assert run(fake, GOLD) == 0.0
    fuzzy = finding(CUR, "at least 50 shares by 31 December 2026", evidence=("Minimum holding: an investor must hold no more than 99 shares by 31 December 2026",))
    assert run(fuzzy, GOLD) == 0.0


def test_evidence_forms():
    assert run(finding(CUR, GOLD["edit"]["replacement_span"], evidence=("c-1",)), GOLD) == 1.0  # a case ID on the gold's line
    assert run(finding(CUR, GOLD["edit"]["replacement_span"], evidence=("c-2",)), GOLD) == 0.0  # a case ID of another clause
    forty = LINE[:60]
    assert len(forty) >= 40 and run(finding(CUR, GOLD["edit"]["replacement_span"], evidence=(forty,)), GOLD) == 1.0
    short = "Minimum holding: an investor must hold"  # 38 characters
    assert len(short) < 40 and run(finding(CUR, GOLD["edit"]["replacement_span"], evidence=(short,)), GOLD) == 0.0
    elsewhere = "Website: the manager publishes the annual report on its website every March"
    assert run(finding(CUR, GOLD["edit"]["replacement_span"], evidence=(elsewhere,)), GOLD) == 0.0


def test_an_unresolved_gold_locus_accepts_ids_only():
    gold = finding("text the prompt does not carry", "other text", evidence=("c-1",))
    pred = finding("text the prompt does not carry", "other text", evidence=(LINE,))
    assert ts._evidence_ok(pred, gold, ts._flat(gold["edit"]["current_span"]), ts._flat(EN), EN) is False
    same_id = finding("text the prompt does not carry", "other text", evidence=("c-1",))
    assert ts._evidence_ok(same_id, gold, ts._flat(gold["edit"]["current_span"]), ts._flat(EN), EN) is True


# ---- questions (H5)


def question(text):
    return {"type": "insufficient_information", "clause_id": "q", "document_evidence_ids": [], "provision_ids": ["r-1"],
            "explanation": "x", "edit": None, "question": text}


GOLD_Q = question("Is the contingent deferred sales charge deducted from the repurchase proceeds and paid to the recipient?")


def test_question_needs_half_of_the_gold_content_terms():
    assert run(GOLD_Q, GOLD_Q, overall="insufficient_information") == 1.0
    ok = question("Is a contingent deferred sales charge deducted from repurchase proceeds?")
    assert run(ok, GOLD_Q, overall="insufficient_information") == 1.0
    website = question("Does the fund publish the repurchase notice on its website?")  # H5
    assert run(website, GOLD_Q, overall="insufficient_information") == 0.0
    pt_gold, pt_ok, pt_bad = (question(t) for t in (
        "Qual é a taxa de saída cobrada do cotista no resgate antecipado das cotas?",
        "Que taxa de saída é cobrada do cotista no resgate das cotas?",
        "Qual é o endereço do administrador do fundo?"))
    assert run(pt_gold, pt_gold, PT, "insufficient_information") == 1.0
    assert run(pt_ok, pt_gold, PT, "insufficient_information") == 1.0
    assert run(pt_bad, pt_gold, PT, "insufficient_information") == 0.0
