# SPDX-License-Identifier: Apache-2.0
"""Astra round 6, RL scoring: a bound stated by the clause or table label (#1), the liable parties of the resulting
clause (#2), full dates and times (#3), "shares" after a fund modifier (#5), spelled "one" before a qualified day unit
(#6). The fixture examples read ``eval/fixtures/cases.jsonl`` (case 0156...-0, US); the synthetic ones carry their
own filing."""
import json
from pathlib import Path

import pytest
import task_score as ts

FIXTURES = Path(__file__).resolve().parents[3] / "eval" / "fixtures" / "cases.jsonl"


def finding(current, replacement, evidence=("c-1",), clause="c-1"):
    return {"type": "conflict", "clause_id": clause, "document_evidence_ids": list(evidence), "provision_ids": ["r-1"],
            "explanation": "x", "edit": {"current_span": current, "replacement_span": replacement}, "question": None}


def run(pred, gold, prompt, overall="not_approvable"):
    raw = "```json\n" + json.dumps({"overall": overall, "findings": [pred]}, ensure_ascii=False) + "\n```"
    return ts.task_score(raw, {"overall": overall, "findings": [gold]}, prompt)


def en(*lines):
    return "[REGULATORY CONTEXT]\n[r-1] The rule applies.\n\n[DOCUMENT]\n" + "\n\n".join(lines) + "\n\nReview date: 2024-05-01"


def pt(*lines):
    return "[CONTEXTO REGULATÓRIO]\n[r-1] A regra se aplica.\n\n[DOCUMENTO]\n" + "\n\n".join(lines) + "\n\nData de revisão: 2024-05-01"


def fixture_case(suffix_id="0156"):
    if not FIXTURES.exists():
        pytest.skip("eval fixtures are not in git (see eval/fixtures/make_fixtures.py)")
    for line in FIXTURES.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        if case["id"].startswith(suffix_id) and case["id"].endswith("-0"):
            return case
    pytest.skip("fixture case missing")


# ------------------------------------------------------------------ #1 the bound a label or clause states


MARGIN = "Margem bruta máxima, conforme disposto na Resolução: 45%"
PT_TABLE = pt(f"[c-1] Margem: <table><tr><td>{MARGIN}</td></tr></table>")
PT_ROW = pt("[c-1] Margem: <table><tr><td>Margem bruta máxima</td><td>45%</td></tr></table>")
EN_LABEL = en("[c-1] Limits: <table><tr><td>Maximum gross margin, as the Rule provides: 45%</td></tr></table>")
EN_ROW = en("[c-1] Limits: <table><tr><td>Maximum gross margin</td><td>45%</td></tr></table>")


@pytest.mark.parametrize("prompt", [PT_TABLE, PT_ROW])
def test_pt_label_maximo_is_a_bound_the_clause_keeps(prompt):
    gold = finding("45%", "40%")
    assert run(gold, gold, prompt) == 1.0
    assert run(finding("45%", "no máximo 40%"), gold, prompt) == 1.0
    assert run(finding("45%", "mais de 40%"), gold, prompt) == 0.0
    assert run(finding("45%", "pelo menos 40%"), gold, prompt) == 0.0


@pytest.mark.parametrize("prompt", [EN_LABEL, EN_ROW, EN_ROW.replace("<tr", "<TR").replace("</tr", "</TR")])
def test_en_label_maximum_is_a_bound_the_clause_keeps(prompt):
    gold = finding("45%", "40%")
    assert run(finding("45%", "at most 40%"), gold, prompt) == 1.0
    assert run(finding("45%", "more than 40%"), gold, prompt) == 0.0
    assert run(finding("45%", "at least 40%"), gold, prompt) == 0.0


def test_a_minimum_label_is_a_lower_bound():
    prompt = en("[c-1] Limits: <table><tr><td>Minimum holding, as the Rule provides: 45%</td></tr></table>")
    gold = finding("45%", "40%")
    assert run(finding("45%", "at least 40%"), gold, prompt) == 1.0
    assert run(finding("45%", "less than 40%"), gold, prompt) == 0.0


def test_a_label_bound_does_not_leak_to_a_later_unrelated_number():
    facts = ts._facts("Fees: maximum fee of 2% a year, plus an exit fee of 45%, as the filing states.", "en")
    assert ("q", "le", ts.Decimal(2), "percent") in facts
    assert ("q", "eq", ts.Decimal(45), "percent") in facts


def test_numbered_class_row_preserves_its_maximum():
    prompt = pt(
        "[c-1] Margem: <table><tr><td>Classe 1 – Margem bruta máxima</td><td>45%</td></tr></table>"
    )
    gold = finding("45%", "40%")
    assert run(finding("45%", "no máximo 40%"), gold, prompt) == 1.0
    assert run(finding("45%", "mais de 40%"), gold, prompt) == 0.0


# ------------------------------------------------------------------ #2 the liable parties of the resulting clause

COSTS = "Costs: the administrator or the manager shall bear all organizational expenses of the fund, as the filing states."
COSTS_PT = "Custos: o administrador ou o gestor arcará com as despesas organizacionais do fundo, conforme o regulamento."


def test_sole_payer_must_be_the_party_the_gold_keeps():
    prompt = en(f"[c-1] {COSTS}")
    cur = "the administrator or the manager shall bear"
    gold = finding(cur, "the administrator shall bear", evidence=(COSTS,))
    assert run(gold, gold, prompt) == 1.0
    assert run(finding(cur, "the Administrator shall bear", evidence=(COSTS,)), gold, prompt) == 1.0
    assert run(finding(cur, "the manager shall bear", evidence=(COSTS,)), gold, prompt) == 0.0
    assert run(finding(cur, "the custodian shall bear", evidence=(COSTS,)), gold, prompt) == 0.0


def test_sole_payer_portuguese():
    prompt = pt(f"[c-1] {COSTS_PT}")
    cur = "o administrador ou o gestor arcará"
    gold = finding(cur, "o administrador arcará", evidence=(COSTS_PT,))
    assert run(finding(cur, "o administrador arcará", evidence=(COSTS_PT,)), gold, prompt) == 1.0
    assert run(finding(cur, "o gestor arcará", evidence=(COSTS_PT,)), gold, prompt) == 0.0
    assert run(finding(cur, "o custodiante arcará", evidence=(COSTS_PT,)), gold, prompt) == 0.0


def test_other_mentions_of_each_party_do_not_hide_a_payer_change():
    cur = "the administrator or the manager shall bear"
    prompt = en(f"Costs: {cur} expenses for the manager and the administrator.")
    gold = finding(cur, "the administrator shall bear")
    assert run(gold, gold, prompt) == 1.0
    assert run(finding("or the manager", ""), gold, prompt) == 1.0
    assert run(finding(cur, "the manager shall bear"), gold, prompt) == 0.0


@pytest.mark.parametrize(
    ("document", "current", "required", "wrong", "beneficiaries"),
    [
        (en, "the administrator or the manager shall bear", "the administrator shall bear",
         "the manager shall bear", " expenses for the administrator and the manager."),
        (pt, "o administrador ou o gestor arcará", "o administrador arcará",
         "o gestor arcará", " com as despesas para o administrador e o gestor."),
    ],
)
def test_payment_roles_are_preserved_when_prediction_quotes_the_whole_clause(
    document, current, required, wrong, beneficiaries,
):
    whole_clause = current + beneficiaries
    prompt = document(f"[c-1] Expenses: {whole_clause}")
    gold = finding(current, required)
    assert run(finding(whole_clause, required + beneficiaries), gold, prompt) == 1.0
    assert run(finding(whole_clause, wrong + beneficiaries), gold, prompt) == 0.0


def test_a_named_payer_does_not_resolve_an_unrecognized_co_payer():
    current = "the administrator or the manager shall bear"
    beneficiaries = " expenses for the claims processor, the administrator, and the manager."
    whole_clause = current + beneficiaries
    prompt = en(f"[c-1] Expenses: {whole_clause}")
    gold = finding(current, "the administrator shall bear")
    predicted = "the claims processor and the administrator shall bear" + beneficiaries
    assert run(finding(whole_clause, predicted), gold, prompt) == 0.0


def test_party_lexicon_covers_the_listed_roles():
    for text, party in [("the administrator", "administrator"), ("a gestora", "manager"), ("the Investment Adviser", "adviser"),
                        ("o distribuidor", "distributor"), ("the custodian", "custodian"), ("the trustees", "trustee"),
                        ("the Board", "board"), ("os cotistas", "shareholder"), ("the shareholders", "shareholder"),
                        ("the advisor", "adviser"), ("o custodiante", "custodian")]:
        assert ("p", party) in ts._facts(text, "en"), (text, party)


# ------------------------------------------------------------------ #3 full dates and times

DEADLINE = "Deadline: requests may be withdrawn at any time prior to 4:00 p.m., Eastern Time, on January 5, 2026, as the filing states."
TAIL = " Submit a withdrawal by fax or mail."
CUR = "prior to 4:00 p.m., Eastern Time, on January 5, 2026"


def _deadline(replacement_prefix):
    prompt = en(f"[c-1] {DEADLINE}")
    gold = finding(CUR, CUR + TAIL, evidence=(DEADLINE,))
    return prompt, gold, finding(CUR, replacement_prefix + TAIL, evidence=(DEADLINE,))


@pytest.mark.parametrize(
    "replacement",
    [
        "prior to 4:00 p.m., Eastern Time, on February 5, 2026",  # month
        "prior to 4:00 a.m., Eastern Time, on January 5, 2026",  # meridiem
        "prior to 4:00 p.m., Eastern Time, on January 6, 2026",  # day
        "prior to 5:00 p.m., Eastern Time, on January 5, 2026",  # hour
        "prior to 4:30 p.m., Eastern Time, on January 5, 2026",  # minutes
        "prior to 4:00 p.m., Eastern Time, on January 5, 2027",  # year
    ],
)
def test_a_changed_retained_date_or_time_does_not_score(replacement):
    prompt, gold, pred = _deadline(replacement)
    assert run(gold, gold, prompt) == 1.0
    assert run(finding(CUR, replacement + TAIL, evidence=(DEADLINE,)), gold, prompt) == 0.0


@pytest.mark.parametrize(
    "replacement",
    [
        "prior to 4:00 p.m., Eastern Time, on 5 January 2026",
        "prior to 4 PM, Eastern Time, on Jan. 5, 2026",
        "prior to 16:00, Eastern Time, on 2026-01-05",
        "prior to 4:00 pm, Eastern Time, on 01/05/2026",
    ],
)
def test_the_same_date_and_time_in_another_format_scores(replacement):
    prompt, gold, _ = _deadline(replacement)
    assert run(finding(CUR, replacement + TAIL, evidence=(DEADLINE,)), gold, prompt) == 1.0


def test_portuguese_dates_and_times():
    line = "Prazo: os pedidos podem ser retirados até as 16h do dia 5 de janeiro de 2026, conforme o regulamento."
    cur = "até as 16h do dia 5 de janeiro de 2026"
    prompt = pt(f"[c-1] {line}")
    gold = finding(cur, cur + ", por correio", evidence=(line,))
    for ok in ("até as 16:00 do dia 05/01/2026", "até as 16h00 do dia 5 de janeiro de 2026"):
        assert run(finding(cur, ok + ", por correio", evidence=(line,)), gold, prompt) == 1.0, ok
    for bad in ("até as 16h do dia 5 de fevereiro de 2026", "até as 4h do dia 5 de janeiro de 2026"):
        assert run(finding(cur, bad + ", por correio", evidence=(line,)), gold, prompt) == 0.0, bad


def test_portuguese_ordinal_deadline_keeps_the_month():
    current = "até 1º de janeiro"
    prompt = pt(f"[c-1] Os pedidos devem ser enviados {current}, conforme o regulamento.")
    gold = finding(current, current + ", por correio")
    assert run(finding(current, "até 1º de fevereiro, por correio"), gold, prompt) == 0.0
    assert run(finding(current, "até 1° de janeiro, por correio"), gold, prompt) == 1.0


def test_abbreviated_portuguese_month_keeps_the_full_date():
    current = "até 5 de fevereiro de 2026"
    prompt = pt(f"[c-1] Os pedidos devem ser enviados {current}, conforme o regulamento.")
    gold = finding(current, current + ", por correio")
    assert run(finding(current, "até 5 de fev. de 2026, por correio"), gold, prompt) == 1.0
    assert run(finding(current, "até 5 de jan. de 2026, por correio"), gold, prompt) == 0.0


def test_english_out_of_a_total_does_not_name_a_month():
    assert ts._date_time_spans("10 out of 15", "en") == []


def test_retained_time_keeps_seconds_and_meridiem():
    cur = "before 4:00:30 p.m."
    prompt = en(f"The cutoff is {cur}, as specified in the filing.")
    gold = finding(cur, cur + TAIL)
    assert run(finding(cur, "before 16:00:30" + TAIL), gold, prompt) == 1.0
    assert run(finding(cur, "before 4:00:45 p.m." + TAIL), gold, prompt) == 0.0
    assert run(finding(cur, "before 4:00:30 a.m." + TAIL), gold, prompt) == 0.0


def test_fixture_withdrawal_deadline_month_and_meridiem():
    case = fixture_case()
    gold_all = json.loads(case["messages"][1]["content"])
    gold = next(f for f in gold_all["findings"] if f["clause_id"] == "offer.7.withdrawal_procedures")
    prompt = ts.case_prompt(case)
    assert run(gold, gold, prompt) == 1.0
    for old, new in (("January 5", "February 5"), ("January 5", "February 5"), ("4:00</u> p.m.", "4:00</u> a.m.")):
        pred = json.loads(json.dumps(gold))
        pred["edit"]["replacement_span"] = pred["edit"]["replacement_span"].replace(old, new)
        if pred["edit"]["replacement_span"] != gold["edit"]["replacement_span"]:
            assert run(pred, gold, prompt) == 0.0, new


# ------------------------------------------------------------------ #5 "shares" after a fund modifier


def test_fund_shares_are_shares():
    prompt = en("[c-1] Tender: investors holding less than $25,000 worth of Shares have priority, as the filing states.")
    cur = "less than $25,000 worth of Shares"
    gold = finding(cur, "fewer than 99 shares", evidence=("c-1",))
    for ok in ("fewer than 99 Fund shares", "fewer than 99 fund shares", "less than 99 Shares"):
        assert run(finding(cur, ok), gold, prompt) == 1.0, ok
    assert run(finding(cur, "fewer than 99 funds"), gold, prompt) == 0.0


def test_fund_shares_on_the_fixture():
    case = fixture_case()
    gold_all = json.loads(case["messages"][1]["content"])
    gold = next(f for f in gold_all["findings"] if f["clause_id"] == "offer.6.odd_lot")
    prompt = ts.case_prompt(case)
    assert run(gold, gold, prompt) == 1.0
    pred = json.loads(json.dumps(gold))
    pred["edit"]["replacement_span"] = "fewer than 99 Fund shares"
    assert run(pred, gold, prompt) == 1.0


def test_portuguese_fund_quotas():
    assert ts._unit_of("99 cotas do fundo", 2) == "share"
    assert ts._unit_of("99 fundo cotas", 2) == "share"


# ------------------------------------------------------------------ #6 spelled "one" before a qualified day unit


@pytest.mark.parametrize("spelled", ["one business day", "one working day", "one calendar day", "one (1) business day"])
def test_one_before_a_qualified_day_unit_is_a_number(spelled):
    line = "Redemption: the manager pays proceeds within 10 days of the request, as the filing states."
    prompt = en(f"[c-1] {line}")
    digit = "1 business day" if "calendar" not in spelled else "1 day"
    kind = "business day" if "calendar" not in spelled else "day"
    gold = finding("within 10 days", f"within {digit}", evidence=(line,))
    assert run(finding("within 10 days", f"within {spelled}", evidence=(line,)), gold, prompt) == 1.0
    assert ("q", "eq", ts.Decimal(1), kind) in ts._facts(f"within {spelled}", "en")


def test_one_business_day_is_not_one_calendar_day():
    line = "Redemption: the manager pays proceeds within 10 days of the request, as the filing states."
    prompt = en(f"[c-1] {line}")
    gold = finding("within 10 days", "within one business day", evidence=(line,))
    assert run(finding("within 10 days", "within one calendar day", evidence=(line,)), gold, prompt) == 0.0


def test_one_as_a_pronoun_is_still_not_a_number():
    assert not [f for f in ts._facts("no one may redeem", "en") if f[0] == "q"]
