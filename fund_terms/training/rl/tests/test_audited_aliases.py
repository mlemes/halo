"""Alias-tolerant audited scoring for unmarked real filings (offline, synthetic text only)."""

import json

from audited_score import task_score

SPAN = "The redemption fee is 5% of the amount redeemed within 90 days."
LONG = "The Fund may suspend redemptions for up to 120 days without notice to quotaholders."
PROMPT = (
    "[REGULATORY CONTEXT]\n[R-fee] Redemption fees must not exceed 2% of the amount redeemed.\n"
    "[R-susp] Suspension of redemptions requires prior notice to quotaholders.\n"
    "[R-aud] The administrator must name the independent auditor in the offering terms.\n"
    "[DOCUMENT]\nThe Fund is an open-ended vehicle for professional investors. "
    + SPAN + "\nOther terms follow. " + LONG + " The Fund is administered by Alfa Services.\n"
)
MARKED = PROMPT.replace("The Fund is an open", "[c1] The Fund is an open").replace(SPAN, "[c2] " + SPAN)


def edit(span, repl="The redemption fee is 2% of the amount redeemed within 90 days."):
    return {"current_span": span, "replacement_span": repl}


def f(kind="regulatory_violation", clause="c7", ev=("e7",), prov=("R-fee",), span=SPAN, expl="Fee too high.", q=None):
    missing = kind == "insufficient_information"
    return {"type": kind, "clause_id": clause, "document_evidence_ids": list(ev), "provision_ids": list(prov),
            "explanation": expl, "edit": None if missing else edit(span), "question": q if missing else None}


def gold(*items):
    kinds = {i["type"] for i in items}
    overall = "not_approvable" if kinds - {"insufficient_information"} else ("insufficient_information" if items else "approvable")
    return {"overall": overall, "findings": list(items)}


def score(prompt, ref, *preds):
    over = "approvable"
    if preds:
        over = "not_approvable" if any(p["type"] != "insufficient_information" for p in preds) else "insufficient_information"
    return task_score(prompt, ref, json.dumps({"overall": over, "findings": list(preds)}))["reward"]

REF = gold(f())


def test_reference_self_score_is_exact():
    assert score(PROMPT, REF, f()) == 1.0
    assert score(MARKED, gold(f(clause="c2", ev=("c2",))), f(clause="c2", ev=("c2",))) == 1.0


def test_opaque_aliases_get_credit_when_reference_unmarked():
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",))) > 0


def test_meaningful_contiguous_overlap_gets_credit():
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",), span="redemption fee is 5% of the amount redeemed within 90 days")) > 0


def test_alias_never_credited_alone():
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",), span=LONG)) == 0
    assert score(PROMPT, REF, f(kind="internal_inconsistency", clause="x-1", ev=("zz",))) == 0
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",), span="redemption fee")) == 0


def test_span_must_be_verbatim_in_filing():
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",), span=SPAN.replace("5%", "7%"))) == 0


def test_forged_or_inapplicable_provision_gets_nothing():
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",), prov=("R-fake",))) == 0
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",), prov=())) <= score(PROMPT, REF, f(clause="x-1", ev=("zz",)))


def test_forged_quote_in_explanation_gets_nothing():
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",), expl='The filing says "fees are waived entirely".')) == 0


def test_marked_reference_keeps_strict_clause_ids():
    ref = gold(f(clause="c2", ev=("c2",)))
    assert score(MARKED, ref, f(clause="c1", ev=("c1",))) == 0
    assert score(MARKED, ref, f(clause="x-1", ev=("zz",))) == 0


def test_alias_does_not_match_wrong_labelled_clause():
    ref = gold(f(clause="c1", ev=("c1",), span=SPAN))
    assert score(MARKED, ref, f(clause="c2", ev=("c2",))) == 0


def test_missing_fact_needs_same_provision_and_related_question():
    ref = gold(f("insufficient_information", prov=("R-aud",), q="Who is the independent auditor named in the offering terms?"))
    good = f("insufficient_information", clause="x-1", ev=("zz",), prov=("R-aud",), q="Which independent auditor does the Fund name?")
    assert score(PROMPT, ref, good) > 0
    assert score(PROMPT, ref, dict(good, provision_ids=["R-susp"])) == 0
    assert score(PROMPT, ref, dict(good, provision_ids=[])) == 0
    assert score(PROMPT, ref, dict(good, question="What is the weather today?")) == 0


def test_prose_evidence_without_hidden_ids_needs_verbatim_filing_text():
    real = f(clause="x-1", ev=("redemption fee is 5% of the amount redeemed",))
    fake = f(clause="x-1", ev=("redemption fee is 9% of everything",))
    assert score(PROMPT, REF, real) > 0
    assert score(PROMPT, REF, fake) == 0


def test_different_action_does_not_earn_full_alias_credit():
    other = dict(f(clause="x-1", ev=("zz",)), edit=edit(SPAN, "Redemptions are free."))
    assert 0 <= score(PROMPT, REF, other) < score(PROMPT, REF, f(clause="x-1", ev=("zz",)))


def test_blank_approval_and_duplicates_preserved():
    assert score(PROMPT, gold()) == 1.0
    assert score(PROMPT, gold(), f()) == 0
    assert task_score(PROMPT, REF, "")["valid"] is False
    once = score(PROMPT, REF, f(clause="x-1", ev=("zz",)))
    assert score(PROMPT, REF, f(clause="x-1", ev=("zz",)), f(clause="x-2", ev=("yy",))) < 2 * once


def test_same_hallucinated_span_in_answer_and_reference_is_not_evidence():
    fake = f(span="There is no such fee in this filing.")
    assert score(PROMPT, gold(fake), fake) == 0


def test_alias_count_is_not_independent_evidence_of_a_second_clause():
    ref = f(kind="internal_inconsistency", ev=("alpha", "beta"), prov=())
    pred = dict(ref, clause_id="z", document_evidence_ids=["z", "p"])
    assert score(PROMPT, gold(ref), pred) <= 0.2
