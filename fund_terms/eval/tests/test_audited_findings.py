import json

from fteval.__main__ import clean_row
from fteval.metrics import calculate, majority_class_rows


def test_distinguish_both_defects_and_preserve_legacy_schema():
    findings = [
        {
            "type": t,
            "clause_id": "one",
            "edit": {"current_span": "the actual term", "replacement_span": ""},
            "document_evidence_ids": ["one"],
            "provision_ids": [],
        }
        for t in ("internal_inconsistency", "regulatory_violation")
    ]
    text = json.dumps({"overall": "not_approvable", "findings": findings})
    case = {
        "id": "id",
        "country": "BR",
        "slice": "",
        "version_label": "",
        "messages": [{"content": "the actual term"}, {"content": text}],
    }
    assert clean_row(case, {"raw": text}, "model", 1)["invalid_findings"] == 2
    row = clean_row(case, {"raw": text}, "model", 1, audited=True)
    values = calculate([row])
    assert values["finding_f1_strict"] == 1
    baseline = calculate(majority_class_rows([row]))
    assert baseline["recall_regulatory_violation_strict"] == baseline["recall_internal_inconsistency_strict"] == 0
    assert values["recall_regulatory_violation_strict"] == values["recall_internal_inconsistency_strict"] == 1


def test_malformed_verdict_is_a_parse_failure():
    row = clean_row(
        {"id": "case", "country": "US", "slice": "", "version_label": "",
         "messages": [{"content": "terms"}, {"content": '{"overall":"approvable","findings":[]}'}]},
        {"raw": '{"overall":[],"findings":[]}'}, "model", 0, audited=True,
    )
    assert not row["parsed"] and row["overall"] is None
