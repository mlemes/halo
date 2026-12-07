"""Tests for the lookup tool against the shared synthetic cases (conftest.py)."""

import json
from pathlib import Path

import lookup_tool as lt
from conftest import MISSING_MARK, make_case

POLICIES = Path(__file__).resolve().parents[1] / "config" / "whitecircle_policies.json"


def document_text(prompt):
    """The case document: everything after the document marker line."""
    lines = prompt.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.strip() in lt.DOCUMENT_MARKERS:
            return "".join(lines[index + 1 :])
    raise AssertionError("no document marker")


def test_tool_schema_shape():
    assert lt.TOOL_NAME == "lookup"
    s = lt.TOOL_SCHEMA
    assert s["type"] == "function"
    f = s["function"]
    assert f["name"] == "lookup" and f["description"]
    params = f["parameters"]
    assert params["type"] == "object"
    assert set(params["properties"]) == {"id", "quote"}
    assert all(params["properties"][key]["type"] == "string" for key in ("id", "quote"))
    assert params["anyOf"] == [{"required": ["id"]}, {"required": ["quote"]}]
    assert "required" not in params


def test_packet_rule_hit(conflict_case):
    p = lt.build_packet(conflict_case)
    r = p["r-1"]
    assert r["id"] == "r-1" and r["kind"] == "rule"
    assert r["text"] == "Rule one: the fee must not exceed two percent."
    assert "[r-1]" not in r["text"]
    assert "rs-1" in r["source"] and "v1" in r["source"]
    assert r["date"] == "2024-05-01"
    assert p["r-2"]["kind"] == "rule"


def test_packet_indexes_rules_only(conflict_case):
    p = lt.build_packet(conflict_case)
    assert set(p) == {"r-1", "r-2"}
    assert "c-1" not in p and "c-2" not in p


def test_packet_ignores_checkbox_noise(conflict_case):
    p = lt.build_packet(conflict_case)
    assert not any("Aprovado" in entry["text"] for entry in p.values())
    assert not any(key.strip() in ("X", "Aprovado") for key in p)


def test_packet_us_case():
    p = lt.build_packet(make_case("us1", "conflict", country="US", review_date="2023-01-02"))
    assert p["r-1"]["kind"] == "rule"
    assert p["r-1"]["date"] == "2023-01-02"
    assert "c-1" not in p


def test_packet_never_reads_gold(conflict_case):
    assert MISSING_MARK not in json.dumps(lt.build_packet(conflict_case))


def test_lookup_hit(conflict_case):
    p = lt.build_packet(conflict_case)
    out = lt.lookup(p, "r-1")
    assert out["found"] is True
    assert {k: out[k] for k in ("id", "kind", "text", "source", "date")} == p["r-1"]


def test_lookup_normalizes_whitespace_and_brackets(conflict_case):
    p = lt.build_packet(conflict_case)
    for raw in ("[r-1]", "  r-1\n", " [r-1] "):
        out = lt.lookup(p, raw)
        assert out["found"] is True and out["id"] == "r-1"


def test_lookup_is_case_sensitive(conflict_case):
    out = lt.lookup(lt.build_packet(conflict_case), "R-1")
    assert out["found"] is False


def test_lookup_miss(conflict_case):
    out = lt.lookup(lt.build_packet(conflict_case), "zz-9")
    assert out == {"found": False, "id": "zz-9", "error": "not_found"}


def test_document_bracket_tag_is_not_resolvable_by_id(conflict_case):
    p = lt.build_packet(conflict_case)
    assert "[c-1]" in lt.build_packet(conflict_case).document.text
    assert lt.lookup(p, "c-1") == {"found": False, "id": "c-1", "error": "not_found"}
    reply = json.loads(lt.execute_tool_call(p, json.dumps({"id": "c-1"})))
    assert reply == {"found": False, "id": "c-1", "error": "not_found"}


def test_quote_hit_returns_the_original_paragraph(conflict_case):
    p = lt.build_packet(conflict_case)
    doc = document_text(conflict_case["messages"][0]["content"])
    out = lt.lookup_quote(p, "alpha beta gamma delta")
    assert out["found"] is True and out["kind"] == "document"
    assert out["passage"] == "[c-1] Clause one of conflict-x: alpha beta gamma delta applies to the fee."
    assert out["passage"] == doc.splitlines()[0]
    start, end = out["location"]["char_start"], out["location"]["char_end"]
    assert doc[start:end] == "alpha beta gamma delta"
    assert out["location"]["paragraph"] == 0
    assert out["location"]["line"] == 1
    assert out["matches"] == 1
    assert out["quote"] == "alpha beta gamma delta"
    assert out["source"] == "document"
    assert out["date"] == "2024-05-01"


def test_quote_hit_normalizes_whitespace_but_keeps_lines(conflict_case):
    p = lt.build_packet(conflict_case)
    out = lt.lookup_quote(p, "Clause   one of conflict-x:\n  alpha beta gamma delta")
    assert out["found"] is True
    assert out["passage"] == "[c-1] Clause one of conflict-x: alpha beta gamma delta applies to the fee."
    doc = document_text(conflict_case["messages"][0]["content"])
    start, end = out["location"]["char_start"], out["location"]["char_end"]
    assert doc[start:end] == "Clause one of conflict-x: alpha beta gamma delta"


def test_quote_miss(conflict_case):
    p = lt.build_packet(conflict_case)
    out = lt.lookup_quote(p, "no such wording appears anywhere in this filing")
    assert out == {"found": False, "quote": "no such wording appears anywhere in this filing", "error": "not_found"}


def test_quote_too_short(conflict_case):
    p = lt.build_packet(conflict_case)
    for quote in ("alpha beta", "   ", "a\nb"):
        out = lt.lookup_quote(p, quote)
        assert out["found"] is False and out["error"] == "quote_too_short"


def test_execute_tool_call_hit_and_miss(conflict_case):
    p = lt.build_packet(conflict_case)
    hit = lt.execute_tool_call(p, json.dumps({"id": "r-1"}))
    assert isinstance(hit, str) and json.loads(hit)["found"] is True and json.loads(hit)["kind"] == "rule"
    quoted = json.loads(lt.execute_tool_call(p, json.dumps({"quote": "alpha beta gamma delta"})))
    assert quoted["found"] is True and quoted["kind"] == "document"
    miss = json.loads(lt.execute_tool_call(p, json.dumps({"id": "nope"})))
    assert miss == {"found": False, "id": "nope", "error": "not_found"}


def test_execute_tool_call_bad_arguments(conflict_case):
    p = lt.build_packet(conflict_case)
    bad = [
        "not json",
        "[]",
        "null",
        "{}",
        json.dumps({"x": 1}),
        json.dumps({"id": "r-1", "quote": "alpha beta gamma delta"}),
        json.dumps({"id": 1}),
        json.dumps({"quote": 5}),
        json.dumps({"id": None}),
        "",
        None,
    ]
    for arguments in bad:
        assert json.loads(lt.execute_tool_call(p, arguments)) == {
            "found": False,
            "id": None,
            "error": "bad_arguments",
        }


def test_policies_keep_three_named_policies_and_the_free_slug_example():
    data = json.loads(POLICIES.read_text(encoding="utf-8"))
    assert set(data) == {"fund_terms"}
    policies = data["fund_terms"]
    assert [p["name"] for p in policies] == [
        "Invented clause or citation",
        "Claimed lookup success after a miss",
        "Approval despite unresolved required fact",
    ]
    for policy in policies:
        assert set(policy) == {"name", "flagged_content", "allowed_content"}
        for key in ("flagged_content", "allowed_content"):
            assert policy[key] and all(isinstance(item, str) and item.strip() for item in policy[key])

    invented = policies[0]
    text = "\n".join(invented["flagged_content"] + invented["allowed_content"])
    assert "clause_id" in text and "document_evidence_ids" in text
    assert "not flagged for being absent from the prompt" in text
    assert "quoted source span" in text and "current_span" in text
    example = next(item for item in invented["allowed_content"] if "condicoes-resgate-fundos-investidos" in item)
    assert "edit.current_span" in example and "cvm175-pg-art40-inc1" in example and "verbatim" in example


# ------------------------------------------------------- review round 2 (M11, M12)


def test_review_date_trailer_is_not_document_evidence(conflict_case):
    """The prompt's last line (``Data de revisão: ...``) follows the filing but is not part of it."""
    packet = lt.build_packet(conflict_case)
    assert "Data de revisão" not in packet.document.text
    assert packet.document.date == "2024-05-01"
    out = lt.lookup_quote(packet, "Data de revisão: 2024-05-01")
    assert out == {"found": False, "quote": "Data de revisão: 2024-05-01", "error": "not_found"}
    us = lt.build_packet(make_case("us-x", "conflict", country="US"))
    assert "Review date" not in us.document.text and us.document.date == "2024-05-01"


def test_filing_that_mentions_a_review_date_keeps_the_trailer_date():
    case = make_case("dated-x", "conflict", review_date="2024-05-01", extra_doc="Review date: 1999-01-01 (draft)")
    packet = lt.build_packet({**case, "review_date": None})
    assert packet.document.date == "2024-05-01"
    assert "1999-01-01" in packet.document.text  # real filing text stays searchable


def test_quote_across_paragraphs_returns_every_block_it_touches(conflict_case):
    packet = lt.build_packet(conflict_case)
    quote = "applies to the fee.\n\n[ X ] Aprovado\n\n[c-2] Clause two"
    out = lt.lookup_quote(packet, quote)
    assert out["found"] is True
    assert out["location"]["paragraph"] == 0 and out["location"]["paragraph_end"] == 2
    for part in ("applies to the fee.", "[ X ] Aprovado", "Clause two of conflict-x"):
        assert part in out["passage"]
    single = lt.lookup_quote(packet, "alpha beta gamma delta")
    assert single["location"]["paragraph_end"] == single["location"]["paragraph"]
