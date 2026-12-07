# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the lookup packet: prompt parsing, provision IDs, quote search, tool calls."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookup_tool import (  # noqa: E402
    TOOL_NAME,
    TOOL_SCHEMA,
    build_packet,
    execute_tool_call,
    lookup,
    lookup_quote,
)

BR_PROMPT = """Você é um revisor de documentos de fundos de investimento. Leia o documento abaixo.

[CONTEXTO REGULATÓRIO]
# Ruleset br-test@2026-03-04

[redação aplicável à data de revisão | versão: Resolução CVM 175, Anexo I]

## CAPÍTULO I

### Seção I

[cvm175-art1] Os fundos devem cumprir
o disposto nesta Resolução.
[cvm175-art2] É vedado [  ] o resgate antecipado.

## CAPÍTULO II

[cvm175-art10] Texto longo. {long}

[DOCUMENTO]
<!-- BR | https://example.test/doc.docx | abc -->

# Regulamento do fundo

## Cláusula 1

O fundo paga o resgate
em D+0, sem carência.

[ X ] Aprovado

[c-1] O fundo paga o resgate em D+0.
[c-2] A taxa de administração é de 2% ao ano.

Data de revisão: 2026-01-15"""

US_PROMPT = """You are a reviewer of investment fund documents.

[REGULATORY CONTEXT]
# Ruleset sec-23c-3@2021-08-01

[redação aplicável à data de revisão | versão: 17 CFR 230.483]

## General

[sec-23c-3-b-5] A fund may pay a fee.

[DOCUMENT]
PROSPECTUS

We charge a management fee
of two percent a year.

Review date: 2025-06-30"""

GOLD = {"overall": "not_approvable", "findings": []}

BR_DOCUMENT = """<!-- BR | https://example.test/doc.docx | abc -->

# Regulamento do fundo

## Cláusula 1

O fundo paga o resgate
em D+0, sem carência.

[ X ] Aprovado

[c-1] O fundo paga o resgate em D+0.
[c-2] A taxa de administração é de 2% ao ano.

Data de revisão: 2026-01-15"""


def make_case(prompt, review_date="2026-01-15", gold=GOLD, extra_messages=()):
    return {
        "id": "case-1",
        "split": "train",
        "review_date": review_date,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": json.dumps(gold)}],
    }


def br_case(**kwargs):
    return make_case(BR_PROMPT.format(long="x" * 5000), **kwargs)


def test_packet_indexes_rules_only():
    packet = build_packet(br_case())
    assert set(packet) == {"cvm175-art1", "cvm175-art2", "cvm175-art10"}
    assert all(entry["kind"] == "rule" for entry in packet.values())
    assert "c-1" not in packet and "c-2" not in packet


def test_rule_text_keeps_original_line_breaks():
    packet = build_packet(br_case())
    assert packet["cvm175-art1"]["text"] == "Os fundos devem cumprir\no disposto nesta Resolução."
    assert packet["cvm175-art2"]["text"] == "É vedado [  ] o resgate antecipado."
    assert len(packet["cvm175-art10"]["text"]) == len("Texto longo. ") + 5000


def test_packet_carries_the_ruleset_source_and_date():
    packet = build_packet(br_case())
    source = packet["cvm175-art1"]["source"]
    assert source.startswith("# Ruleset br-test@2026-03-04")
    assert "versão: Resolução CVM 175, Anexo I" in source
    assert packet["cvm175-art1"]["date"] == "2026-01-15"


def test_date_falls_back_to_the_prompt():
    case = br_case()
    del case["review_date"]
    assert build_packet(case)["cvm175-art1"]["date"] == "2026-01-15"


def test_us_prompt_markers():
    packet = build_packet(make_case(US_PROMPT, review_date="2025-06-30"))
    assert set(packet) == {"sec-23c-3-b-5"}
    assert packet["sec-23c-3-b-5"]["kind"] == "rule"
    assert packet["sec-23c-3-b-5"]["date"] == "2025-06-30"
    assert lookup(packet, "sec-doc-1")["found"] is False


def test_packet_never_reads_the_gold_answer():
    gold = {"overall": "not_approvable", "findings": [{"type": "conflict", "provision_ids": ["fake-only-in-gold"]}]}
    assert "fake-only-in-gold" not in build_packet(br_case(gold=gold))


def test_lookup_normalizes_brackets_and_whitespace():
    packet = build_packet(br_case())
    assert lookup(packet, "cvm175-art1")["found"] is True
    assert lookup(packet, "  [cvm175-art1] ")["found"] is True
    assert lookup(packet, "[cvm175-art1]")["id"] == "cvm175-art1"
    assert lookup(packet, "CVM175-ART1") == {"found": False, "id": "CVM175-ART1", "error": "not_found"}


def test_document_tags_are_not_indexed():
    packet = build_packet(br_case())
    assert lookup(packet, "c-1") == {"found": False, "id": "c-1", "error": "not_found"}
    assert json.loads(execute_tool_call(packet, json.dumps({"id": "c-2"}))) == {
        "found": False,
        "id": "c-2",
        "error": "not_found",
    }


def test_quote_hit_returns_the_original_block_and_location():
    packet = build_packet(br_case())
    out = lookup_quote(packet, "O fundo paga o resgate\nem D+0, sem carência")
    assert out["found"] is True and out["kind"] == "document"
    assert out["quote"] == "O fundo paga o resgate\nem D+0, sem carência"
    assert out["passage"] == "O fundo paga o resgate\nem D+0, sem carência."
    assert out["location"]["paragraph"] == 3
    assert out["location"]["line"] == 7
    assert out["location"]["char_start"] == BR_DOCUMENT.index("O fundo paga")
    assert BR_DOCUMENT[out["location"]["char_start"] : out["location"]["char_end"]] == (
        "O fundo paga o resgate\nem D+0, sem carência"
    )
    assert out["matches"] == 1
    assert out["source"] == "<!-- BR | https://example.test/doc.docx | abc -->"
    assert out["date"] == "2026-01-15"


def test_quote_matching_collapses_document_line_breaks():
    packet = build_packet(br_case())
    out = lookup_quote(packet, "O fundo paga o resgate em D+0, sem carência")
    assert out["found"] is True
    assert out["passage"] == "O fundo paga o resgate\nem D+0, sem carência."
    assert BR_DOCUMENT[out["location"]["char_start"] : out["location"]["char_end"]] == (
        "O fundo paga o resgate\nem D+0, sem carência"
    )


def test_quote_reports_every_match_and_the_first_passage():
    packet = build_packet(br_case())
    out = lookup_quote(packet, "O fundo paga o resgate em D+0")
    assert out["found"] is True and out["matches"] == 2
    assert out["location"]["paragraph"] == 3 and out["location"]["line"] == 7


def test_quote_matches_fullwidth_characters_by_nfkc():
    packet = build_packet(br_case())
    out = lookup_quote(packet, "A taxa de administração é de 2％ ao ano")
    assert out["found"] is True
    assert out["passage"] == "[c-1] O fundo paga o resgate em D+0.\n[c-2] A taxa de administração é de 2% ao ano."
    start, end = out["location"]["char_start"], out["location"]["char_end"]
    assert BR_DOCUMENT[start:end] == "A taxa de administração é de 2% ao ano"


def test_quote_source_falls_back_to_document():
    packet = build_packet(make_case(US_PROMPT, review_date="2025-06-30"))
    out = lookup_quote(packet, "We charge a management fee\nof two percent a year")
    assert out["found"] is True
    assert out["source"] == "document"
    assert out["date"] == "2025-06-30"
    assert out["passage"] == "We charge a management fee\nof two percent a year."


def test_quote_miss():
    packet = build_packet(br_case())
    assert lookup_quote(packet, "nothing like this wording is in the filing") == {
        "found": False,
        "quote": "nothing like this wording is in the filing",
        "error": "not_found",
    }


def test_quote_too_short_and_empty_document():
    packet = build_packet(br_case())
    for quote in ("O fundo", "   \n ", "curto"):
        out = lookup_quote(packet, quote)
        assert out["found"] is False and out["error"] == "quote_too_short"
    bare = build_packet(make_case("no document here", review_date="2026-01-15"))
    assert lookup_quote(bare, "O fundo paga o resgate em D+0")["error"] == "not_found"


def test_tool_call_round_trip():
    packet = build_packet(br_case())
    hit = json.loads(execute_tool_call(packet, json.dumps({"id": "[cvm175-art2]"})))
    assert hit["found"] is True and hit["kind"] == "rule"
    quoted = json.loads(execute_tool_call(packet, json.dumps({"quote": "O fundo paga o resgate em D+0"})))
    assert quoted["found"] is True and quoted["matches"] == 2 and quoted["kind"] == "document"
    miss = json.loads(execute_tool_call(packet, json.dumps({"id": "nope"})))
    assert miss == {"found": False, "id": "nope", "error": "not_found"}
    quote_miss = json.loads(execute_tool_call(packet, json.dumps({"quote": "absent from the filing entirely"})))
    assert quote_miss == {"found": False, "quote": "absent from the filing entirely", "error": "not_found"}


def test_bad_arguments():
    packet = build_packet(br_case())
    for arguments in (
        "not json",
        "[]",
        "null",
        "{}",
        json.dumps({"other": 1}),
        json.dumps({"id": "cvm175-art1", "quote": "O fundo paga o resgate em D+0"}),
        json.dumps({"id": 7}),
        json.dumps({"quote": ["O fundo paga o resgate em D+0"]}),
        "",
        None,
    ):
        assert json.loads(execute_tool_call(packet, arguments)) == {
            "found": False,
            "id": None,
            "error": "bad_arguments",
        }


def test_tool_schema_shape():
    assert TOOL_NAME == "lookup"
    assert TOOL_SCHEMA["type"] == "function"
    assert TOOL_SCHEMA["function"]["name"] == "lookup"
    parameters = TOOL_SCHEMA["function"]["parameters"]
    assert set(parameters["properties"]) == {"id", "quote"}
    assert parameters["anyOf"] == [{"required": ["id"]}, {"required": ["quote"]}]
