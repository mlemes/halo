# SPDX-License-Identifier: Apache-2.0
"""Provision-ID checks: a finding may cite a listed ID or an inline sub-item its parent writes, nothing else."""

import pytest

import citations
import task_score

BR = (
    "Analyse the document against the rules.\n"
    "[CONTEXTO REGULATÓRIO]\n"
    "[rs-1] Ruleset one.\n"
    "[r-1] Rule one: the fee must not exceed two percent.\n"
    "[r-2] Rule two: the manager must disclose the custodian.\n"
    "[DOCUMENTO]\n"
    "[c-1] Clause one: the fee is three percent.\n"
    "Data de revisão: 2024-05-01"
)

US = (
    "Analyse the document against the rules.\n"
    "[REGULATORY CONTEXT]\n"
    "[sec-23c-3-b-4-i] (4)(i) The fund must comply with the following: (A) keep records; "
    "(B) file reports; (D) name a custodian.\n"
    "[sec-23c-3-b-5] Another rule.\n"
    "[DOCUMENT]\n"
    "[c-1] Clause one: the fund keeps records.\n"
    "Review date: 2024-05-01"
)


def finding(provision_ids, kind="insufficient_information"):
    return {
        "type": kind,
        "clause_id": "c-1",
        "document_evidence_ids": [],
        "provision_ids": list(provision_ids),
        "explanation": "e",
        "edit": None,
        "question": "Who is the custodian?",
    }


# ------------------------------------------------------------ supplied_provisions


def test_supplied_provisions_maps_each_listed_id_to_its_text():
    provisions = citations.supplied_provisions(BR)
    assert list(provisions) == ["rs-1", "r-1", "r-2"]
    assert provisions["r-1"] == "Rule one: the fee must not exceed two percent."
    assert "DOCUMENTO" not in "".join(provisions.values())


def test_the_first_occurrence_of_an_id_wins():
    prompt = BR.replace("[r-2] Rule two", "[r-1] A repeat of rule one.\n[r-2] Rule two")
    assert citations.supplied_provisions(prompt)["r-1"] == "Rule one: the fee must not exceed two percent."


@pytest.mark.parametrize(
    "prompt",
    [
        "no regulatory-context section at all\n[DOCUMENTO]\n[c-1] clause\n",
        "[DOCUMENT]\nonly the document marker\n",
        "",
    ],
)
def test_a_prompt_without_a_context_section_supplies_nothing(prompt):
    assert citations.supplied_provisions(prompt) == {}


# ------------------------------------------------------------- valid_provision_id


def test_a_listed_id_is_valid():
    provisions = citations.supplied_provisions(BR)
    assert citations.valid_provision_id("r-1", provisions) is True
    assert citations.valid_provision_id("r-9", provisions) is False


def test_an_inline_child_is_valid():
    provisions = citations.supplied_provisions(US)
    assert citations.valid_provision_id("sec-23c-3-b-4-i-D", provisions) is True


def test_a_marker_the_parent_does_not_write_is_invalid():
    provisions = citations.supplied_provisions(US)
    assert citations.valid_provision_id("sec-23c-3-b-4-i-E", provisions) is False
    assert citations.valid_provision_id("sec-23c-3-b-4-i-C", provisions) is False


def test_a_near_sibling_parent_is_invalid():
    provisions = citations.supplied_provisions(US)
    assert citations.valid_provision_id("sec-23c-3-b-5-A", provisions) is False


def test_multi_segment_children_must_appear_in_order():
    prompt = US.replace("(D) name a custodian.", "(D) name a custodian: (1) its address; (2) its agent.")
    provisions = citations.supplied_provisions(prompt)
    assert citations.valid_provision_id("sec-23c-3-b-4-i-D-1", provisions) is True
    assert citations.valid_provision_id("sec-23c-3-b-4-i-D-1-2", provisions) is True
    assert citations.valid_provision_id("sec-23c-3-b-4-i-D-2-1", provisions) is False
    assert citations.valid_provision_id("sec-23c-3-b-4-i-A-B", provisions) is True


def test_the_longest_listed_parent_prefix_decides_and_there_is_no_shorter_fallback():
    provisions = {"p": "the parent writes (D)", "p-q": "this parent writes nothing"}
    assert citations.valid_provision_id("p-q-D", provisions) is False
    assert citations.valid_provision_id("p-D", provisions) is True


# --------------------------------------------------------- invalid_provision_ids


def test_invalid_entries_are_reported_in_order_and_non_strings_as_repr():
    bad = finding(["r-1", "r-9", "r-2", 7, None])
    assert citations.invalid_provision_ids(bad, BR) == ["r-9", "7", "None"]


def test_nothing_to_check_against_without_a_context_section():
    assert citations.invalid_provision_ids(finding(["r-404"]), "instructions only\n[DOCUMENTO]\nclause\n") == []


def test_the_inline_child_passes_and_its_near_sibling_fails():
    assert citations.invalid_provision_ids(finding(["sec-23c-3-b-4-i-D"]), US) == []
    assert citations.invalid_provision_ids(finding(["sec-23c-3-b-4-i-E"]), US) == ["sec-23c-3-b-4-i-E"]


# ---------------------------------------------------------------- is_grounded


def test_is_grounded_accepts_a_listed_provision_and_its_inline_child():
    assert task_score.is_grounded(finding(["r-1"]), BR) is True
    assert task_score.is_grounded(finding(["sec-23c-3-b-4-i-D"]), US) is True


def test_is_grounded_rejects_an_unlisted_provision():
    assert task_score.is_grounded(finding(["r-404"]), BR) is False
    assert task_score.is_grounded(finding(["sec-23c-3-b-4-i-E"]), US) is False


def test_a_non_string_provision_id_is_not_grounded():
    assert task_score.is_grounded(finding([7]), BR) is False


def test_is_grounded_still_accepts_any_id_without_a_context_section():
    assert task_score.is_grounded(finding(["r-404"]), "[DOCUMENTO]\n[c-1] clause\n") is True


def test_bracketed_citation_names_the_same_provision():
    provisions = {"cvm175-pg-art1": " Art. 1."}
    assert citations.valid_provision_id("[cvm175-pg-art1]", provisions)
    assert citations.valid_provision_id(" [cvm175-pg-art1] ", provisions)
    assert not citations.valid_provision_id("[cvm175-pg-art2]", provisions)


def test_a_heading_ends_the_provision_text():
    prompt = (
        "Intro.\n[REGULATORY CONTEXT]\n[p] no items here\n## New section (i)\n[q] other (a)\n[DOCUMENT]\nDoc.\n"
    )
    provisions = citations.supplied_provisions(prompt)
    assert "(i)" not in provisions["p"]
    assert not citations.valid_provision_id("p-i", provisions)
    assert citations.valid_provision_id("q-a", provisions)
