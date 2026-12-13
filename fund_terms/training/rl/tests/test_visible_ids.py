# SPDX-License-Identifier: Apache-2.0
"""Synthetic tests of visible_ids.mark, prompts and the CLI refusals."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import visible_ids  # noqa: E402

from fund_terms.results.visible_v6 import summarize  # noqa: E402

HEAD = {
    "BR": "Analise o documento.\n[CONTEXTO REGULATÓRIO]\n[r-1] Regra um.\n\n[r-2] Regra dois.\n[DOCUMENTO]\n",
    "US": "Analyse the document.\n[REGULATORY CONTEXT]\n[r-1] Rule one.\n\n[r-2] Rule two.\n[DOCUMENT]\n",
}
FOOT = {"BR": "Data de revisão: 2024-05-01", "US": "Review date: 2024-05-01"}
LINES = ["A" * 500 + "\n", "B" * 500 + "\n", "\n", "  C line  \n", "D" * 900 + "\n", "E short\n"]
BODY = "".join(LINES)


def prompt(country, body=BODY, head=None, foot=None):
    return (head or HEAD[country]) + body + (foot or FOOT[country])


def between(text):
    return re.split(r"\[DOCUMENTO?\]\n", text, maxsplit=1)[1].rsplit("\n", 1)[0] + "\n"


@pytest.mark.parametrize("country", ["BR", "US"])
def test_map_concatenates_to_original_body(country):
    _, docs = visible_ids.mark(prompt(country), country)
    assert list(docs) == ["doc-0001", "doc-0002", "doc-0003"]
    assert "".join(docs.values()) == BODY


def test_passage_splitting_rules():
    _, docs = visible_ids.mark(prompt("US"), "US")
    # 500+500 reaches 800; the blank line stays attached; next nonblank starts a new passage.
    assert docs["doc-0001"] == LINES[0] + LINES[1] + LINES[2]
    # A long line is never split.
    assert docs["doc-0002"] == LINES[3] + LINES[4]
    assert docs["doc-0003"] == LINES[5]


@pytest.mark.parametrize("country", ["BR", "US"])
def test_only_markers_are_inserted(country):
    marked, docs = visible_ids.mark(prompt(country), country)
    stripped = re.sub(r"\[doc-\d{4}\] ", "", marked)
    assert marked.count("[doc-0001] ") == 1 and marked.count("[doc-0003] ") == 1
    # Header rules, document body and footer survive byte for byte.
    assert marked.endswith(FOOT[country]) and stripped.endswith(FOOT[country])
    assert between(stripped).endswith(BODY)
    assert HEAD[country].split("\n", 1)[1] in stripped
    assert "[doc-0001] " + "A" * 500 in marked
    assert "[doc-0002]   C line  \n" in marked  # marker, one space, then the original line
    assert all(not v.startswith("[doc-") for v in docs.values())


def test_marker_precedes_first_nonblank_even_after_blank_lines():
    body = "\n\nfirst\n" + "x" * 800 + "\n\nsecond\n"
    marked, docs = visible_ids.mark(prompt("US", body), "US")
    assert "\n\n[doc-0001] first\n" in marked
    assert "\n\n[doc-0002] second\n" in marked
    assert "".join(docs.values()) == body


@pytest.mark.parametrize(("country", "word"), [("BR", "identificadores"), ("US", "identifiers")])
def test_instruction_is_language_matched_and_before_context(country, word):
    marked, _ = visible_ids.mark(prompt(country), country)
    ctx = "[CONTEXTO REGULATÓRIO]" if country == "BR" else "[REGULATORY CONTEXT]"
    added = marked[: marked.index(ctx)].replace(HEAD[country].split(ctx)[0], "", 1)
    assert "doc-" in added and "clause_id" in added and "document_evidence_ids" in added
    assert "provision_ids" in added and word in added.lower()


@pytest.mark.parametrize("country", ["BR", "US"])
def test_instruction_does_not_leak_labels(country):
    marked, _ = visible_ids.mark(prompt(country), country)
    low = marked.lower()
    for banned in ("approvable", "not_approvable", "gold", "verdict", "reward", "label"):
        assert banned not in low
    assert marked.count("[doc-") == 3


def test_other_language_instruction_not_used():
    br, _ = visible_ids.mark(prompt("BR"), "BR")
    us, _ = visible_ids.mark(prompt("US"), "US")
    assert "identifiers" not in br.lower() and "identificadores" not in us.lower()


def test_mark_is_deterministic_and_pure():
    p = prompt("US")
    assert visible_ids.mark(p, "US") == visible_ids.mark(p, "US")
    assert p == prompt("US")


@pytest.mark.parametrize(
    "bad",
    [
        prompt("US", "[doc-0007] already tagged\n"),
        prompt("US", "see doc-0001 here\n"),
        prompt("US", ""),
        prompt("US", "\n \t\n"),
        prompt("US", foot="no footer"),
        prompt("US").replace("[DOCUMENT]\n", ""),
        prompt("US").replace("[REGULATORY CONTEXT]\n", ""),
        prompt("US", head=HEAD["US"] + "[DOCUMENT]\n"),
        prompt("US", head=HEAD["US"].replace("[REGULATORY CONTEXT]", "[REGULATORY CONTEXT]\n[REGULATORY CONTEXT]")),
        "",
    ],
)
def test_malformed_or_colliding_prompts_rejected(bad):
    with pytest.raises(ValueError):
        visible_ids.mark(bad, "US")


def test_tag_in_rules_section_rejected():
    with pytest.raises(ValueError):
        visible_ids.mark(prompt("US", head=HEAD["US"].replace("Rule one.", "[doc-0001] Rule one.")), "US")


def test_language_country_mismatch_rejected():
    with pytest.raises(ValueError):
        visible_ids.mark(prompt("BR"), "US")
    with pytest.raises(ValueError):
        visible_ids.mark(prompt("US"), "BR")
    with pytest.raises(ValueError):
        visible_ids.mark(prompt("US"), "FR")


def test_prompts_refuses_unpinned_train(tmp_path):
    train = tmp_path / "train.jsonl"
    train.write_text('{"id": "x", "split": "train"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        visible_ids.prompts(train)


def _run(argv):
    try:
        return visible_ids.main(argv)
    except (ValueError, SystemExit, OSError) as exc:
        return exc


def test_collect_refuses_modified_prompts_before_any_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(visible_ids, "prompts", lambda _: [{"case_id": "x", "prompt": []}])
    train = tmp_path / "train.jsonl"
    train.write_text('{"id": "x", "split": "train"}\n', encoding="utf-8")
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"case_id": "x", "prompt": [{"role": "user", "content": "tampered"}]}\n', encoding="utf-8")
    out = tmp_path / "out.jsonl"
    result = _run(
        [
            "collect",
            "--train",
            str(train),
            "--prompts",
            str(prompts),
            "--out",
            str(out),
            "--model-dir",
            str(tmp_path),
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--concurrency",
            "1",
            "--timeout",
            "1",
        ]
    )
    assert result == 2
    assert "differs from the regenerated" in capsys.readouterr().err
    assert not out.exists() and not Path(f"{out}.manifest.json").exists()


def test_export_refuses_unpinned_train(tmp_path):
    out = tmp_path / "prompts.jsonl"
    train = tmp_path / "train.jsonl"
    train.write_text("", encoding="utf-8")
    assert _run(["export", "--train", str(train), "--out", str(out)]) not in (0, None)
    assert not out.exists()


@pytest.mark.parametrize(
    "address", ["https://example.org/v1", "http://localhost.evil.test/v1", "http://localhost@evil.test/v1"]
)
def test_collect_rejects_nonlocal_server(tmp_path, monkeypatch, capsys, address):
    rows = [{"case_id": "x", "prompt": []}]
    monkeypatch.setattr(visible_ids, "prompts", lambda _: rows)
    file = tmp_path / "prompts.jsonl"
    visible_ids.audited_rl._write_jsonl(file, rows)
    result = visible_ids.main(
        [
            "collect",
            "--train",
            str(file),
            "--prompts",
            str(file),
            "--out",
            str(tmp_path / "out"),
            "--model-dir",
            str(tmp_path),
            "--base-url",
            address,
        ]
    )
    assert result == 2
    assert "loopback" in capsys.readouterr().err


def test_diagnostic_bounds_require_two_correct_and_one_possible_match():
    ref = {
        "type": "insufficient_information",
        "clause_id": "hidden",
        "document_evidence_ids": ["hidden"],
        "provision_ids": ["r-1"],
        "edit": None,
        "question": "Which date?",
        "explanation": "Date missing",
    }
    gold = {"overall": ref["type"], "findings": [ref]}
    pred = dict(ref, clause_id="doc-0001", document_evidence_ids=["doc-0001"], question="What date?")

    def count(*findings):
        answers = [json.dumps(dict(gold, findings=[item])) for item in findings]
        return summarize(prompt("US"), "US", gold, answers + ["invalid"] * (4 - len(answers)))

    wrong = dict(pred, provision_ids=["r-2"])
    assert count(pred)["upper"] == 0
    assert count(wrong, wrong)["upper"] == 0
    assert count(pred, wrong)["printed_subset"] == 1
    assert count(pred, wrong)["distinct_upper"] == 1
    assert count(pred, pred)["distinct_upper"] == 0
    unresolved = dict(pred, document_evidence_ids=["doc-0999"])
    assert count(unresolved, wrong)["upper"] == 1
    assert count(unresolved, wrong)["printed_subset"] == 0


def test_diagnostic_edit_anchor_and_evidence_are_distinct():
    ref = {
        "type": "internal_inconsistency",
        "clause_id": "hidden",
        "document_evidence_ids": ["hidden"],
        "provision_ids": [],
        "edit": {"current_span": "A" * 20, "replacement_span": "X"},
        "question": None,
        "explanation": "Mismatch",
    }
    gold = {"overall": "not_approvable", "findings": [ref]}

    def count(span, cite):
        pred = dict(ref, clause_id=cite, document_evidence_ids=[cite], edit=dict(ref["edit"], current_span=span))
        return summarize(prompt("US"), "US", gold, [json.dumps(dict(gold, findings=[pred]))] * 4)

    assert count("A" * 16, "doc-0001")["edit_in_cited_passage"] == 4
    assert count("A" * 16, "doc-0002")["edit_in_cited_passage"] == 0
    assert count("A" * 15, "doc-0001")["upper"] == 0
    assert count("Z" * 20, "doc-0001")["upper"] == 0
    ref["edit"]["current_span"] = FOOT["US"]
    assert count(FOOT["US"], "doc-0001")["upper"] == 1
    assert count(FOOT["US"], "doc-0001")["edit_in_filing"] == 0


def test_clean_approvals_only_contribute_to_permissive_total():
    gold = {"overall": "approvable", "findings": []}
    summary = summarize(prompt("US"), "US", gold, [json.dumps(gold)] * 4)
    assert summary["upper"] == 1
    assert summary["printed_subset"] == 0
    assert summary["distinct_upper"] == 0
