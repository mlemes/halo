# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the verdict-stratified selection CLI and its per-country quota."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import select_groups as sg  # noqa: E402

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
GOOD = {
    "not_approvable": {"overall": "not_approvable", "findings": [CONFLICT]},
    "insufficient_information": {"overall": "insufficient_information", "findings": [MISSING]},
    "approvable": {"overall": "approvable", "findings": []},
}
WRONG = {
    "not_approvable": {"overall": "approvable", "findings": []},
    "insufficient_information": {"overall": "approvable", "findings": []},
    "approvable": {"overall": "not_approvable", "findings": [CONFLICT]},
}


def raw(answer):
    return json.dumps(answer)


def make_case(case_id, verdict, country="BR", source=None):
    return {
        "id": case_id,
        "split": "train",
        "country": country,
        "version": "v1",
        "version_label": "v1",
        "source_sha256": source or f"source-{case_id}",
        "messages": [
            {"role": "user", "content": PROMPT},
            {"role": "assistant", "content": raw(GOOD[verdict])},
        ],
    }


def make_rollout(case):
    verdict = json.loads(case["messages"][1]["content"])["overall"]
    return {
        "case_id": case["id"],
        "prompt": [{"role": "user", "content": case["messages"][0]["content"]}],
        "completions": [raw(GOOD[verdict]), raw(WRONG[verdict])] * 2,
    }


def world(counts=(15, 15, 15), countries=("BR",), sources=None):
    cases, rollouts = [], []
    for country in countries:
        for verdict, count in zip(("not_approvable", "insufficient_information", "approvable"), counts, strict=True):
            for index in range(count):
                case_id = f"{country}-{verdict}-{index:02d}"
                source = sources.get(case_id) if sources else None
                case = make_case(case_id, verdict, country, source)
                cases.append(case)
                rollouts.append(make_rollout(case))
    return cases, rollouts


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def test_select_stratified_spends_the_default_quota_per_country():
    cases, rollouts = world(countries=("BR", "US"))
    selected, report = sg.select_stratified(rollouts, cases, None, 20, seed=7)
    assert len(selected) == 40
    for country in ("BR", "US"):
        assert report["counts"][country] == {
            "not_approvable": 11, "insufficient_information": 6, "approvable": 3,
        }
    assert [(row["country"], row["gold_overall"], row["case_id"]) for row in selected] == sorted(
        (row["country"], row["gold_overall"], row["case_id"]) for row in selected
    )
    assert {row["gold_overall"] for row in selected} == set(GOOD)


def test_selection_is_deterministic_per_seed_and_seed_sensitive():
    cases, rollouts = world()
    first = [row["case_id"] for row in sg.select_stratified(rollouts, cases, None, 20, seed=3)[0]]
    assert first == [row["case_id"] for row in sg.select_stratified(rollouts, cases, None, 20, seed=3)[0]]
    assert first != [row["case_id"] for row in sg.select_stratified(rollouts, cases, None, 20, seed=4)[0]]


def test_at_most_one_case_per_source_sha256():
    cases, rollouts = world(counts=(15, 15, 4))
    # two approvable cases claim one source; the target of 3 is met from three distinct sources
    cases[2 * 15]["source_sha256"] = cases[2 * 15 + 1]["source_sha256"] = "one-source"
    selected, _ = sg.select_stratified(rollouts, cases, None, 20, seed=0)
    approvable = [row for row in selected if row["gold_overall"] == "approvable"]
    assert len(approvable) == 3
    assert len({case.get("source_sha256") for case in cases
                if case["id"] in {row["case_id"] for row in approvable}}) == 3


def test_flag_ids_restrict_the_pool():
    cases, rollouts = world()
    flagged = {case["id"] for case in cases} - {"BR-not_approvable-00"}
    selected, _ = sg.select_stratified(rollouts, cases, flagged, 20, seed=0)
    assert "BR-not_approvable-00" not in {row["case_id"] for row in selected}
    assert len(selected) == 20


def test_a_short_bucket_raises():
    cases, rollouts = world(counts=(5, 15, 15))
    with pytest.raises(sg.SelectionError, match="not_approvable"):
        sg.select_stratified(rollouts, cases, None, 20)


def test_a_verdict_share_under_the_minimum_raises():
    cases, rollouts = world()
    quota = {"not_approvable": 0.4, "insufficient_information": 0.4, "approvable": 0.2}
    with pytest.raises(sg.SelectionError, match="below"):
        sg.select_stratified(rollouts, cases, None, 20, quota=quota)


def test_cli_writes_selected_ids_and_its_report(tmp_path):
    cases, rollouts = world()
    rp = write_jsonl(tmp_path / "rollouts.jsonl", rollouts)
    cp = write_jsonl(tmp_path / "cases.jsonl", cases)
    out = tmp_path / "sel"
    assert sg.main(["--rollouts", str(rp), "--cases", str(cp), "--out-dir", str(out),
                    "--per-country", "20", "--seed", "5"]) == 0
    ids = (out / "selected.txt").read_text().splitlines()
    assert len(ids) == 20
    summary = json.loads((out / "selection.json").read_text())
    assert summary["seed"] == 5 and summary["per_country"] == 20
    assert summary["counts"]["BR"] == {"not_approvable": 11, "insufficient_information": 6, "approvable": 3}
    assert summary["selected_sha256"] == hashlib.sha256((out / "selected.txt").read_bytes()).hexdigest()


def test_cli_refuses_top_and_points_at_per_country(tmp_path, capsys):
    cases, rollouts = world()
    rp = write_jsonl(tmp_path / "rollouts.jsonl", rollouts)
    cp = write_jsonl(tmp_path / "cases.jsonl", cases)
    out = tmp_path / "sel"
    with pytest.raises(SystemExit) as raised:
        sg.main(["--rollouts", str(rp), "--cases", str(cp), "--out-dir", str(out), "--top", "500"])
    assert raised.value.code != 0
    assert "--per-country" in capsys.readouterr().err
    assert not (out / "selected.txt").exists()


def test_cli_writes_nothing_when_the_bucket_is_short(tmp_path):
    cases, rollouts = world(counts=(5, 15, 15))
    rp = write_jsonl(tmp_path / "rollouts.jsonl", rollouts)
    cp = write_jsonl(tmp_path / "cases.jsonl", cases)
    out = tmp_path / "sel"
    assert sg.main(["--rollouts", str(rp), "--cases", str(cp), "--out-dir", str(out),
                    "--per-country", "20"]) != 0
    assert not out.exists()
