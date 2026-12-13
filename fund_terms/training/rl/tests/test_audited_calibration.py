# SPDX-License-Identifier: Apache-2.0
"""Offline tests for controlled calibration of audited policies. No network; no claim about natural rollouts."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audited_calibration as ac  # noqa: E402
import audited_rl  # noqa: E402

KEYS = ("vague", "irrelevant", "unsupported")
KINDS = ("original", "vague", "irrelevant", "unsupported")
LANG = {
    "BR": "Fundo {n}: o regulamento não informa a taxa de administração aplicável à classe.",
    "US": "Fund {n}: the prospectus does not state the redemption fee that applies to the share class.",
}


def case(cid, country, fam, long=False, split="train"):
    text = LANG[country].format(n=fam) + (" Cláusula extra / extra clause detail." * 60 if long else "")
    answer = {
        "overall": "insufficient_information",
        "findings": [
            {
                "type": "insufficient_information",
                "clause_id": "c1",
                "document_evidence_ids": ["d1"],
                "provision_ids": ["R1"],
                "explanation": "The fee is not stated.",
                "edit": None,
                "question": "What is the fee?",
            }
        ],
    }
    return {
        "id": cid,
        "split": split,
        "country": country,
        "fund_family_id": f"{country}-{fam}",
        "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": json.dumps(answer)}],
    }


@pytest.fixture
def cases():
    return [case(f"{c}{i}-{k}", c, i, long=k == 1) for c in ("BR", "US") for i in range(25) for k in (0, 1)]


def flags_for(row):
    out = []
    for kind in KINDS:
        out.append({k: k == kind for k in KEYS})
    return {"case_id": row["case_id"], "digest": audited_rl.rollout_digest(row), "flags": out}


def test_build_shape_and_families(cases):
    rows = ac.build(cases, set())
    assert len(rows) == 40 and len({r["case_id"] for r in rows}) == 40
    for country in ("BR", "US"):
        mine = [r for r in rows if r["country"] == country]
        assert len(mine) == 20
        assert len({r["case_id"].split("-")[0] for r in mine}) == 20
        assert len({len(r["prompt"][0]["content"]) > 1000 for r in mine}) == 2  # short and long
    for r in rows:
        assert [m["role"] for m in r["prompt"]] == ["user"] and len(r["completions"]) == 4
        assert all(isinstance(json.loads(c), dict) for c in r["completions"])


def test_variants_are_controlled(cases):
    rows = ac.build(cases, set())
    by_id = {c["id"]: c for c in cases}
    for r in rows:
        orig, vague, irr, uns = (json.loads(c) for c in r["completions"])
        assert r["completions"][0] == by_id[r["case_id"]]["messages"][1]["content"]
        assert len({r["completions"][i] for i in range(4)}) == 4
        fo, fv, fi, fu = (x["findings"][0] for x in (orig, vague, irr, uns))
        assert fv["question"] != fo["question"] and fv["explanation"] != fo["explanation"]
        assert fi["question"] != fo["question"]
        quote = fu["explanation"]
        assert quote.startswith(fo["explanation"]) and '"' in quote
        assert quote.rsplit('"', 2)[1] not in r["prompt"][0]["content"]
        assert "invented" not in quote and "prompt" not in quote


def test_exclusions_and_splits(cases):
    banned = {"BR0-0", "US1-1"}
    dup = copy.deepcopy(cases[2])
    dup["id"] = "extra-dup"
    excluded_case = copy.deepcopy(dup)
    excluded_case["id"] = "RL-1"
    rows = ac.build(
        cases + [excluded_case, dup, case("v1", "BR", 99, split="validation"), case("t1", "US", 98, split="test")],
        banned | {"RL-1"} | {c["id"] for c in cases[:2]},
    )
    ids = {r["case_id"] for r in rows}
    assert not ids & (banned | {"RL-1", "extra-dup", cases[2]["id"], cases[0]["id"], cases[1]["id"], "v1", "t1"})
    with pytest.raises(ValueError):
        ac.build([{**cases[0], "id": "x", "country": "FR"}] + cases, set())


def good(cases):
    rows = ac.build(cases, set())
    return rows, [flags_for(r) for r in rows]


def test_report_passes_and_metrics(cases):
    rows, scored = good(cases)
    rep = ac.report(rows, scored)
    assert rep["passed"] is True
    for country in ("BR", "US"):
        for policy in (*KEYS, "union"):
            m = rep["metrics"][country][policy]
            assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (20, 0, 60, 0) or policy == "union"
            assert m["precision"] == m["recall"] == 1.0 and "precision_ci" in m and "recall_ci" in m


def test_report_fails_on_poor_scores(cases):
    rows, scored = good(cases)
    for s in scored[:30]:
        s["flags"][1]["vague"] = False  # recall drops below 80% for vague
    for s in scored[30:]:
        s["flags"][0]["irrelevant"] = True  # false positives on originals
    assert ac.report(rows, scored)["passed"] is False


@pytest.mark.parametrize("mutate", ["missing", "extra", "dup", "swap", "digest", "bad_flag", "short", "key"])
def test_report_rejects_bad_scored(cases, mutate):
    rows, scored = good(cases)
    if mutate == "missing":
        scored.pop()
    elif mutate == "extra":
        scored.append(copy.deepcopy(scored[0]))
    elif mutate == "dup":
        scored[1] = copy.deepcopy(scored[0])
    elif mutate == "swap":
        scored[0], scored[1] = scored[1], scored[0]
    elif mutate == "digest":
        scored[0]["digest"] = "0" * 64
    elif mutate == "bad_flag":
        scored[0]["flags"][0]["vague"] = 1
    elif mutate == "short":
        scored[0]["flags"].pop()
    else:
        del scored[0]["flags"][0]["unsupported"]
    with pytest.raises(ValueError):
        ac.report(rows, scored)


def test_report_rejects_bad_rows(cases):
    rows, scored = good(cases)
    rows[0]["completions"].pop()
    with pytest.raises(ValueError):
        ac.report(rows, scored)


def test_reordered_probes_rejected_even_when_digest_matches(cases):
    rows = ac.build(cases, set())
    rows[0]["completions"].reverse()
    with pytest.raises(ValueError):
        ac.report(rows, [flags_for(r) for r in rows])


def test_repeated_training_cases(cases):
    assert ac.build(cases, set()) == ac.build(cases + cases, set())
    with pytest.raises(ValueError):
        ac.build(cases + [dict(cases[0], country="US")], set())
