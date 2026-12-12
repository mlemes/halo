"""The external review's additions: per-verdict recall and precision with denominators, the false-approval rate, the
majority-class baseline, the per-case (primary) strict F1 and the fund-family-clustered bootstrap.

The rows are built here in the schemas `scores.jsonl` and the dataset use, so these tests need no local fixtures.
"""
import json
import pathlib
import subprocess
import sys

import pytest

from fteval.__main__ import case_families_of
from fteval.metrics import (PRIMARY_FINDING_METRIC, bootstrap, breakdown, calculate, case_strict_f1, cluster_draws,
                            clustered_ci, false_approval, macro_f1, macro_f1_delta_ci, macro_f1_of_pairs,
                            majority_class_rows, per_verdict, verdict_counts, zero_finding_approvable)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def row(case_id="c1", seed=0, gold=1, pred=1, matched=1, gold_overall="not_approvable", overall="not_approvable",
        parsed=True):
    """One scores.jsonl row, with every key calculate() reads."""
    return {"model": "m", "case_id": case_id, "seed": seed, "country": "BR", "slice": "standard",
            "version_label": "original", "gold": gold, "pred": pred, "matched_strict": matched,
            "matched_lenient": matched, "gold_overall": gold_overall, "overall": overall, "parsed": parsed,
            "invalid_findings": 0, "error": False, "provision_occurrences": 0, "provision_exists": 0,
            "gold_type_conflict": 1 if gold else 0, "gold_type_insufficient_information": 0,
            "matched_type_conflict": 1 if matched else 0, "matched_type_insufficient_information": 0,
            "edit_ratios": [], "pred_findings": []}


# --- 1. per-verdict recall and precision with denominators --------------------------------------
def test_per_verdict_carries_its_denominators():
    rows = [row("a"), row("b", overall="approvable", gold_overall="approvable"),
            row("c", gold_overall="approvable", overall="not_approvable"),
            row("d", gold_overall="not_approvable", overall="approvable"),
            row("e", gold_overall="insufficient_information", overall=None, parsed=False)]
    result = per_verdict(rows)
    assert result["not_approvable"]["gold"] == 2 and result["not_approvable"]["predicted"] == 2
    assert result["not_approvable"]["correct"] == 1
    assert result["not_approvable"]["recall"] == 0.5 and result["not_approvable"]["precision"] == 0.5
    assert result["approvable"]["gold"] == 2 and result["approvable"]["recall"] == 0.5
    assert result["approvable"]["precision"] == 0.5
    # A verdict that is neither gold nor answered has empty denominators: None, not a perfect 1.0.
    assert result["insufficient_information"] == {"gold": 1, "predicted": 0, "correct": 0, "recall": 0.0, "precision": None}


def test_breakdown_keeps_macro_f1_and_reports_both_strict_f1_measures():
    rows = [row("a"), row("b", gold_overall="approvable", overall="approvable", gold=0, pred=0, matched=0),
            row("c", parsed=False, overall=None, gold=2, pred=0, matched=0)]
    result = breakdown([rows])
    assert result["verdict_macro_f1"]["mean"] == pytest.approx(calculate(rows)["verdict_macro_f1"])
    assert result["strict_f1_micro"]["mean"] == pytest.approx(calculate(rows)["finding_f1_strict"])
    # The per-case mean counts the unparsed case as 0; the micro average pools findings and does not.
    assert result["strict_f1_case_mean"]["mean"] == pytest.approx((1 + 1 + 0) / 3)
    assert result["primary_metric"] == PRIMARY_FINDING_METRIC == "strict_f1_case_mean"
    assert result["cases"] == 3 and result["rows"] == 3


# --- 2. false approvals and approvable answers without findings ---------------------------------
def test_false_approval_rate_uses_only_non_approvable_gold():
    rows = [row("a", pred=0, gold_overall="not_approvable", overall="approvable"),
            row("b", pred=0, gold_overall="insufficient_information", overall="approvable"),
            row("c", gold_overall="not_approvable", overall="not_approvable"),
            row("d", gold_overall="approvable", overall="not_approvable", gold=0, pred=0, matched=0)]
    result = false_approval(rows)
    assert result == {"gold_not_approvable": 3, "answered_approvable": 2, "rate": pytest.approx(2 / 3)}
    # Two of the four answers say approvable and cite no finding: a and b.
    assert zero_finding_approvable(rows) == {"answers": 4, "count": 2, "rate": pytest.approx(0.5)}


def test_false_approval_rate_is_none_without_a_denominator():
    assert false_approval([row(gold_overall="approvable", overall="approvable")])["rate"] is None


# --- 3. the majority-class baseline is scored, not assumed ---------------------------------------
def test_majority_class_baseline_is_computed_from_its_own_rows():
    rows = [row("a", gold_overall="not_approvable"), row("b", gold_overall="approvable", gold=0, pred=0, matched=0),
            row("c", gold_overall="insufficient_information", gold=2, pred=2, matched=2)]
    result = breakdown([majority_class_rows(rows)])
    assert result["verdicts"]["not_approvable"]["precision"] == 1 / 3  # answered all three, one is gold
    assert result["verdicts"]["not_approvable"]["recall"] == 1.0
    assert result["verdicts"]["approvable"]["recall"] == 0.0
    assert result["verdict_accuracy"]["mean"] == pytest.approx(1 / 3)
    # Strict F1: micro is 0 because the slice has gold findings, per case the clean case counts as perfect.
    assert result["strict_f1_micro"]["mean"] == 0.0
    assert result["strict_f1_case_mean"]["mean"] == pytest.approx(1 / 3)
    assert calculate(majority_class_rows(rows))["finding_f1_strict"] == 0.0


def test_majority_class_rows_keep_gold_and_drop_findings():
    pseudo = majority_class_rows([row("a", gold=3, pred=2, matched=2)])[0]
    assert pseudo["overall"] == "not_approvable" and pseudo["pred"] == 0
    assert pseudo["matched_strict"] == 0 and pseudo["gold"] == 3 and pseudo["pred_findings"] == []


# --- 4. the primary metric is the per-case mean ------------------------------------------------
def test_case_strict_f1_scores_an_unparsed_clean_answer_zero():
    assert case_strict_f1(row(gold=0, pred=0, matched=0, parsed=False, overall=None)) == 0.0
    assert case_strict_f1(row(gold=0, pred=0, matched=0, gold_overall="approvable", overall="approvable")) == 1.0


def test_macro_f1_of_pairs_matches_the_slice_metric():
    rows = [row("a"), row("b", overall="approvable"), row("c", gold_overall="approvable", overall=None, parsed=False)]
    counts = {}
    for r in rows:
        key = (r["gold_overall"], r["overall"])
        counts[key] = counts.get(key, 0) + 1
    assert macro_f1_of_pairs(counts) == pytest.approx(macro_f1(verdict_counts(rows)))


# --- 5. the fund-family-clustered bootstrap ------------------------------------------------------
def test_clustered_ci_of_one_value_per_unit_is_the_case_level_bootstrap():
    deltas = {cid: (value, 1) for cid, value in zip("abcdef", [1.0, -2.0, 0.5, 0.0, 2.0, -0.5])}
    assert clustered_ci(deltas, cluster_draws(deltas, 200, 7)) == bootstrap([v for v, _ in deltas.values()], 200, 7)


def test_clustered_ci_resamples_families_not_cases():
    # Two cases per family that agree inside the family: a family draw is a draw of family values, so with equal
    # family sizes the interval equals the case-level bootstrap over the family means, and it is wider than the
    # case-level bootstrap over the six case values it replaces.
    families = {"a1": ("a", 1.0), "a2": ("a", 1.0), "b1": ("b", 0.0), "b2": ("b", 0.0),
                "c1": ("c", 3.0), "c2": ("c", 3.0)}
    per_family = {}
    for family, value in families.values():
        total, count = per_family.get(family, (0.0, 0))
        per_family[family] = (total + value, count + 1)
    cases = {cid: (value, 1) for cid, (_, value) in families.items()}
    clustered = clustered_ci(per_family, cluster_draws(per_family, 200, 7))
    assert clustered == _family_mean_ci([1.0, 0.0, 3.0], 200, 7)
    case_level = clustered_ci(cases, cluster_draws(cases, 200, 7))
    assert clustered[1] - clustered[0] > case_level[1] - case_level[0]
    assert clustered == clustered_ci(per_family, cluster_draws(per_family, 200, 7))


def _family_mean_ci(values, samples, seed):
    """The case-level bootstrap over the family means: what the clustered interval must equal when every family
    holds the same number of cases."""
    import random

    from fteval.metrics import percentile_ci
    rng = random.Random(seed)
    n = len(values)
    return percentile_ci([sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples)])


def test_macro_f1_cluster_interval_is_deterministic_and_covers_the_point_delta():
    model = {"a": {("not_approvable", "not_approvable"): 2}, "b": {("approvable", "not_approvable"): 2},
             "c": {("insufficient_information", "insufficient_information"): 2}}
    base = {"a": {("not_approvable", "not_approvable"): 2}, "b": {("approvable", "not_approvable"): 2},
            "c": {("insufficient_information", "not_approvable"): 2}}
    draws = cluster_draws(model, 50, 3)
    first = macro_f1_delta_ci(model, base, draws)
    assert first == macro_f1_delta_ci(model, base, cluster_draws(model, 50, 3))
    point = macro_f1_of_pairs({pair: n for counts in model.values() for pair, n in counts.items()}) - \
        macro_f1_of_pairs({pair: n for counts in base.values() for pair, n in counts.items()})
    assert point > 0 and first[0] <= point <= first[1]


# --- 6. the family field comes from the run's dataset --------------------------------------------
def _dataset(tmp_path, **overrides):
    cases = [{"id": "c%d" % i, "fund_family_id": "fam-%d" % (i % 2), "country": "BR", "slice": "standard",
              "version_label": "original", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "{}"}]}
             for i in range(3)]
    for case in cases:
        case.update(overrides)
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
    return path


def _manifest(tmp_path, path):
    from fteval.__main__ import file_sha256
    return {"config": {"dataset": str(path)}, "dataset_sha256": file_sha256(path)}


def test_case_families_are_read_from_the_dataset(tmp_path):
    path = _dataset(tmp_path)
    assert case_families_of(_manifest(tmp_path, path), ["c0", "c1", "c2"]) == {"c0": "fam-0", "c1": "fam-1", "c2": "fam-0"}


def test_case_families_are_withheld_when_the_dataset_or_the_field_is_missing(tmp_path):
    path = _dataset(tmp_path)
    manifest = _manifest(tmp_path, path)
    path.unlink()
    assert case_families_of(manifest, ["c0"]) is None
    path = _dataset(tmp_path, fund_family_id=None)
    assert case_families_of(_manifest(tmp_path, path), ["c0", "c1", "c2"]) is None


# --- 7. end to end: the report names every addition ---------------------------------------------
def _case(case_id, country, slice_name, label, family, provisions, document, gold):
    prompt = "Rules:\n" + "\n".join("[%s] rule %s" % (p, p) for p in provisions) + "\n\n[DOCUMENT]\n" + document
    return {"id": case_id, "split": "test", "country": country, "category": "c", "fund_family_id": family,
            "source_sha256": "x", "version": "v1", "version_label": label, "review_date": "2026-01-01",
            "ruleset_id": "r1", "slice": slice_name,
            "messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": json.dumps(gold)}]}


def _conflict(provision, span, replacement="the fund may not lend"):
    return {"type": "conflict", "clause_id": "slug", "document_evidence_ids": ["e"], "provision_ids": [provision],
            "explanation": "x", "edit": {"current_span": span, "replacement_span": replacement}, "question": None}


def _insufficient(provision, question="what?"):
    return {"type": "insufficient_information", "clause_id": "slug", "document_evidence_ids": ["e"],
            "provision_ids": [provision], "explanation": "x", "edit": None, "question": question}


CASES = [
    _case("c1", "BR", "standard", "original", "fam-a", ["br-1", "br-2"], "The fund may lend freely to affiliates.",
          {"overall": "not_approvable", "findings": [_conflict("br-1", "The fund may lend freely")]}),
    _case("c2", "BR", "standard", "original", "fam-a", ["br-3"], "The fund may invest in gold.",
          {"overall": "not_approvable", "findings": [_conflict("br-3", "may invest in gold"),
                                                      _insufficient("br-3", "how much?")]}),
    _case("c3", "BR", "fictional_amendment", "became_invalid", "fam-b", ["br-4"], "The manager may borrow.",
          {"overall": "not_approvable", "findings": [_conflict("br-4", "may borrow")]}),
    _case("c4", "BR", "standard", "original", "fam-b", ["br-5"], "The fund is permitted to operate.",
          {"overall": "approvable", "findings": []}),
    _case("c5", "US", "standard", "viola_norma", "fam-c", ["sec-1"], "The adviser may trade for itself.",
          {"overall": "not_approvable", "findings": [_conflict("sec-1", "may trade for itself")]}),
    _case("c6", "US", "combination", "combination_1", "fam-c", ["sec-2"], "The fund may charge fees.",
          {"overall": "insufficient_information", "findings": [_insufficient("sec-2", "which fees?")]}),
]


def _run(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in CASES), encoding="utf-8")
    rows = []
    for case in CASES:
        gold = json.loads(case["messages"][1]["content"])
        raw = json.dumps(gold)
        if case["id"] == "c5": raw = json.dumps({"overall": "approvable", "findings": []})  # a false approval
        if case["id"] == "c6": raw = "not json"                                            # unparsed
        rows.append({"case_id": case["id"], "seed": 0, "raw": raw})
    (tmp_path / "good.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "weak.jsonl").write_text("".join(json.dumps({"case_id": c["id"], "seed": 0,
                                                             "raw": json.dumps({"overall": "approvable", "findings": []})}) + "\n"
                                                 for c in CASES), encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models:\n  good:\n    backend: mock\n    mock_predictions: good.jsonl\n"
                                          "  weak:\n    backend: mock\n    mock_predictions: weak.jsonl\n")
    (tmp_path / "eval.yaml").write_text("dataset: cases.jsonl\nseeds: [0]\nbaseline: good\nbootstrap: {samples: 50, seed: 7}\n")
    out = tmp_path / "run"
    subprocess.run([sys.executable, "-m", "fteval", "run", "--config", str(tmp_path / "eval.yaml"),
                    "--models-file", str(tmp_path / "models.yaml"), "--models", "good,weak", "--out", str(out)],
                   cwd=ROOT, check=True)
    return out, json.loads((out / "report.json").read_text())


def test_report_adds_breakdown_baseline_and_family_cluster(tmp_path):
    out, report = _run(tmp_path)
    breakdown_all = report["models"]["good"]["breakdown"]["all"]
    assert breakdown_all["verdicts"]["not_approvable"] == {"gold": 4, "predicted": 3, "correct": 3,
                                                           "recall": 0.75, "precision": 1.0}
    assert breakdown_all["false_approval"] == {"gold_not_approvable": 5, "answered_approvable": 1, "rate": 0.2}
    assert breakdown_all["approvable_zero_findings"] == {"answers": 6, "count": 2, "rate": 0.333333}
    assert breakdown_all["strict_f1_micro"]["mean"] == 0.8
    assert breakdown_all["strict_f1_case_mean"]["mean"] == 0.666667  # five per-case values of 1, 0 and 0
    assert set(report["models"]["good"]["breakdown"]) == {"all", "country:BR", "country:US"}
    assert report["primary_finding_metric"]["name"] == "strict_f1_case_mean"
    assert report["bootstrap"]["clustered"]["families"] == 3
    baseline = report["models"]["good"]["majority_baseline"]
    assert baseline["label"].startswith("majority-class baseline")
    assert baseline["slices"]["all"]["verdict_accuracy"]["mean"] == 0.666667
    assert baseline["slices"]["all"]["strict_f1_micro"]["mean"] == 0.0
    assert baseline["slices"]["all"]["strict_f1_case_mean"]["mean"] == 0.166667  # the one clean case, computed
    comparison = report["comparisons"]["weak"]
    assert set(comparison) == {"finding_f1_strict", "verdict_accuracy", "finding_recall_strict", "verdict_macro_f1"}
    for metric in ("finding_f1_strict", "verdict_accuracy", "finding_recall_strict"):
        assert len(comparison[metric]["ci95"]) == 2 and len(comparison[metric]["ci95_fund_family"]) == 2
        assert comparison[metric]["fund_family_clusters"] == 3
    assert comparison["verdict_macro_f1"]["delta"] == pytest.approx(0.095238 - 0.507937, abs=1e-6)
    assert len(comparison["verdict_macro_f1"]["ci95_fund_family"]) == 2
    text = (out / "report.md").read_text()
    assert "fund-family cluster, 3 families" in text
    assert "majority-class baseline" in text.lower()
    before = (out / "report.json").read_bytes()
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    assert (out / "report.json").read_bytes() == before  # the seeded bootstraps rebuild identically


def test_report_withholds_the_family_cluster_when_the_dataset_is_gone(tmp_path):
    out, report = _run(tmp_path)
    assert report["models"]["good"]["breakdown"]["all"]["strict_f1_case_mean"]["mean"] == 0.666667
    (tmp_path / "cases.jsonl").unlink()
    subprocess.run([sys.executable, "-m", "fteval", "report", str(out)], cwd=ROOT, check=True)
    report = json.loads((out / "report.json").read_text())
    assert report["bootstrap"]["clustered"]["families"] is None
    assert "fund_family_id" in report["bootstrap"]["clustered"]["withheld"]
    assert report["comparisons"]["weak"]["finding_f1_strict"]["ci95_fund_family"] is None
    # The existing case-level interval is still reported.
    assert len(report["comparisons"]["weak"]["finding_f1_strict"]["ci95"]) == 2
