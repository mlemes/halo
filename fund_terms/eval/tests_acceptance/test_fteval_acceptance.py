"""Black-box acceptance tests for fteval (CLI + output files only; never imports fteval)."""
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import pytest

from helpers import *  # noqa: F401,F403
import helpers as H

TOL = 1e-6
CASES = H.load_cases()
IDS = [c["id"] for c in CASES]


def approx(x):
    return pytest.approx(x, abs=TOL)


def ok(proc):
    assert proc.returncode == 0, "exit %s\nSTDERR:\n%s\nSTDOUT:\n%s" % (
        proc.returncode, proc.stderr[-2000:], proc.stdout[-1000:])


# ---------------- shared runs (session scoped) ----------------
@pytest.fixture(scope="session")
def perfect_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("perfect")
    proc, out, _, _ = H.run_eval(tmp, {"perfect": H.perfect_rows(CASES)}, seeds=(0, 1))
    ok(proc)
    return out


@pytest.fixture(scope="session")
def garbage_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("garbage")
    proc, out, _, _ = H.run_eval(tmp, {"garbage": H.garbage_rows(CASES)}, seeds=(0, 1))
    ok(proc)
    return out


@pytest.fixture(scope="session")
def partial_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("partial")
    proc, out, _, _ = H.run_eval(tmp, {"partial": H.partial_rows(CASES)}, seeds=(0,))
    ok(proc)
    return out


@pytest.fixture(scope="session")
def compare_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("compare")
    proc, out, _, _ = H.run_eval(
        tmp, {"base": H.perfect_rows(CASES), "bad": H.garbage_rows(CASES)}, baseline="base")
    ok(proc)
    return out


# 1. Perfect model: raw = gold, seed null.
def test_perfect_model_metrics(perfect_run):
    r = H.report(perfect_run)
    for sl in ("all", "country:BR", "country:US", "slice:standard", "n_gold:3+"):
        for m in ("parse_rate", "verdict_accuracy", "verdict_macro_f1", "finding_f1_strict",
                  "finding_precision_strict", "finding_recall_strict", "finding_f1_lenient",
                  "citation_existence", "recall_conflict_strict", "recall_insufficient_strict"):
            assert H.metric(r, "perfect", m, sl) == approx(1.0), (sl, m)
    # n_gold:0 = D6 only: no predicted and no gold findings -> precision/recall/f1 all 1.0
    assert H.metric(r, "perfect", "finding_f1_strict", "n_gold:0") == approx(1.0)
    assert H.metric(r, "perfect", "clean_case_false_alarm_rate") == approx(0.0)
    assert H.metric(r, "perfect", "errors") == approx(0)
    assert H.metric(r, "perfect", "invalid_findings") == approx(0)
    # two seeds, identical -> per_seed [1,1], std 0
    f = r["models"]["perfect"]["slices"]["all"]["finding_f1_strict"]
    assert f["per_seed"] == [approx(1.0), approx(1.0)] and f["std"] == approx(0.0)
    assert len(H.jl(perfect_run / "predictions.jsonl")) == 6 * 2


# 2. Garbage model.
def test_garbage_model_metrics(garbage_run):
    r = H.report(garbage_run)
    for m in ("parse_rate", "verdict_accuracy", "finding_recall_strict", "finding_recall_lenient",
              "finding_f1_strict", "recall_conflict_strict", "recall_insufficient_strict"):
        assert H.metric(r, "garbage", m) == approx(0.0), m
    assert H.metric(r, "garbage", "errors") == approx(0)  # raw is a string, not null
    assert H.metric(r, "garbage", "invalid_findings") == approx(0)
    assert H.metric(r, "garbage", "clean_case_false_alarm_rate") == approx(0.0)
    assert H.metric(r, "garbage", "verdict_macro_f1") == approx(0.0)
    assert H.metric(r, "garbage", "citation_existence") == approx(1.0)  # none predicted -> 1.0


def test_missing_mock_rows_give_null_raw_and_errors(tmp_path):
    rows = [H.row(CASES[H.A0], H.gold_raw(CASES[H.A0]))]  # only A0 answered
    proc, out, _, _ = H.run_eval(tmp_path, {"m": rows})
    ok(proc)
    preds = H.jl(out / "predictions.jsonl")
    assert len(preds) == 6
    miss = [p for p in preds if p["case_id"] != IDS[H.A0]]
    assert len(miss) == 5 and all(p["raw"] is None and p["error"] == "missing" for p in miss)
    r = H.report(out)
    assert H.metric(r, "m", "errors") == approx(5)           # 5 predictions with raw=null
    assert H.metric(r, "m", "parse_rate") == approx(1 / 6)   # only A0 parsed
    assert H.metric(r, "m", "verdict_accuracy") == approx(1 / 6)
    assert H.metric(r, "m", "finding_recall_strict") == approx(4 / 23)  # 4 of 23 gold found


# 3. Partial model (see helpers.py for the full hand computation).
def test_partial_all_slice_values(partial_run):
    r = H.report(partial_run)
    for k, v in H.PARTIAL_ALL.items():
        assert H.metric(r, "partial", k) == approx(v), k


@pytest.mark.parametrize("slice_", sorted(H.PARTIAL_SLICES))
def test_partial_slice_values(partial_run, slice_):
    r = H.report(partial_run)
    for k, v in H.PARTIAL_SLICES[slice_].items():
        assert H.metric(r, "partial", k, slice_) == approx(v), (slice_, k)


def test_partial_strict_vs_lenient_differ_only_by_fake_provision(partial_run):
    r = H.report(partial_run)
    s = H.metric(r, "partial", "finding_recall_strict")
    l = H.metric(r, "partial", "finding_recall_lenient")
    assert l - s == approx(1 / 23)  # exactly one pair (U1 C4) is lenient-only


def test_partial_scores_rows_counts(partial_run):
    rows = {x["case_id"]: x for x in H.jl(partial_run / "scores.jsonl")}
    assert len(rows) == 6
    for i, (p, g, ms, ml) in enumerate(H.PARTIAL_COUNTS):
        x = rows[IDS[i]]
        assert (x["pred"], x["gold"], x["matched_strict"], x["matched_lenient"]) == (p, g, ms, ml), i


# 4. Seeds.
def test_seed_mean_std_per_seed(tmp_path):
    gold_ids = [H.A0, H.D6, H.U0]
    rows = (H.perfect_rows(CASES, seed=0)
            + H.garbage_rows(CASES, seed=1)
            + [H.row(CASES[i], H.gold_raw(CASES[i]), 2) for i in gold_ids]
            + [H.row(CASES[i], "not json", 2) for i in range(6) if i not in gold_ids])
    proc, out, _, _ = H.run_eval(tmp_path, {"s": rows}, seeds=(0, 1, 2))
    ok(proc)
    r = H.report(out)
    # verdict_accuracy per seed: 6/6, 0/6, 3/6 ; recall_strict per seed: 23/23, 0, (4+0+4)/23
    va = r["models"]["s"]["slices"]["all"]["verdict_accuracy"]
    assert va["per_seed"] == [approx(1.0), approx(0.0), approx(0.5)]
    assert va["mean"] == approx(0.5)
    assert va["std"] == approx(statistics.stdev([1.0, 0.0, 0.5]))  # sample std = 0.5
    rc = r["models"]["s"]["slices"]["all"]["finding_recall_strict"]
    exp = [1.0, 0.0, 8 / 23]
    assert rc["per_seed"] == [approx(x) for x in exp]
    assert rc["mean"] == approx(statistics.mean(exp))
    assert rc["std"] == approx(statistics.stdev(exp))
    assert len(H.jl(out / "predictions.jsonl")) == 18


def test_single_seed_std_zero(partial_run):
    f = H.report(partial_run)["models"]["partial"]["slices"]["all"]["finding_f1_strict"]
    assert f["std"] == 0.0 and f["per_seed"] == [approx(40 / 47)]


# 5. Slices present (checked on the perfect run, values on partial above).
def test_slices_present(perfect_run):
    sl = H.report(perfect_run)["models"]["perfect"]["slices"]
    for k in ("all", "country:BR", "country:US", "slice:standard", "slice:combination",
              "slice:fictional_amendment", "version_label:original", "n_gold:0", "n_gold:3+"):
        assert k in sl, k



# 6. Comparisons and scorecard.
def test_comparison_perfect_vs_garbage(compare_run):
    r = H.report(compare_run)
    assert r["baseline"] == "base"
    cmp_ = r["comparisons"]["bad"]
    for m in ("finding_f1_strict", "verdict_accuracy", "finding_recall_strict"):
        assert cmp_[m]["delta"] == approx(-1.0), m
        assert cmp_[m]["ci95"] == [approx(-1.0), approx(-1.0)], m
    assert "base" not in r["comparisons"]


def _row(r, rid):
    rows = [x for x in r["scorecard"] if x["id"] == rid]
    assert len(rows) == 1, rid
    return rows[0]


def test_scorecard_garbage_fails(compare_run):
    r = H.report(compare_run)
    t1 = _row(r, "T1")
    assert t1["status"] == "FAIL" and t1["metric"] == "finding_f1_strict"
    assert t1["values"]["base"] == approx(1.0) and t1["values"]["bad"] == approx(0.0)
    assert _row(r, "T2")["status"] == "FAIL"   # delta recall -1 < 0
    assert _row(r, "T5")["status"] == "FAIL"   # macro-F1 0 not > 1
    assert _row(r, "G1")["status"] == "PASS"   # citation_existence 1.0 >= 0.99 (none predicted)
    assert {x["status"] for x in r["scorecard"]} <= {"PASS", "FAIL", "N/A"}


def test_scorecard_perfect_candidate_passes(tmp_path):
    proc, out, _, _ = H.run_eval(
        tmp_path, {"base": H.garbage_rows(CASES), "good": H.perfect_rows(CASES)}, baseline="base")
    ok(proc)
    r = H.report(out)
    c = r["comparisons"]["good"]["finding_f1_strict"]
    assert c["delta"] == approx(1.0) and c["ci95"] == [approx(1.0), approx(1.0)]
    for rid in ("T1", "T2", "T5", "G1"):
        assert _row(r, rid)["status"] == "PASS", rid


def test_scorecard_g1_fails_on_fake_citation(tmp_path):
    proc, out, _, _ = H.run_eval(
        tmp_path, {"base": H.perfect_rows(CASES), "p": H.partial_rows(CASES)}, baseline="base")
    ok(proc)
    r = H.report(out)
    assert _row(r, "G1")["values"]["p"] == approx(38 / 39)
    assert _row(r, "G1")["status"] == "FAIL"   # 0.974 < 0.99
    # partial vs perfect baseline: F1 ci upper/lower both negative -> T1 FAIL
    assert _row(r, "T1")["status"] == "FAIL"
    assert r["comparisons"]["p"]["verdict_accuracy"]["delta"] == approx(5 / 6 - 1)
    assert r["comparisons"]["p"]["finding_recall_strict"]["delta"] < 0


# 7. Resume / report regeneration.
def test_resume_and_report_regeneration(tmp_path):
    models = {"a": H.partial_rows(CASES), "b": H.perfect_rows(CASES)}
    proc, out, mf, ef = H.run_eval(tmp_path, models, seeds=(0, 1))
    ok(proc)
    pred_path = out / "predictions.jsonl"
    n1 = len(H.jl(pred_path))
    assert n1 == 2 * 6 * 2
    first = H.report(out)
    first_pred_bytes = pred_path.read_bytes()
    proc2 = H.cli("run", "--config", ef, "--models-file", mf, "--models", "a,b", "--out", out)
    ok(proc2)
    assert len(H.jl(pred_path)) == n1
    keys = [(p["model"], p["case_id"], p["seed"]) for p in H.jl(pred_path)]
    assert len(set(keys)) == len(keys)
    assert pred_path.read_bytes() == first_pred_bytes
    assert H.report(out) == first
    (out / "report.json").unlink()
    (out / "report.md").unlink()
    proc3 = H.cli("report", out)
    ok(proc3)
    assert H.report(out) == first
    assert (out / "report.md").exists()


def test_resume_after_partial_predictions(tmp_path):
    """Truncate predictions.jsonl to 5 rows: rerun fills exactly the missing ones."""
    proc, out, mf, ef = H.run_eval(tmp_path, {"a": H.perfect_rows(CASES)}, seeds=(0,))
    ok(proc)
    first = H.report(out)
    lines = (out / "predictions.jsonl").read_text().splitlines(keepends=True)
    kept = lines[:5]
    (out / "predictions.jsonl").write_text("".join(kept))
    ok(H.cli("run", "--config", ef, "--models-file", mf, "--models", "a", "--out", out))
    preds = H.jl(out / "predictions.jsonl")
    assert len(preds) == 6 and len({p["case_id"] for p in preds}) == 6
    assert H.report(out) == first


# 8. Outputs.
def test_output_files_and_keys(tmp_path):
    proc, out, mf, ef = H.run_eval(
        tmp_path, {"alpha": H.perfect_rows(CASES), "beta": H.garbage_rows(CASES)},
        baseline="alpha", env={"FTEVAL_HARDWARE": "fake-gpu-1x"})
    ok(proc)
    man = json.loads((out / "manifest.json").read_text())
    for k in ("created_utc", "fteval_version", "git_commit", "config", "config_sha256",
              "dataset_sha256", "models", "hardware"):
        assert k in man, k
    assert man["hardware"] == "fake-gpu-1x"
    assert re.fullmatch(r"[0-9a-f]{64}", man["config_sha256"])
    assert re.fullmatch(r"[0-9a-f]{64}", man["dataset_sha256"])
    assert man["dataset_sha256"] == hashlib.sha256(H.CASES_PATH.read_bytes()).hexdigest()
    assert set(man["models"]) == {"alpha", "beta"}
    assert man["models"]["alpha"]["hf_repo"] == "org/repo-alpha"
    assert man["models"]["alpha"]["revision"] == "rev-alpha"
    assert man["models"]["alpha"]["backend"] == "mock"
    assert man["config"]["seeds"] == [0]
    preds = H.jl(out / "predictions.jsonl")
    assert len(preds) == 12
    for p in preds:
        assert {"model", "case_id", "seed", "raw", "error", "usage", "latency_s"} <= set(p)
    assert {p["model"] for p in preds} == {"alpha", "beta"}
    assert {p["case_id"] for p in preds} == set(IDS)
    scores = H.jl(out / "scores.jsonl")
    assert len(scores) == 12
    for s in scores:
        assert {"model", "case_id", "seed", "pred", "gold", "matched_strict",
                "matched_lenient"} <= set(s)
    by = {(s["model"], s["case_id"]): s for s in scores}
    for i, c in enumerate(CASES):  # perfect model: every count equals the gold count
        a = by[("alpha", c["id"])]
        assert a["pred"] == a["gold"] == a["matched_strict"] == a["matched_lenient"] == H.GOLD_COUNTS[i]
        b = by[("beta", c["id"])]
        assert (b["pred"], b["gold"], b["matched_strict"], b["matched_lenient"]) == (0, H.GOLD_COUNTS[i], 0, 0)
    md = (out / "report.md").read_text()
    for needle in ("T1", "alpha", "beta", "G1"):
        assert needle in md, needle
    rep = H.report(out)
    assert set(rep) >= {"baseline", "models", "comparisons", "scorecard"}
    ids = {x["id"] for x in rep["scorecard"]}
    assert {"T1", "T2", "T3", "T5", "G1"} <= ids
    for x in rep["scorecard"]:
        assert {"id", "metric", "gate", "status", "values"} <= set(x)


def test_hardware_null_when_env_absent(tmp_path, monkeypatch):
    monkeypatch.delenv("FTEVAL_HARDWARE", raising=False)
    proc, out, _, _ = H.run_eval(tmp_path, {"a": H.perfect_rows(CASES)})
    ok(proc)
    assert json.loads((out / "manifest.json").read_text())["hardware"] is None


def test_floats_rounded_to_6_decimals(partial_run):
    r = H.report(partial_run)
    v = r["models"]["partial"]["slices"]["all"]["finding_f1_strict"]["mean"]
    assert v == round(v, 6) and v == approx(40 / 47)


# 9. Errors.
def test_unknown_model_exits_2(tmp_path):
    mf, ef = H.make_config(tmp_path, {"a": H.perfect_rows(CASES)})
    p = H.cli("run", "--config", ef, "--models-file", mf, "--models", "nope", "--out", tmp_path / "o")
    assert p.returncode == 2
    assert p.stderr.strip() and len(p.stderr.strip().splitlines()) == 1


def test_missing_dataset_exits_2(tmp_path):
    mf, ef = H.make_config(tmp_path, {"a": H.perfect_rows(CASES)},
                           eval_extra={"dataset": "does_not_exist.jsonl"})
    p = H.cli("run", "--config", ef, "--models-file", mf, "--models", "a", "--out", tmp_path / "o")
    assert p.returncode == 2
    assert p.stderr.strip()


def test_unknown_backend_exits_2(tmp_path):
    mf, ef = H.make_config(tmp_path, {"a": H.perfect_rows(CASES)},
                           model_extra={"a": {"backend": "telepathy"}})
    p = H.cli("run", "--config", ef, "--models-file", mf, "--models", "a", "--out", tmp_path / "o")
    assert p.returncode == 2


def test_missing_config_exits_2(tmp_path):
    mf, _ = H.make_config(tmp_path, {"a": H.perfect_rows(CASES)})
    p = H.cli("run", "--config", tmp_path / "nope.yaml", "--models-file", mf, "--models", "a",
              "--out", tmp_path / "o")
    assert p.returncode == 2


# serve prints the modal command.
def test_serve_prints_modal_command(tmp_path):
    mf, _ = H.make_config(tmp_path, {"a": H.perfect_rows(CASES)})
    p = H.cli("serve", "--models-file", mf, "--model", "a")
    ok(p)
    assert "modal deploy fteval/modal_app.py" in p.stdout
    assert "FTEVAL_MODEL=org/repo-a" in p.stdout.replace("'", "").replace('"', "")
    assert "rev-a" in p.stdout


# 10. White Circle.
def _wc(mode):
    return {"whitecircle": {"enabled": True,
                            "command": [sys.executable, str(H.HERE / "fake_wc.py"), mode]}}


def _partner(rep, model, name):
    p = rep["models"][model]["partner"]
    cands = [p.get(name), (p.get("whitecircle") or {}).get(name) if isinstance(p.get("whitecircle"), dict) else None]
    for v in cands:
        if isinstance(v, dict):
            v = v.get("mean")
        if isinstance(v, (int, float)):
            return v
    raise AssertionError("%s not in partner: %r" % (name, p))


@pytest.mark.parametrize("mode", ["reward", "policy", "first"])
def test_whitecircle_scores(tmp_path, mode):
    proc, out, _, _ = H.run_eval(tmp_path, {"m": H.perfect_rows(CASES)}, eval_extra=_wc(mode))
    ok(proc)
    rep = H.report(out)
    assert _partner(rep, "m", "whitecircle_policy_score") == approx(0.5)
    assert _partner(rep, "m", "whitecircle_scored") == approx(1.0)
    inp = H.jl(out / "whitecircle" / "m.input.jsonl")
    assert len(inp) == 6
    by = {r["id"]: r for r in inp}
    for c in CASES:
        r = by["%s:0" % c["id"]]
        assert r["prompt"] == c["messages"][0]["content"]
        assert r["answer"] == H.gold_raw(c)


def test_whitecircle_failure_is_recorded_not_fatal(tmp_path):
    proc, out, _, _ = H.run_eval(tmp_path, {"m": H.perfect_rows(CASES)}, eval_extra=_wc("fail"))
    ok(proc)
    rep = H.report(out)
    blob = json.dumps(rep["models"]["m"]["partner"]).lower()
    assert "error" in blob or "fail" in blob, blob
    assert "whitecircle_policy_score" not in blob or "null" in blob
    assert H.metric(rep, "m", "finding_f1_strict") == approx(1.0)  # core metrics unaffected
    assert (out / "report.md").exists()


def test_whitecircle_off_by_default(perfect_run):
    assert not (perfect_run / "whitecircle").exists()


# 11. filter / limit.
def _pred_ids(out):
    return [p["case_id"] for p in H.jl(out / "predictions.jsonl")]


def test_limit_honoured(tmp_path):
    proc, out, _, _ = H.run_eval(tmp_path, {"m": H.perfect_rows(CASES)}, eval_extra={"limit": 2})
    ok(proc)
    assert _pred_ids(out) == IDS[:2]
    assert len(H.jl(out / "scores.jsonl")) == 2


def test_filter_country_honoured(tmp_path):
    proc, out, _, _ = H.run_eval(tmp_path, {"m": H.partial_rows(CASES)},
                                 eval_extra={"filter": {"country": "US", "slice": None}})
    ok(proc)
    assert sorted(_pred_ids(out)) == sorted([IDS[H.U0], IDS[H.U1]])
    r = H.report(out)
    assert H.metric(r, "m", "finding_f1_strict") == approx(6 / 9)  # same as country:US slice



def test_filter_slice_and_limit_applied_in_order(tmp_path):
    # slice=standard -> A0, D6, U0, U1 ; limit 3 afterwards -> A0, D6, U0
    proc, out, _, _ = H.run_eval(
        tmp_path, {"m": H.perfect_rows(CASES)},
        eval_extra={"filter": {"country": None, "slice": "standard"}, "limit": 3})
    ok(proc)
    assert _pred_ids(out) == [IDS[H.A0], IDS[H.D6], IDS[H.U0]]


def test_filter_country_and_limit(tmp_path):
    proc, out, _, _ = H.run_eval(
        tmp_path, {"m": H.perfect_rows(CASES)},
        eval_extra={"filter": {"country": "BR", "slice": None}, "limit": 2})
    ok(proc)
    assert _pred_ids(out) == [IDS[H.A0], IDS[H.A7]]
