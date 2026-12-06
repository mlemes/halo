"""Shared builders for the black-box fteval acceptance tests (no fteval imports)."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASES_PATH = ROOT / "fixtures" / "cases.jsonl"

# Dataset order in fixtures/cases.jsonl (verified by check_fixtures.py):
#  0 A0  BR standard          original         gold 4 (3 conflict + 1 insuff)  not_approvable
#  1 A7  BR combination       combination_7    gold 5 (4 conflict + 1 insuff)  not_approvable
#  2 NR1 BR fictional_amend.  ...:became_inv.  gold 5 (3 conflict + 2 insuff)  not_approvable
#  3 D6  BR standard          original         gold 0                          approvable
#  4 U0  US standard          original         gold 4 (3 conflict + 1 insuff)  not_approvable
#  5 U1  US standard          viola_norma      gold 5 (4 conflict + 1 insuff)  not_approvable
A0, A7, NR1, D6, U0, U1 = range(6)
N_CASES = 6
GOLD_COUNTS = [4, 5, 5, 0, 4, 5]  # total 23 (17 conflict, 6 insufficient_information)

FAKE_PROV = "sec-99-fake"


def load_cases():
    with open(CASES_PATH, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gold_obj(case):
    return json.loads(case["messages"][1]["content"])


def gold_raw(case):
    return case["messages"][1]["content"]


def dumps(o):
    return json.dumps(o, ensure_ascii=False)


def row(case, raw, seed=None):
    return {"case_id": case["id"], "seed": seed, "raw": raw}


def perfect_rows(cases, seed=None):
    return [row(c, gold_raw(c), seed) for c in cases]


def garbage_rows(cases, seed=None):
    return [row(c, "not json", seed) for c in cases]


def mk_finding(typ, provs, span=None, repl="replacement text", question=None):
    return {
        "type": typ, "clause_id": "x-clause", "document_evidence_ids": ["x-ev"],
        "provision_ids": provs, "explanation": "because",
        "edit": ({"current_span": span, "replacement_span": repl} if typ == "conflict" else None),
        "question": question if typ != "conflict" else None,
    }


def perturbed_span(gold_span):
    """First 2 gold tokens + 8 foreign tokens: span_sim vs gold = 2/10 = 0.2 < 0.5."""
    toks = gold_span.split()[:2]
    return " ".join(toks + ["qqqa%d" % i for i in range(8)])


FALSE_SPAN = "zyxw qwerty plugh xyzzy"  # shares no token with any gold span


def partial_raws(cases):
    """Raw answers of the 'partial' model, one per case index.

    A0,A7,NR1: perfect gold.
    U0: plain JSON; gold findings C1,C2,C3 (I1 dropped) + one false conflict finding.
    U1: wrapped as '<think>..{braces}..</think>' + ```json fence; overall wrong
        (insufficient_information); C1 span perturbed (<0.5), C4 cites an extra absent
        provision id (lenient ok, strict not), C2,C3,I1 untouched.
    D6: prose + JSON, overall approvable but with one false insufficient_information finding.
    """
    raws = [gold_raw(c) for c in cases]
    g = gold_obj(cases[U0])
    f = g["findings"]
    assert [x["type"] for x in f] == ["conflict"] * 3 + ["insufficient_information"]
    false = mk_finding("conflict", ["sec-23c-3-b-5"], FALSE_SPAN)
    raws[U0] = dumps({"overall": "not_approvable", "findings": f[:3] + [false]})

    g = gold_obj(cases[U1])
    f = g["findings"]
    assert [x["type"] for x in f] == ["conflict"] * 4 + ["insufficient_information"]
    c1 = json.loads(dumps(f[0]))
    c1["edit"]["current_span"] = perturbed_span(f[0]["edit"]["current_span"])
    c4 = json.loads(dumps(f[3]))
    c4["provision_ids"] = [f[3]["provision_ids"][0], FAKE_PROV]
    ans = {"overall": "insufficient_information", "findings": [c1, f[1], f[2], c4, f[4]]}
    raws[U1] = ("<think>I consider {not json} and {\"overall\": \"approvable\"} first.</think>\n"
                "```json\n" + json.dumps(ans, ensure_ascii=False, indent=1) + "\n```\n")

    d6 = mk_finding("insufficient_information", ["cvm175-pg-art40-inc1"], question="q?")
    raws[D6] = "Final answer: " + dumps({"overall": "approvable", "findings": [d6]}) + " (end)"
    return raws


def partial_rows(cases):
    return [row(c, r) for c, r in zip(cases, partial_raws(cases))]


# ---- Hand-computed expectations for the partial model (seed-independent) -------------
# per case (pred, gold, strict, lenient):
#   A0 (4,4,4,4) A7 (5,5,5,5) NR1 (5,5,5,5)
#   U0 (4,4,3,3): I1 dropped (-1 gold match), false conflict added (+1 pred, unmatched)
#   U1 (5,5,3,4): C1 perturbed -> unmatched in both; C4 fake provision -> lenient only
#   D6 (1,0,0,0): one false finding on a clean case
PARTIAL_COUNTS = [(4, 4, 4, 4), (5, 5, 5, 5), (5, 5, 5, 5), (1, 0, 0, 0), (4, 4, 3, 3), (5, 5, 3, 4)]
# all: pred 24, gold 23, strict 20, lenient 21
#   P_s=20/24  R_s=20/23  F1_s=2*20/(24+23)=40/47 ; P_l=21/24 R_l=21/23 F1_l=42/47
# conflict strict recall: matched conflicts 3+4+3+3+2=15 of 17 ; insufficient: 1+1+2+0+1=5 of 6
# verdict: 5/6 right (U1 wrong); macro-F1 over {approvable,not_approvable,insuff}:
#   approvable F1=1 ; not_approvable TP4 FP0 FN1 -> P1 R.8 F1=8/9 ; insuff TP0 FP1 -> 0 ; macro=17/27
# citation: predicted provision ids = 8+9+9+5+7+1 = 39 (instances), 1 absent -> 38/39
# clean-case false alarm: D6 has a finding -> 1.0
PARTIAL_ALL = {
    "parse_rate": 1.0,
    "verdict_accuracy": 5 / 6,
    "verdict_macro_f1": 17 / 27,
    "finding_precision_strict": 20 / 24,
    "finding_recall_strict": 20 / 23,
    "finding_f1_strict": 40 / 47,
    "finding_precision_lenient": 21 / 24,
    "finding_recall_lenient": 21 / 23,
    "finding_f1_lenient": 42 / 47,
    "recall_conflict_strict": 15 / 17,
    "recall_insufficient_strict": 5 / 6,
    "citation_existence": 38 / 39,
    "clean_case_false_alarm_rate": 1.0,
    "invalid_findings": 0,
    "errors": 0,
}
# slices (hand-computed from the table above)
PARTIAL_SLICES = {
    # US = U0+U1: pred 9 gold 9 strict 6 -> P=R=F1=2/3 ; verdict 1/2
    "country:US": {"finding_precision_strict": 6 / 9, "finding_recall_strict": 6 / 9,
                   "finding_f1_strict": 6 / 9, "verdict_accuracy": 0.5},
    # BR = A0+A7+NR1+D6: pred 15 gold 14 strict 14 -> P=14/15 R=1 F1=28/29 ; verdict 1
    "country:BR": {"finding_precision_strict": 14 / 15, "finding_recall_strict": 1.0,
                   "finding_f1_strict": 28 / 29, "verdict_accuracy": 1.0,
                   "clean_case_false_alarm_rate": 1.0},
    # standard = A0+D6+U0+U1: pred 14 gold 13 strict 10 lenient 11 -> P=10/14 R=10/13 F1=20/27
    "slice:standard": {"finding_precision_strict": 10 / 14, "finding_recall_strict": 10 / 13,
                       "finding_f1_strict": 20 / 27, "finding_f1_lenient": 22 / 27,
                       "verdict_accuracy": 3 / 4},
    # n_gold:0 = D6 only: pred 1, strict 0 -> precision 0 ; false alarm 1
    "n_gold:0": {"finding_precision_strict": 0.0, "clean_case_false_alarm_rate": 1.0,
                 "verdict_accuracy": 1.0},
    # n_gold:3+ = all but D6: pred 23 gold 23 strict 20 -> 20/23 each ; lenient 21/23
    "n_gold:3+": {"finding_precision_strict": 20 / 23, "finding_recall_strict": 20 / 23,
                  "finding_f1_strict": 20 / 23, "finding_f1_lenient": 21 / 23,
                  "verdict_accuracy": 4 / 5},
    # version_label:original = A0+D6+U0: pred 9 gold 8 strict 7 -> P=7/9 R=7/8 F1=14/17
    "version_label:original": {"finding_precision_strict": 7 / 9, "finding_recall_strict": 7 / 8,
                               "finding_f1_strict": 14 / 17},
    # fictional_amendment = NR1 only, perfect
    "slice:fictional_amendment": {"finding_f1_strict": 1.0, "verdict_accuracy": 1.0},
}


# ---- config + CLI --------------------------------------------------------------------
def make_config(tmp, models, seeds=(0,), baseline=None, eval_extra=None, model_extra=None):
    """models: {name: list of mock rows}. Writes JSON (valid YAML) configs into tmp.

    Dataset path is given relative to the config dir; mock_predictions are bare file names
    (relative to the config dir) to exercise relative path resolution."""
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    mm = {}
    for name, rows in models.items():
        p = tmp / ("preds_%s.jsonl" % name)
        p.write_text("".join(dumps(r) + "\n" for r in rows), encoding="utf-8")
        mm[name] = {"backend": "mock", "mock_predictions": p.name,
                    "hf_repo": "org/repo-" + name, "revision": "rev-" + name,
                    "adapter_repo": None, "adapter_revision": None,
                    "served_model": "served-" + name}
        mm[name].update((model_extra or {}).get(name, {}))
    ev = {
        "dataset": os.path.relpath(CASES_PATH, tmp),
        "limit": None, "filter": {"country": None, "slice": None},
        "seeds": list(seeds),
        "sampling": {"temperature": 0.6, "top_p": 0.95, "max_tokens": 16384},
        "concurrency": 2,
        "baseline": baseline or next(iter(models)),
        "judge": {"enabled": False},
        "whitecircle": {"enabled": False, "command": ["whitehalo"]},
        "retention": {"enabled": False, "tasks": [], "command_template": None},
        "bootstrap": {"samples": 200, "seed": 1234},
    }
    ev.update(eval_extra or {})
    mf, ef = tmp / "models.yaml", tmp / "eval.yaml"
    mf.write_text(json.dumps({"models": mm}, indent=1), encoding="utf-8")
    ef.write_text(json.dumps(ev, indent=1), encoding="utf-8")
    return mf, ef


def cli(*args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, "-m", "fteval", *map(str, args)], cwd=str(ROOT),
                          capture_output=True, text=True, env=e, timeout=300)


def run_eval(tmp, models, names=None, out=None, seeds=(0,), baseline=None, eval_extra=None,
             model_extra=None, env=None):
    mf, ef = make_config(tmp, models, seeds, baseline, eval_extra, model_extra)
    out = Path(out or (Path(tmp) / "run"))
    proc = cli("run", "--config", ef, "--models-file", mf, "--models",
               ",".join(names or models), "--out", out, env=env)
    return proc, out, mf, ef


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def report(out):
    return json.loads((Path(out) / "report.json").read_text(encoding="utf-8"))


def metric(rep, model, name, slice_="all", field="mean"):
    return rep["models"][model]["slices"][slice_][name][field]
