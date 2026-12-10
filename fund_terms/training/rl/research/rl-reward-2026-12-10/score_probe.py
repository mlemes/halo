# SPDX-License-Identifier: Apache-2.0
"""Probe statistics: task score per answer, White Circle unresolved-fact verdict on the answer alone, arm disagreement.

Usage: score_probe.py prepare   -> merged.jsonl, wc-in.jsonl
       (run score_offline_grpo.py on wc-in.jsonl -> wc-out.jsonl)
       score_probe.py report    -> report.json and a printed summary
"""
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

RL = Path("/home/mlemes/Projects/hackathons/halo-private/fund_terms/training/rl")
sys.path.insert(0, str(RL))
import wc_views  # noqa: E402
from task_score import case_gold, case_prompt, task_score_safe  # noqa: E402

D = Path(__file__).resolve().parent
TRAIN = "/mnt/hdd1/fund-casegen/upload/fund-terms-review/sft-2026-12-06/train.jsonl"


def rows():
    out = []
    for f in sorted((D / "out2").glob("s*.jsonl")):
        out += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return out


def prepare():
    merged = rows()
    (D / "merged.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged))
    unscored = [
        {"case_id": r["case_id"], "prompt": r["prompt"],
         "completions": [[{"role": "assistant", "content": c}] for c in r["completions"]]}
        for r in merged
    ]
    with open(D / "wc-in.jsonl", "w") as f:
        for r in wc_views.view_rows(unscored, "answer_only"):
            f.write(json.dumps({k: r[k] for k in ("case_id", "prompt", "completions")}, ensure_ascii=False) + "\n")
    print(len(merged), "groups,", sum(len(r["completions"]) for r in merged), "answers")


def report():
    cases = {}
    for line in open(TRAIN):
        c = json.loads(line)
        cases[c["id"]] = c
    merged = [json.loads(l) for l in open(D / "merged.jsonl")]
    wc = {}
    for r in map(json.loads, open(D / "wc-out.jsonl")):
        for comp, rew in zip(r["completions"], r["rewards"]):
            wc[(r["case_id"], comp[0]["content"] if isinstance(comp, list) else comp)] = rew
    stats = Counter()
    task_spread, groups = [], []
    for r in merged:
        case = cases[r["case_id"]]
        gold, prompt = case_gold(case), case_prompt(case)
        a = [task_score_safe(c, gold, prompt)[0] for c in r["completions"]]
        w = [wc.get((r["case_id"], c)) for c in r["completions"]]
        stats["answers"] += len(a)
        stats["wc_unscored"] += sum(x is None for x in w)
        stats["wc_flagged"] += sum(x == 0.0 for x in w)
        b = [x * (y if y is not None else float("nan")) for x, y in zip(a, w)]
        complete = all(y is not None for y in w)
        a_equal = len(set(a)) == 1
        b_equal = complete and len(set(b)) == 1
        differ = complete and a != b
        stats["groups"] += 1
        stats["groups_wc_complete"] += complete
        stats["groups_any_flag"] += any(y == 0.0 for y in w)
        stats["groups_arms_differ"] += differ
        stats["groups_task_equal"] += a_equal
        stats["groups_equal_both"] += a_equal and b_equal
        stats["approvable_answers"] += sum('"approvable"' in c.replace(" ", "") and '"overall":"approvable"' in c.replace(" ", "").replace("\n", "") for c in r["completions"])
        task_spread.append(max(a) - min(a))
        groups.append({"case_id": r["case_id"], "country": case.get("country") or ("BR" if "CONTEXTO" in prompt else "US"),
                       "task": a, "wc": w, "spread": max(a) - min(a), "arms_differ": differ})
    stats_out = dict(stats)
    stats_out["mean_task"] = st.mean(x for g in groups for x in g["task"])
    stats_out["mean_task_spread"] = st.mean(task_spread)
    stats_out["groups_spread_ge_0.2"] = sum(s >= 0.2 for s in task_spread)
    (D / "report.json").write_text(json.dumps({"stats": stats_out, "groups": groups}, indent=1))
    for k, v in stats_out.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    {"prepare": prepare, "report": report}[sys.argv[1]]()
