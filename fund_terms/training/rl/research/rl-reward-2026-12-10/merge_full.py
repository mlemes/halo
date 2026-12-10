# SPDX-License-Identifier: Apache-2.0
"""Merge the full V2 rollout set (probe 500 + this run's 7,907 = the 8,407-case pool), score every answer with the task
score, and write the White Circle input (answer-only view).

Outputs in this directory:
  rollouts.jsonl  one row per case: case_id, prompt, completions, finish_reasons, task (4 task scores)
  wc-in.jsonl     answer-only view rows for score_offline_grpo.py
  summary.json    counts: cases, answers, missing pool ids, errors, task-score spread
"""
import json
import statistics as st
import sys
from pathlib import Path

RL = Path("/home/mlemes/Projects/hackathons/halo-private/fund_terms/training/rl")
sys.path.insert(0, str(RL))
import wc_views  # noqa: E402
from task_score import case_gold, case_prompt, task_score_safe  # noqa: E402

D = Path(__file__).resolve().parent
PROBE = Path("/mnt/hdd1/halo-local/rl-probe-brev-1209/out2")
TRAIN = "/mnt/hdd1/fund-casegen/upload/fund-terms-review/sft-2026-12-06/train.jsonl"
POOL = RL / "config/v2-train-ids.txt"


def read(paths):
    for f in paths:
        for line in f.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def main():
    pool = POOL.read_text().split()
    rows = {}
    for r in read(sorted(p for p in PROBE.glob("s*.jsonl") if ".errors" not in p.name)):
        rows[r["case_id"]] = r
    for r in read(sorted(p for p in (D / "out").glob("s*.jsonl") if ".errors" not in p.name)):
        rows.setdefault(r["case_id"], r)
    wanted = set(pool)
    cases = {}
    for line in open(TRAIN):
        c = json.loads(line)
        if c["id"] in wanted:
            cases[c["id"]] = c
    out, spreads, zero_groups = [], [], 0
    for cid in pool:
        r = rows.get(cid)
        if r is None:
            continue
        case = cases[cid]
        task = [task_score_safe(c, case_gold(case), case_prompt(case))[0] for c in r["completions"]]
        spreads.append(max(task) - min(task))
        zero_groups += len(set(task)) == 1
        out.append({"case_id": cid, "prompt": r["prompt"], "completions": r["completions"],
                    "finish_reasons": r.get("finish_reasons"), "task": task})
    with open(D / "rollouts.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    unscored = [{"case_id": r["case_id"], "prompt": r["prompt"],
                 "completions": [[{"role": "assistant", "content": c}] for c in r["completions"]]} for r in out]
    with open(D / "wc-in.jsonl", "w") as f:
        for r in wc_views.view_rows(unscored, "answer_only"):
            f.write(json.dumps({k: r[k] for k in ("case_id", "prompt", "completions")}, ensure_ascii=False) + "\n")
    errors = sum(1 for _ in read(sorted((D / "out").glob("*.errors.jsonl"))))
    summary = {
        "pool": len(pool), "cases": len(out), "answers": sum(len(r["completions"]) for r in out),
        "missing": [cid for cid in pool if cid not in rows], "collector_errors": errors,
        "groups_all_task_equal": zero_groups, "groups_with_task_spread": len(out) - zero_groups,
        "mean_task": st.mean(x for r in out for x in r["task"]), "mean_spread": st.mean(spreads),
    }
    (D / "summary.json").write_text(json.dumps(summary, indent=1))
    print({k: (v if k != "missing" else len(v)) for k, v in summary.items()})


if __name__ == "__main__":
    main()
