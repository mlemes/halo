# SPDX-License-Identifier: Apache-2.0
"""Score answers with one White Circle reward term listing several policies, and keep each policy's flag.

Halo's offline scorer (scripts/before_training/score_offline_grpo.py) writes only the combined reward. This script
builds the same scorer from the same YAML term, calls score_one per answer, and writes the per-policy metrics, so arm B
can weight policies and apply them only where they are applicable.

Usage: wc_policy_flags.py CONFIG --input wc-in.jsonl --ids ids.txt --output flags.jsonl [--limit N] [--concurrency 8]
Rows are resumed by (case_id, k): answers already in --output are skipped.
Use --rollouts instead of --input to build and optionally save the answer-only White Circle view.
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

RL_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RL_DIR))

import build_groups  # noqa: E402
import wc_views  # noqa: E402

from halo.rewards.composer import build_scorer
from halo.rewards.samples import ScoringSample
from halo.rewards.graders.verifiable import RLVR_REWARD_SOURCES
from halo.rewards.terms import parse_reward_terms, read_context_files


def answer_only_rows(rollouts) -> list[dict]:
    """Rollouts as the answer-only White Circle view."""
    return wc_views.view_rows(build_groups.to_unscored_rows(rollouts), "answer_only")


def completed_answers(path) -> set[tuple[str, int]]:
    """Answer keys with a successful recorded score; errors remain eligible for retry."""
    return {(row["case_id"], row["k"]) for row in map(json.loads, open(path)) if not row.get("error")}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--input")
    source.add_argument("--rollouts")
    ap.add_argument("--write-input", help="save the answer-only view built from --rollouts")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=0, help="score at most N answers (cost test)")
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    config = yaml.safe_load(Path(a.config).read_text())
    (term,) = parse_reward_terms(read_context_files(config["rewards"]), RLVR_REWARD_SOURCES)
    scorer = build_scorer(term)
    wanted = set(Path(a.ids).read_text().split())
    out_path = Path(a.output)
    done = set()
    if out_path.exists():
        done = completed_answers(out_path)
    jobs = []
    if a.rollouts:
        rows = answer_only_rows(a.rollouts)
        if a.write_input:
            with open(a.write_input, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    elif a.write_input:
        ap.error("--write-input requires --rollouts")
    else:
        rows = map(json.loads, open(a.input))
    for row in rows:
        if row["case_id"] not in wanted:
            continue
        for k, completion in enumerate(row["completions"]):
            if (row["case_id"], k) not in done:
                jobs.append((row["case_id"], k, row["prompt"], completion))
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{len(jobs)} answers to score ({len(done)} already done)", flush=True)
    sem = asyncio.Semaphore(a.concurrency)
    out = open(out_path, "a", encoding="utf-8")
    n = 0

    async def one(cid, k, prompt, completion):
        nonlocal n
        async with sem:
            res = await scorer.score_one(ScoringSample(prompt=prompt, completion=completion))
        out.write(json.dumps({"case_id": cid, "k": k, "score": res.score, "metrics": res.metrics,
                              "detail": res.detail, "error": res.error}, ensure_ascii=False) + "\n")
        out.flush()
        n += 1
        if n % 500 == 0:
            print(n, flush=True)

    try:
        await asyncio.gather(*(one(*j) for j in jobs))
    finally:
        out.close()
        await scorer.aclose()
    print(f"done: {n} answers scored", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
