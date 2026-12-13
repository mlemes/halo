# SPDX-License-Identifier: Apache-2.0
"""Screen complete eight-answer groups before selecting the paired V6 training release."""

import argparse
import asyncio
import csv
import hashlib
import json
from pathlib import Path

import audited_rl as rl
import httpx
import measured_v6
import targeted_guard as guard
import targeted_score as score
import targeted_v6 as target
import visible_ids
from audited_wc import digest
from build_groups import halo_measurer

from fund_terms.results import signal_v6

BASE = "b3460ddcfc6e3271b2ada767a10849535c5bb86bcae207b7d21b538b6c029bc2"
BASE_PROMPTS = "058220705560fbbe39f3349c3376ba1383c42aa4d74508605548519a7a6c2242"
EXTRA_PROMPTS = "e8052630644dab3534278eb006206fa6cf27c44f87c3c81a6f0270d5102ee6e5"


def prompts(cases, expected):
    rows = []
    for case in cases:
        text, _ = visible_ids.mark(case["messages"][0]["content"], case["country"])
        rows.append({"case_id": case["id"], "prompt": [{"role": "user", "content": text}]})
    if rl._jsonl_digest(rows) != expected:
        raise ValueError("screen prompts differ from the frozen training selection")
    return rows


def expanded(train):
    """Use only unused training cases. The first screen had many fewer US contrasts."""
    records, pin = rl._parse_jsonl(train)
    if pin != rl.TRAIN_SHA256:
        raise ValueError("train digest differs")
    with rl.DEFAULT_POOL.open() as stream:
        excluded = {row["case_id"] for row in csv.DictReader(stream)}
    excluded.update((rl.DEFAULT_POOL.parent / "measured_calibration_ids.txt").read_text().splitlines())
    buckets = {cell: {} for cell in target.CELLS}
    for case in records:
        key, country = case["id"], case["country"]
        if case["split"] != "train" or key in excluded:
            continue
        prompt, ref = case["messages"]
        if len(prompt["content"]) <= {"BR": 245000, "US": 100000}[country]:
            buckets[country, json.loads(ref["content"])["overall"]][key] = case

    def ranked(country, verdict):
        return sorted(
            buckets[country, verdict].values(),
            key=lambda x: hashlib.sha256(("v6-screen-1:" + x["id"]).encode()).digest(),
        )

    cases = []
    for country, count in (("BR", 32), ("US", 256)):
        pairs = [ranked(country, v)[:count] for v in ("not_approvable", "insufficient_information")]
        cases.extend(case for pair in zip(*pairs, strict=True) for case in pair)
    # Seed 42 hit the generation limit. Replace the whole group with the next
    # unused US defect case after the original 352, preserving every other slot.
    cases[176] = ranked("US", "not_approvable")[352]
    return cases, prompts(cases, EXTRA_PROMPTS)


def collect(train, model_dir, out):
    _, batch = expanded(train)
    rl._checkpoint(visible_ids.MODEL, signal_v6.REVISION, model_dir, signal_v6.EXPORT)
    with httpx.Client(base_url="http://127.0.0.1:8000/v1", timeout=600, trust_env=False) as client:
        rl.collect(
            client,
            batch,
            out,
            model=visible_ids.MODEL,
            revision=signal_v6.REVISION,
            export_sha256=signal_v6.EXPORT,
            measurer=halo_measurer(str(model_dir)),
            concurrency=32,
            seeds=guard.SEEDS,
        )


def inputs(train, base, extra):
    pool = {item["id"]: item for item in rl.load_pool(train, rl.DEFAULT_POOL, 8)}
    base_rows, pin = rl._parse_jsonl(base)
    if pin != BASE:
        raise ValueError("prior eight-answer batch changed")
    original = [pool[row["case_id"]] for row in base_rows]
    frozen = target._read_batch(base, prompts(original, BASE_PROMPTS), guard.SEEDS, pinned_digest=BASE)
    cases, batch = expanded(train)
    rows = frozen + target._read_batch(extra, batch, guard.SEEDS)
    if len({row["prompt"][0]["content"] for row in rows}) != len(rows):
        raise ValueError("duplicate screening prompt")
    return original + cases, rows


def screen(args):
    cases, rows = inputs(args.train, args.base, args.extra)
    identity, term = score.deployment(args.deployment)
    flags, packets = asyncio.run(score.policy_scores(rows, identity, term, args.cache, live=args.live))
    if args.live:
        print("Verified packets", packets)  # noqa: T201
        return
    _, full = score.build(cases, rows, flags, set(), measured=True)
    summary = {key: full[key] for key in ("counts", "contrasts", "changed_groups", "kept")}
    summary.update(
        base_sha256=BASE,
        extra_sha256=rl._jsonl_digest(rows[96:]),
        receipts=packets,
        extra_prompts_sha256=EXTRA_PROMPTS,
        flags_sha256=digest(flags),
    )
    print(json.dumps(summary, sort_keys=True), flush=True)  # noqa: T201
    selected = measured_v6.select(cases, full["groups"])
    index = {row["case_id"]: i for i, row in enumerate(rows)}
    keep = [index[c["id"]] for c in selected]
    chosen = [rows[i] for i in keep]
    contrasts = {g["case_id"] for g in full["groups"] if g["contrast"]}
    arms, report = score.build(selected, chosen, [flags[i] for i in keep], contrasts, measured=True)
    if min(report["contrasts"].values()) < measured_v6.MIN_MEASURED_PER_COUNTRY:
        raise ValueError("selected contrasts did not reproduce")
    report.update(screen=summary, selection="measured-v1", verdict_weight=0.2)
    batch = [{"case_id": r["case_id"], "prompt": r["prompt"]} for r in chosen]
    manifest = rl._manifest(batch, visible_ids.MODEL, signal_v6.REVISION, signal_v6.EXPORT, seeds=guard.SEEDS)
    manifest["rollouts_sha256"] = rl._jsonl_digest(chosen)
    score.publish(arms, report, manifest, identity, len(score.requests(chosen, identity)[0]), args.model_dir, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="score missing policy packets only")
    mode.add_argument("--collect", action="store_true", help="generate additional answers from the local SFT server")
    for key in ("base", "extra", "deployment", "cache"):
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    if not args.live and not (args.model_dir and args.out):
        parser.error("collection and offline release require --model-dir and --out")
    if args.collect:
        collect(args.train, args.model_dir, args.out)
    else:
        if not all((args.base, args.extra, args.deployment, args.cache)):
            parser.error("screening requires --base, --extra, --deployment and --cache")
        screen(args)


if __name__ == "__main__":
    main()
