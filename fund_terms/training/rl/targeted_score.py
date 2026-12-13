# SPDX-License-Identifier: Apache-2.0
"""Score the targeted batch with the published two policies and publish paired Halo rows."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

import audited_preflight
import audited_rl as rl
import audited_wc
import build_groups
import redesign_score
import redesign_wc
import targeted_guard as guard
import targeted_v6 as target
import visible_ids
from audited_wc import digest

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleRegion, WhiteCircleTerm, metric_key

POLICIES = redesign_wc.POLICIES


def decisions(data, key, keys):
    """Verify the raw Halo score against all returned metrics before using a cached result."""
    if data["key"] != key or len(keys) != 3 or set(data["metrics"]) != set(keys):
        raise ValueError("wrong input or missing policy metrics")
    total, *flags = (data["metrics"][k] for k in keys)
    if (
        any(v not in (0, 1) for v in (total, *flags))
        or total != any(flags)
        or type(data["score"]) not in (int, float)
        or data["score"] != 1 - sum(flags) / 2
    ):
        raise ValueError("inconsistent White Circle scores")
    return dict(zip(POLICIES, map(bool, flags), strict=True))


def pair_rewards(scores, flags):
    control, treatment = [], []
    for item, decision in zip(scores, flags, strict=True):
        a = item["reward"]
        if decision is None and a != 0:
            raise ValueError("positive score requires a policy decision")
        control.append(a)
        treatment.append(redesign_wc.policy_reward(a, decision) if decision is not None else 0.0)
    return control, treatment


def inputs(train, prior, path):
    cases, first, retained = target.load_selected(train, prior)
    prompts = [{"case_id": r["case_id"], "prompt": r["prompt"]} for r in first]
    rows = target._read_batch(path, prompts, guard.SEEDS)
    for row, old in zip(rows, first, strict=True):
        if row.get("usage", [None] * 8)[:4] != old.get("usage", [None] * 4):
            raise ValueError("frozen server usage changed")
        for k in ("completions", "completion_tokens", "finish_reasons", "seeds"):
            if row[k][:4] != old[k]:
                raise ValueError("frozen first four samples changed")
        if row["prompt_tokens"] != old["prompt_tokens"]:
            raise ValueError("prompt length changed")
    return cases, rows, retained


def deployment(path):
    (identity,) = rl._parse_jsonl(path)[0]
    ids = identity["policies"]
    if (
        identity["spec_sha256"] != digest(redesign_wc.policy_text("new_original"))
        or set(ids) != set(POLICIES)
        or not all(ids.values())
        or len(set(ids.values())) != 2
        or not identity["environment"]
        or not identity["project"]
        or identity["region"] not in ("us", "eu")
    ):
        raise ValueError("invalid deployment pin")
    term = WhiteCircleTerm(
        region=WhiteCircleRegion(identity["region"]),
        environment_id=identity["environment"],
        policies=tuple(ids[k] for k in POLICIES),
        view=View.FULL,
        name="redesign_review",
    )
    return identity, term


def requests(rows, identity):
    """One cache entry per exact deployment, packet and answer. Never infer a policy result from task scores."""
    packets = {}
    layout = []
    for row in rows:
        sampled = []
        for answer in row["completions"]:
            keys = []
            for parts in audited_wc.evidence_packets(row["prompt"][0]["content"], answer):
                key = digest([identity, parts, answer])
                packets[key] = (parts, answer)
                keys.append(key)
            if not keys and answer.strip():
                raise ValueError("unscored nonblank answer")
            sampled.append(keys)
        layout.append(sampled)
    return packets, layout


async def policy_scores(rows, identity, term, cache, *, live=False):
    packets, layout = requests(rows, identity)
    scorer = WhiteCircleScorer(term) if live else None
    keys = tuple(metric_key(term, k) for k in ("flagged", *term.policies))
    limit = asyncio.Semaphore(6)
    results = {}

    async def one(key, parts, answer):
        receipt = cache / (key + ".json")
        if receipt.exists():
            (record,) = rl._parse_jsonl(receipt)[0]
        else:
            if scorer is None:
                raise ValueError("missing receipt in offline replay")
            sample = ScoringSample(
                prompt=[{"role": "user", "content": s} for s in parts],
                completion=[{"role": "assistant", "content": answer}],
                final_answer=answer,
            )
            async with limit:
                result = await scorer.score_one(sample)
            if result.error or result.score is None:
                raise ValueError("White Circle could not score a packet")
            record = {"key": key, "metrics": result.metrics, "score": result.score}
            decisions(record, key, keys)
            rl._write_jsonl(receipt, [record])
        results[key] = decisions(record, key, keys)

    try:
        if scorer is not None:
            await scorer.verify()
        async with asyncio.TaskGroup() as tasks:
            for key, (parts, answer) in packets.items():
                tasks.create_task(one(key, parts, answer))
    finally:
        if scorer is not None:
            await scorer.aclose()
    flags = [
        [{name: any(results[key][name] for key in keys) for name in POLICIES} if keys else None for keys in sampled]
        for sampled in layout
    ]
    return flags, len(packets)


def measured_reward(score):
    """Credit a correct verdict and keep the existing evidence and finding checks intact."""
    return 0.20 + 0.80 * score["reward"] if score["correct"] else 0.0


def build(cases, rows, flags, retained, *, measured=False):
    arms = ([], [])
    contrasts = Counter(BR=0, US=0)
    changes = Counter(BR=0, US=0)
    counts = Counter()
    groups = []
    for case, row, decisions_for_case in zip(cases, rows, flags, strict=True):
        gold = json.loads(case["messages"][1]["content"])
        country = case["country"]
        answers = row["completions"]
        original = case["messages"][0]["content"]
        marked, passages = visible_ids.mark(original, country)
        if row["case_id"] != case["id"] or row["prompt"] != [{"role": "user", "content": marked}]:
            raise ValueError("prompt does not match the selected training filing")
        scores = [redesign_score.task_score(original, gold, answer, passages=passages) for answer in answers]
        if measured:
            for item in scores:
                item["reward"] = measured_reward(item)
        control, treatment = pair_rewards(scores, decisions_for_case)
        changed, contrast = guard.effect(control, treatment, [s["correct"] for s in scores], answers, direct=measured)
        contrasts[country] += int(contrast)
        changes[country] += int(changed)
        for score, decision, a, b in zip(scores, decisions_for_case, control, treatment, strict=True):
            counts.update(
                correct=int(score["correct"]),
                positive=int(a > 0),
                penalized=int(a > b),
                flagged=int(bool(decision and any(decision.values()))),
                blank=int(decision is None),
            )
            if decision:
                counts.update({key: int(value) for key, value in decision.items()})
        groups.append(
            {
                "case_id": case["id"],
                "country": country,
                "verdict": gold["overall"],
                "retained": case["id"] in retained,
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
                "flags": decisions_for_case,
                "changed": changed,
                "contrast": contrast,
            }
        )
        common = {
            "prompt": row["prompt"],
            "completions": [[{"role": "assistant", "content": answer}] for answer in answers],
        }
        for arm, rewards in zip(arms, (control, treatment), strict=True):
            arm.append({**common, "rewards": rewards})
    report = {
        "recipe": guard.RECIPE,
        "kept": len(groups),
        "group_size": 8,
        "groups": groups,
        "contrasts": dict(contrasts),
        "changed_groups": dict(changes),
        "counts": dict(counts),
        "lengths": {"cap": rl.MAX_PROMPT_TOKENS, "completion_cap": rl.MAX_COMPLETION_TOKENS},
        "unequal_reward_groups": {
            "arm_" + name: sum(len(set(r["rewards"])) > 1 for r in arm)
            for name, arm in zip(("a", "b"), arms, strict=True)
        },
    }
    return arms, report


def sampler(arms, report, model_dir):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    # Replay needs only the pinned tokenizer files. Collection and training verify all model shards.
    pins = {
        "config.json": "998f04739e8eb1b1baf12d4d71de8282cc87a7135cd952f5f80bf362cd83b538",
        "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
        "tokenizer_config.json": "807be42c50a7263653d36b2189f35db308defb9809cf968eb658a31f2a37878f",
        "chat_template.jinja": "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9",
        "generation_config.json": "a00bcc793036d804b827722558698520ead8780be41ef2ca14bcba0fb5d2a8ba",
    }
    if any(build_groups.file_sha256(Path(model_dir) / name) != sha for name, sha in pins.items()):
        raise ValueError("V6 tokenizer or model configuration differs")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    eos = resolve_eos_token_ids(
        tokenizer,
        AutoConfig.from_pretrained(model_dir, local_files_only=True),
        GenerationConfig.from_pretrained(model_dir, local_files_only=True),
    )
    orders = [
        audited_preflight.rendered_order(rows, report, spec, tokenizer, eos, group_size=8)
        for rows, spec in zip(arms, guard.configs(model_dir, "data", "runs"), strict=True)
    ]
    if orders[0] != orders[1]:
        raise ValueError("paired training order differs")
    return orders[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "prior", "rollouts", "deployment", "cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--live", action="store_true", help="populate missing receipts only")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    if not args.live and not (args.out and args.model_dir):
        parser.error("offline publication requires --out and --model-dir")
    cases, rows, retained = inputs(args.train, args.prior, args.rollouts)
    identity, term = deployment(args.deployment)
    flags, n = asyncio.run(policy_scores(rows, identity, term, args.cache, live=args.live))
    if args.live:
        print("Verified White Circle packets", n)  # noqa: T201
        return
    arms, report = build(cases, rows, flags, retained)
    (manifest,) = rl._parse_jsonl(Path(str(args.rollouts) + ".manifest.json"))[0]
    publish(arms, report, manifest, identity, n, args.model_dir, args.out)


def publish(arms, report, manifest, identity, n, model_dir, out):
    report.update(
        manifest,
        policy_sha256=identity["spec_sha256"],
        deployment_sha256=digest(identity),
        receipts=n,
        sampler_sha256=sampler(arms, report, model_dir),
        verified=True,
    )
    if build_groups.publish_arms(out, arms[0], arms[1], report, group_size=8):
        raise ValueError("publication failed")
    directory, _ = build_groups.resolve_generation(out)
    report = json.loads((directory / "report.json").read_text())
    print(json.dumps(guard.authorization(report), sort_keys=True))  # noqa: T201


if __name__ == "__main__":
    main()
