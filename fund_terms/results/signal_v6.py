# SPDX-License-Identifier: Apache-2.0
"""Reproduce the December 13 signal bound on the frozen training answers only."""

import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from audited_preflight import contrast, pilot_block
from audited_rl import DEFAULT_POOL, _manifest, _parse_jsonl, _prompts, _validate_rollout, load_pool
from audited_score import task_score

from halo.trainers.grpo.objective.advantages import compute_group_advantages

REVISION = "27560260780bf961b216a5d77dfd0e6d53f9961b"
EXPORT = "72d07e7e632d6417d57f4734e4999291b133b0c82cd32e3b04f41a9b2a61715e"
ROLLOUTS = "1b056c676a8d41cab1738775907bb2ad48ee201175791329856a3c03c03ecdef"


def possible(scores):
    """Allow every binary flag, even false positives. No API calls or training rewards are written."""
    correct = [s["correct"] for s in scores]
    rewards = [s["reward"] for s in scores]
    control = compute_group_advantages(rewards, "z_norm", 1.0)
    for mask in product((0, 0.20), repeat=4):
        penalized = [max(0, r - penalty) for r, penalty in zip(rewards, mask, strict=True)]
        treatment = compute_group_advantages(penalized, "z_norm", 1.0)
        if contrast(control, treatment, correct):
            return True
    return False


def analyze(train, path):
    rows, sha = _parse_jsonl(path)
    cases = load_pool(train, DEFAULT_POOL, 4)
    prompts = _prompts(cases)
    (manifest,) = _parse_jsonl(Path(str(path) + ".manifest.json"))[0]
    if sha != ROLLOUTS or manifest != {**_manifest(prompts, "v6-sft", REVISION, EXPORT), "rollouts_sha256": sha}:
        raise ValueError("expected the exact V6 rollout release")
    block = pilot_block(rows)
    counts = {"all": defaultdict(Counter), "pilot": defaultdict(Counter)}
    for index, (case, row, prompt) in enumerate(zip(cases, rows, prompts, strict=True)):
        answers = _validate_rollout(row, prompt, "v6-sft", REVISION)
        gold = json.loads(case["messages"][1]["content"])
        scores = [task_score(row["prompt"][0]["content"], gold, answer) for answer in answers]
        candidate = possible(scores)
        key = case["country"] + "/" + gold["overall"]
        tally = Counter(
            groups=1,
            valid=sum(s["valid"] for s in scores),
            correct=sum(s["correct"] for s in scores),
            correct_pairs=int(sum(s["correct"] for s in scores) >= 2),
            positive=sum(s["reward"] > 0 for s in scores),
            variable=int(len({s["reward"] for s in scores}) > 1),
            permissive_upper=int(candidate),
            useful_upper=int(candidate and bool(gold["findings"])),
            actions=sum(s["U"] for s in scores),
        )
        counts["all"][key].update(tally)
        if block.start <= index < block.stop:
            counts["pilot"][key].update(tally)
    return counts


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True))  # noqa: T201
