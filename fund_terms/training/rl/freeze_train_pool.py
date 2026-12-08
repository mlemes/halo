# SPDX-License-Identifier: Apache-2.0
"""Rebuild the shared V2 rollout prompt order from the pinned training split."""

import argparse
import hashlib
import itertools
import json
import multiprocessing
import random
from pathlib import Path

from collect_rollouts import STRATA, file_sha256, stratum
from task_score import case_gold, case_prompt, task_score

TRAIN_SHA256 = "79e7dab16a2a8ca451a950136c5c6644dd75c4fa9a23b5a73e9926511e0cabc9"
SEED = 1234


def inspect_case(line):
    case = json.loads(line)
    if case["split"] != "train":
        raise ValueError(f"unexpected split for {case['id']}")
    gold = case_gold(case)
    score = task_score(json.dumps(gold, ensure_ascii=False), gold, case_prompt(case))
    return case["id"], stratum(case), score == 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_jsonl", type=Path)
    parser.add_argument("out", type=Path, help="new UTF-8 file containing one case ID per line")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if file_sha256(args.train_jsonl) != TRAIN_SHA256:
        parser.error("expected the original train.jsonl at the pinned dataset revision")
    strata = {name: [] for name in STRATA}
    held = 0
    with args.train_jsonl.open("rb") as src, multiprocessing.Pool(args.workers) as pool:
        for case_id, name, eligible in pool.imap(inspect_case, src, chunksize=4):
            if eligible:
                strata[name].append(case_id)
            else:
                held += 1
    rng = random.Random(SEED)
    for group in strata.values():
        rng.shuffle(group)
    ordered = [case_id for row in itertools.zip_longest(*strata.values()) for case_id in row if case_id is not None]
    if len(set(ordered)) != len(ordered):
        raise ValueError("duplicate training case IDs")
    data = "".join(case_id + "\n" for case_id in ordered).encode("utf-8")
    with args.out.open("xb") as dest:
        dest.write(data)
    print(  # noqa: T201
        json.dumps(
            {
                "eligible": len(ordered),
                "held": held,
                "strata": {k: len(v) for k, v in strata.items()},
                "sha256": hashlib.sha256(data).hexdigest(),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
