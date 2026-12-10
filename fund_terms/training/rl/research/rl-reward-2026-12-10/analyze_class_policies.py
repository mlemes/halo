# SPDX-License-Identifier: Apache-2.0
"""Decode the 4-term class-policy rewards (weights 1, 2, 4, 8) and measure how much arm B would differ from arm A."""

import collections
import glob
import json
import statistics

C = "/mnt/hdd1/halo-local/calib/class-probe/"
P = "/mnt/hdd1/halo-local/rl-probe-brev-1209/"
NAMES = ["rule", "internal", "missdoc", "vague"]

task = {g["case_id"]: g["task"] for g in json.load(open(P + "report.json"))["groups"]}
version = {}
for f in glob.glob(P + "shard-cases/*.jsonl"):
    for line in open(f):
        c = json.loads(line)
        version[c["id"]] = f"{c['version']} {c['version_label']}"


def adv(xs):
    m = statistics.mean(xs)
    s = statistics.pstdev(xs)
    return [0.0] * len(xs) if s < 1e-9 else [(x - m) / s for x in xs]


flag = collections.Counter()
by_version = collections.defaultdict(collections.Counter)
varies = collections.Counter()
answers = invalid = differ = any_flag_groups = 0
examples = collections.defaultdict(list)
merged = {r["case_id"]: r for r in map(json.loads, open(P + "merged.jsonl"))}
for row in map(json.loads, open(C + "wc-out.jsonl")):
    cid = row["case_id"]
    t = task[cid]
    masks = []
    for k, r in enumerate(row["rewards"]):
        answers += 1
        if r is None or r != r:
            invalid += 1
            masks.append(None)
            continue
        passed = int(round(r))
        flagged = [n for i, n in enumerate(NAMES) if not passed >> i & 1]
        masks.append(flagged)
        for n in flagged:
            flag[n] += 1
            by_version[version[cid]][n] += 1
            if len(examples[n]) < 3:
                examples[n].append((cid, k))
        by_version[version[cid]]["answers"] += 1
    if any(m is None for m in masks):
        continue
    for n in NAMES:
        hits = sum(n in m for m in masks)
        if 0 < hits < 4:
            varies[n] += 1
    if any(masks):
        any_flag_groups += 1
    b = [ti * (1 - len(m) / 4) for ti, m in zip(t, masks)]
    if any(abs(x - y) > 1e-9 for x, y in zip(adv(t), adv(b))):
        differ += 1

print(f"answers {answers} invalid {invalid}")
for n in NAMES:
    print(f"{n:9s} flagged {flag[n]:4d} ({flag[n] / answers:.1%})  groups where it varies {varies[n]}")
print(f"groups with any flag {any_flag_groups} / 500; groups where arm A and B advantages differ {differ}")
print("flags per version:")
for v in sorted(by_version, key=lambda s: int(s.split()[0])):
    c = by_version[v]
    print(f"  {v:28s} n={c['answers']:4d} " + " ".join(f"{n}={c[n]}" for n in NAMES))
json.dump({n: [[cid, k, merged[cid]["completions"][k][:1500]] for cid, k in examples[n]] for n in NAMES},
          open(C + "examples.json", "w"), ensure_ascii=False, indent=1)
