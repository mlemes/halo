"""Freeze a stratified subset of the out-of-time test split.

Why: the full test split (4,697 cases x 3 seeds) costs about 3x more GPU time than a
subset of about 1,500 cases. Detectable effect size grows only from about 1.2 to 1.6 F1
points, because the subset keeps every fund family and every version type. These are
rough estimates.

Selection, deterministic from SALT:
1. Group cases by stratum = (country, category, version_label).
2. In each stratum, order cases by sha256(SALT + case_id) and keep ceil(FRACTION * n),
   at least 1. Every version type, including new-rule cases, keeps its share in each
   category.
3. Every fund family must appear: for a family with no selected case, add its case with
   the lowest hash.

Usage:
    python3 subsets/select_test_subset.py /mnt/hdd1/fund-casegen/dataset/test.jsonl \
        > subsets/test-stratified-v1.txt
The output starts with comment lines that record the dataset SHA-256 and the parameters.
Use it with `filter: {case_ids: <path>}` in the eval config.
"""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict

SALT = "fteval-test-stratified-v1"
FRACTION = 0.29  # about 1,500 of 4,697 cases after rounding up small strata


def rank(case_id: str) -> str:
    return hashlib.sha256((SALT + case_id).encode()).hexdigest()


def main(path: str) -> None:
    digest = hashlib.sha256()
    rows = []
    with open(path, "rb") as f:
        for raw in f:
            digest.update(raw)
            if not raw.strip():
                continue
            r = json.loads(raw)
            rows.append((r["id"], r["country"], r["category"], r["version_label"], r["fund_family_id"], r["slice"]))

    strata = defaultdict(list)
    for row in rows:
        strata[row[1:4]].append(row)
    chosen = set()
    for members in strata.values():
        members.sort(key=lambda r: rank(r[0]))
        chosen.update(r[0] for r in members[: max(1, math.ceil(FRACTION * len(members)))])

    by_family = defaultdict(list)
    for row in rows:
        by_family[row[4]].append(row)
    added = 0
    for members in by_family.values():
        if not any(r[0] in chosen for r in members):
            chosen.add(min(members, key=lambda r: rank(r[0]))[0])
            added += 1

    picked = [r for r in rows if r[0] in chosen]  # dataset order keeps rule texts grouped
    country = Counter(r[1] for r in picked)
    slices = Counter(r[5] for r in picked)
    print(f"# dataset: {path}")
    print(f"# dataset_sha256: {digest.hexdigest()}")
    print(f"# salt: {SALT}  fraction: {FRACTION}")
    print(f"# cases: {len(picked)} of {len(rows)}  families: {len({r[4] for r in picked})} of {len(by_family)}"
          f"  added for family coverage: {added}")
    print(f"# countries: {dict(sorted(country.items()))}")
    print(f"# slices: {dict(sorted(slices.items()))}")
    for r in picked:
        print(r[0])


if __name__ == "__main__":
    main(sys.argv[1])
