"""Assign every filing to train / validation / test_oot.

Run:  python3 -m casegen.splits

Steps
-----
1. family = fund_id (CNPJ for BR, CIK for US).
2. Exclude US filings over 100k estimated tokens (len(markdown)/4).
3. Merge families whose documents share a drafting template: word 5-shingle
   Jaccard >= 0.9 on the normalised markdown (lowercase letters only, digits
   removed), within a country, union-find.  A bottom-64 shingle sketch is used
   to propose candidates cheaply; every candidate is verified exactly.
4. test_oot: a family with any filing filed_on >= 2026-06-01, or a FIDC family
   with any filing >= 2026-03-05.
5. validation: about 10% of the remaining families per category, chosen
   deterministically by sha256(family_id); train: the rest.
"""

from __future__ import annotations

import collections
import hashlib
import heapq
import json
import re
import zlib

from . import common

SHINGLE_SIZE = 5
SKETCH_SIZE = 64
#: candidate pair: at least this many shared sketch buckets (of 64).
CANDIDATE_MIN_SHARED = 3
#: buckets larger than this are boilerplate and are ignored for candidates.
MAX_BUCKET = 400
JACCARD_THRESHOLD = 0.9
TEST_FROM = "2026-06-01"
FIDC_TEST_FROM = "2026-03-05"
MAX_US_TOKENS = 100_000

WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def shingle_hashes(markdown: str) -> set[int]:
    words = WORD_RE.findall(markdown.lower())
    if len(words) < SHINGLE_SIZE:
        return set()
    return {
        zlib.crc32(" ".join(words[i : i + SHINGLE_SIZE]).encode("utf-8"))
        for i in range(len(words) - SHINGLE_SIZE + 1)
    }


def sketch(hashes: set[int]) -> list[int]:
    return heapq.nsmallest(SKETCH_SIZE, hashes)


def jaccard(left: set[int], right: set[int]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    union = len(left) + len(right) - intersection
    return intersection / union if union else 0.0


class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            # deterministic: smaller id becomes the root
            if root_left > root_right:
                root_left, root_right = root_right, root_left
            self.parent[root_right] = root_left


def _candidate_pairs(sketches: dict[str, list[int]]) -> dict[tuple[str, str], int]:
    inverted: dict[int, list[str]] = collections.defaultdict(list)
    for sha, values in sketches.items():
        for value in values:
            inverted[value].append(sha)
    shared: dict[tuple[str, str], int] = collections.defaultdict(int)
    for bucket in inverted.values():
        if len(bucket) < 2 or len(bucket) > MAX_BUCKET:
            continue
        bucket = sorted(bucket)
        for i in range(len(bucket)):
            for j in range(i + 1, len(bucket)):
                shared[(bucket[i], bucket[j])] += 1
    return {pair: count for pair, count in shared.items() if count >= CANDIDATE_MIN_SHARED}


def build() -> dict:
    meta = common.load_meta()
    filings: list[dict] = []
    stats = {"excluded_us": [], "no_date": []}
    sketches: dict[str, list[int]] = {}
    for row in common.iter_filings(with_markdown=True):
        sha = row["source_sha256"]
        info = meta.get(sha, {})
        markdown = row.pop("markdown", "") or ""
        length = len(markdown)
        tokens = length // 4
        entry = {
            "source_sha256": sha,
            "country": row["country"],
            "category": row["category"],
            "document_type": row.get("document_type"),
            "fund_id": str(info.get("fund_id") or ""),
            "filed_on": info.get("filed_on"),
            "chars": length,
        }
        if row["country"] == "US" and tokens > MAX_US_TOKENS:
            stats["excluded_us"].append(
                {"source_sha256": sha, "fund_id": entry["fund_id"], "tokens": tokens}
            )
            continue
        filings.append(entry)
        if entry["fund_id"]:
            sketches[sha] = sketch(shingle_hashes(markdown))
    del row

    # --- template candidates, exactly verified -----------------------------
    by_sha = {item["source_sha256"]: item for item in filings}
    family_uf = UnionFind()
    for item in filings:
        family_uf.find(item["fund_id"] or item["source_sha256"])

    template_uf = UnionFind()
    by_country = collections.defaultdict(dict)
    for sha, values in sketches.items():
        by_country[by_sha[sha]["country"]][sha] = values

    candidates = {}
    needed = set()
    for country, country_sketches in by_country.items():
        for pair, count in _candidate_pairs(country_sketches).items():
            left, right = pair
            candidates[pair] = count
            needed.update(pair)

    exact = _reshingle_many(needed)
    verified = 0
    for (left, right), _count in sorted(candidates.items()):
        if by_sha[left]["fund_id"] and by_sha[left]["fund_id"] == by_sha[right]["fund_id"]:
            continue
        value = jaccard(exact.get(left, set()), exact.get(right, set()))
        if value >= JACCARD_THRESHOLD:
            verified += 1
            template_uf.union(left, right)
            family_uf.union(
                by_sha[left]["fund_id"] or left, by_sha[right]["fund_id"] or right
            )

    # --- merged families and template groups -------------------------------
    family_members: dict[str, list[dict]] = collections.defaultdict(list)
    for item in filings:
        root = family_uf.find(item["fund_id"] or item["source_sha256"])
        family_members[root].append(item)

    template_members: dict[str, list[str]] = collections.defaultdict(list)
    for item in filings:
        template_members[template_uf.find(item["source_sha256"])].append(item["source_sha256"])

    family_ids = {}
    for root in sorted(family_members):
        members = family_members[root]
        fund_ids = sorted({item["fund_id"] or item["source_sha256"] for item in members})
        if len(fund_ids) == 1:
            family_ids[root] = fund_ids[0]
        else:
            family_ids[root] = "fam-" + hashlib.sha256("|".join(fund_ids).encode()).hexdigest()[:12]

    template_ids = {}
    for root in sorted(template_members):
        label = f"tg-{hashlib.sha256(root.encode()).hexdigest()[:12]}"
        template_ids[root] = label

    # --- split assignment ---------------------------------------------------
    family_category = {}
    family_country = {}
    family_open_test = {}
    for root, members in family_members.items():
        categories = collections.Counter(item["category"] for item in members)
        family_category[root] = sorted(categories.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        family_country[root] = members[0]["country"]
        family_open_test[root] = any(
            (item["filed_on"] or "") >= TEST_FROM
            or (item["category"] == "FIDC" and (item["filed_on"] or "") >= FIDC_TEST_FROM)
            for item in members
        )

    family_has_no_date = {
        root: any(not item["filed_on"] for item in members)
        for root, members in family_members.items()
    }
    remaining = [
        root
        for root in family_members
        if not family_open_test[root] and not family_has_no_date[root]
    ]
    by_category = collections.defaultdict(list)
    for root in remaining:
        by_category[(family_country[root], family_category[root])].append(root)

    validation_families = set()
    for key in sorted(by_category):
        candidates = sorted(
            by_category[key], key=lambda root: hashlib.sha256(family_ids[root].encode()).hexdigest()
        )
        take = int(round(len(candidates) * 0.1))
        if len(candidates) >= 3:
            take = max(1, take)
        validation_families.update(candidates[:take])

    rows = []
    template_of_filing = {}
    for root, members in family_members.items():
        for item in members:
            template_root = template_uf.find(item["source_sha256"])
            template_of_filing[item["source_sha256"]] = template_ids[template_root]
            if family_open_test[root]:
                split = "test_oot"
            elif item["filed_on"] and root in validation_families:
                split = "validation"
            else:
                split = "train"
            review_date = common.review_date_for(item["filed_on"], split)
            if not item["filed_on"]:
                stats["no_date"].append(item["source_sha256"])
            rows.append(
                {
                    "source_sha256": item["source_sha256"],
                    "split": split,
                    "family_id": family_ids[root],
                    "template_group": template_of_filing[item["source_sha256"]],
                    "category": item["category"],
                    "country": item["country"],
                    "filed_on": item["filed_on"],
                    "review_date": review_date,
                    "ruleset_id": common.ruleset_id_for(
                        item["country"], item["category"], review_date
                    ),
                    "generator_model": common.GENERATOR_MODEL[split],
                }
            )
    rows.sort(key=lambda row: (row["country"], row["family_id"], row["source_sha256"]))

    stats.update(
        {
            "families_before_merge": sum(
                len({(item["country"], item["fund_id"]) for item in members})
                for members in family_members.values()
            ),
            "families_after_merge": len(family_members),
            "template_groups": len(template_members),
            "template_merges": verified,
        }
    )
    return {"rows": rows, "stats": stats}


def _reshingle_many(shas: set[str]) -> dict[str, set[int]]:
    """Second, targeted pass over filings.jsonl for exact Jaccard checks."""
    if not shas:
        return {}
    result = {}
    for row in common.iter_filings(with_markdown=True):
        sha = row["source_sha256"]
        if sha in shas:
            result[sha] = shingle_hashes(row["markdown"])
            if len(result) == len(shas):
                break
    return result


def _summary(rows: list[dict], stats: dict) -> str:
    cases = {"train": 12, "validation": 12, "test_oot": 15}
    table = collections.defaultdict(lambda: collections.Counter())
    for row in rows:
        table[(row["country"], row["category"])][row["split"]] += 1
    lines = [
        "# Split summary",
        "",
        "Generated by `python3 -m casegen.splits`.",
        "",
        "Rules applied:",
        "",
        "- Unit: fund family (CNPJ/CIK), merged across families when documents share",
        "  a drafting template (word 5-shingle Jaccard >= 0.9 on normalised markdown",
        "  with digits removed, union-find, within a country).",
        "- `test_oot`: any filing dated >= 2026-06-01, or a FIDC filing >= 2026-03-05.",
        "- `validation`: about 10% of the remaining families per category, by",
        "  sha256(family_id); at least one when a category has >= 3 families.",
        "- `train`: the rest. Review dates in train/validation are capped at 2026-03-04.",
        "- US filings over 100k estimated tokens (chars/4) are excluded.",
        "",
        f"- Families after template merge: **{stats['families_after_merge']}** "
        f"(before: {stats['families_before_merge']}); template groups: {stats['template_groups']}; "
        f"template merges verified: {stats['template_merges']}.",
        f"- US filings excluded for >100k estimated tokens: **{len(stats['excluded_us'])}**.",
        f"- Filings without a filing date (kept in train, review_date 2026-03-04): "
        f"**{len(stats['no_date'])}**.",
        "",
        "| Country | Category | Train filings | Train cases | Validation filings | Validation cases | Test filings | Test cases |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    totals = collections.Counter()
    for key in sorted(table):
        counts = table[key]
        country, category = key
        train = counts["train"]
        val = counts["validation"]
        test = counts["test_oot"]
        lines.append(
            f"| {country} | {category} | {train} | {train * cases['train']} | {val} | "
            f"{val * cases['validation']} | {test} | {test * cases['test_oot']} |"
        )
        totals["train"] += train
        totals["validation"] += val
        totals["test_oot"] += test
    lines.append(
        f"| **Total** | | **{totals['train']}** | **{totals['train'] * 12}** | "
        f"**{totals['validation']}** | **{totals['validation'] * 12}** | "
        f"**{totals['test_oot']}** | **{totals['test_oot'] * 15}** |"
    )
    lines += [
        "",
        "Cases are nominal: 12 per train/validation filing (versions 0-6 plus 5",
        "combinations) and 15 per test filing (12 plus 3 new-rule cases). Skipped",
        "versions and combinations reduce the assembled count.",
        "",
    ]
    if stats["excluded_us"]:
        lines += ["## Excluded US filings", "", "| source_sha256 | fund_id | est. tokens |", "|---|---|---:|"]
        for item in stats["excluded_us"]:
            lines.append(
                f"| `{item['source_sha256']}` | {item['fund_id']} | {item['tokens']:,} |"
            )
        lines.append("")
    if stats["no_date"]:
        lines += ["## Filings without a date (train, review_date 2026-03-04)", ""]
        lines += [f"- `{sha}`" for sha in stats["no_date"]]
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Assign filings to splits.")
    parser.add_argument("--inputs", help="inputs directory")
    parser.add_argument("--out", help="output directory")
    args = parser.parse_args(argv)
    if args.inputs:
        os.environ["CASEGEN_INPUTS"] = args.inputs
    if args.out:
        os.environ["CASEGEN_OUT"] = args.out

    result = build()
    common.write_jsonl(common.out_dir() / "splits.jsonl", result["rows"])
    common.write_text(
        common.out_dir() / "split_summary.md", _summary(result["rows"], result["stats"])
    )
    counts = collections.Counter(row["split"] for row in result["rows"])
    print(
        f"{len(result['rows'])} filings -> train {counts['train']}, "
        f"validation {counts['validation']}, test_oot {counts['test_oot']}"
    )
    print(
        f"families {result['stats']['families_after_merge']}, "
        f"template groups {result['stats']['template_groups']}, "
        f"excluded US {len(result['stats']['excluded_us'])}"
    )
    print(f"wrote {common.out_dir() / 'splits.jsonl'} and split_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
