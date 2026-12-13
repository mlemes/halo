"""Build the unweighted 300-row reference benchmark from the frozen release."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from reference_labels import paired_answer
from split_findings import convert

HERE = Path(__file__).parent
HASHES = {
    "train.jsonl": "79e7dab16a2a8ca451a950136c5c6644dd75c4fa9a23b5a73e9926511e0cabc9",
    "validation.jsonl": "4ceda438958d7eab9d67fb4db26532a7471e2b60ae0b6250b66ab404af7f1b42",
    "test.jsonl": "6d6c45cd879c36adba20802db191530c1448dbce3567fedb0357e10a408bc216",
    "splits.jsonl": "35ab6e36c246ee84679fbc0b928af8046f8593bda91d6da32fce9b6261dec39a",
}
# 101 is a benign paraphrase. 102 joins the regulatory and missing-fact edits.
QUOTAS = {
    "BR": {0: 50, 1: 9, 2: 9, 8: 8, 9: 8, 11: 8, 102: 8, 5: 25, 6: 25},
    "US": {0: 38, 101: 12, 1: 8, 2: 8, 8: 8, 9: 9, 11: 8, 102: 9, 5: 25, 6: 25},
}


def verified_rows(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            yield json.loads(line)
    if digest.hexdigest() != HASHES[path.name]:
        raise ValueError(f"Unexpected input hash for {path}")


def load_groups(source):
    meta = {r["source_sha256"]: r for r in verified_rows(source / "splits.jsonl")}
    reserved = [r for r in meta.values() if r["split"] != "test_oot"]
    families = {(r["country"], r["family_id"]) for r in reserved}
    templates = {r["template_group"] for r in reserved}
    groups = defaultdict(dict)
    for row in verified_rows(source / "test.jsonl"):
        sha = row["source_sha256"]
        info = meta[sha]
        if (min(info["filed_on"], row["review_date"]) < "2026-06-01"
                or row["slice"] not in {"standard", "combination"}):
            continue
        family = row["country"], row["fund_family_id"]
        if (info["split"] != "test_oot" or row["split"] != "test_oot"
                or family != (info["country"], info["family_id"])
                or family in families or info["template_group"] in templates):
            raise ValueError(f"Invalid holdout for {sha}")
        row["filed_on"] = info["filed_on"]
        groups[sha][row["version"]] = row
    return groups


def prompt(row):
    return row["messages"][0]["content"]


def document_bounds(text, country):
    start, end = (("[DOCUMENT]\n", "\n\nReview date:") if country == "US"
                  else ("[DOCUMENTO]\n", "\n\nData de revisão:"))
    return text.index(start) + len(start), text.rindex(end)


def combine(group):
    """Recover single edits from the release and verify the known four-edit join."""
    base = prompt(group[0])
    lo, hi = document_bounds(base, group[0]["country"])
    edits = []
    for version in (1, 2, 4, 6):
        target = prompt(group[version])
        start = len(os.path.commonprefix([base, target]))
        tail = len(os.path.commonprefix([base[start:][::-1], target[start:][::-1]]))
        end = len(base) - tail
        if not lo <= start <= end <= hi:
            raise ValueError("Edit outside document")
        edits.append((start, end, target[start:len(target) - tail], version))
    full = pair = base
    for start, end, replacement, version in sorted(edits, reverse=True):
        if end > hi:
            raise ValueError("Overlapping edits")
        hi = start
        full = full[:start] + replacement + full[end:]
        if version in (1, 6):
            pair = pair[:start] + replacement + pair[end:]
    if full != prompt(group[11]):
        raise ValueError("Could not reproduce combination 11")
    return pair


def candidates(group, edits, prompts, *, split="test_oot", versions=None):
    original = group[0]
    country = original["country"]
    sha = original["source_sha256"]
    answers = {v: paired_answer(original, row, split) for v, row in group.items()}
    for version in QUOTAS[country] if versions is None else versions:
        if version == 101:
            if sha not in edits:
                continue
            edit = edits[sha]
            lo, hi = document_bounds(prompt(original), country)
            doc = prompt(original)[lo:hi]
            if doc.count(edit["before"]) != 1 or edit["before"] == edit["after"]:
                raise ValueError(f"Unusable rewrite for {sha}")
            text = prompt(original)[:lo] + doc.replace(edit["before"], edit["after"]) + prompt(original)[hi:]
            answer = answers[0]
            label = "reference_rewrite"
        elif version == 102:
            if 11 not in group:
                continue
            text = combine(group)
            findings = answers[1]["findings"] + answers[6]["findings"]
            if (any(f not in answers[11]["findings"] for f in findings)
                    or findings[0]["clause_id"] == findings[1]["clause_id"]):
                continue
            answer = {"overall": "not_approvable", "findings": findings}
            label = "regulatory_and_missing_fact"
        elif version in group:
            answer = answers[version]
            text = prompt(group[version])
        else:
            continue
        if any(f["type"] == "internal_inconsistency" and f["provision_ids"]
               for f in answer["findings"]):
            continue
        raw = group.get(version, original)
        messages = [dict(raw["messages"][0], content=text), raw["messages"][1]]
        row = convert(dict(raw, messages=messages), prompts)
        if version in (101, 102):
            row.update(id=f"{sha}-{version}", version=version, version_label=label,
                       slice="standard" if version == 101 else "combination")
        row["messages"][1]["content"] = json.dumps(answer, ensure_ascii=False)
        yield row


def rank(row):
    return hashlib.sha256(("reference-v1/" + row["id"]).encode()).digest()


def select(groups):
    prompts = json.loads((HERE / "three-types-prompts.json").read_text())
    edits = {e["source_sha256"]: e for e in json.loads((HERE / "reference_edits.json").read_text())}
    pool = defaultdict(list)
    for group in groups.values():
        for row in candidates(group, edits, prompts):
            pool[row["country"], row["version"]].append(row)

    selected = []
    seen = set()
    for country, quotas in QUOTAS.items():
        parents = set()
        counts = Counter()
        families = Counter()
        for version, quota in quotas.items():
            options = [r for r in pool[country, version] if not version or r["source_sha256"] in parents]
            for _ in range(quota):
                if not options:
                    raise ValueError(f"Too few eligible rows for {country} version {version}")
                row = min(options, key=lambda r: (
                    counts[r["source_sha256"]], families[r["fund_family_id"]], rank(r)))
                options.remove(row)
                if prompt(row) in seen:
                    raise ValueError("Duplicate prompt")
                seen.add(prompt(row))
                selected.append(row)
                parents.add(row["source_sha256"])
                counts[row["source_sha256"]] += 1
                families[row["fund_family_id"]] += 1
    return sorted(selected, key=rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with test.jsonl and splits.jsonl")
    parser.add_argument("output", type=Path, help="Separate evaluation directory")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Keep the original dataset intact")
    rows = select(load_groups(args.source))
    totals = Counter((r["country"], json.loads(r["messages"][1]["content"])["overall"]) for r in rows)
    if len(totals) != 6 or set(totals.values()) != {50}:
        raise ValueError(f"Wrong verdict distribution {totals}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "test.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    print(totals)


if __name__ == "__main__":
    main()
