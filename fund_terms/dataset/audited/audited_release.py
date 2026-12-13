"""Replay the audited draw from pinned filings, Mistral receipts and the case manifest."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path

from audit_consensus import resolve
from audit_requests import MODELS, verify_request
from build_reference_test import HERE, candidates, document_bounds, prompt, verified_rows

# Confirm these combinations reproduce the released text before reusing their parts.
PARTS = {0: (), 7: (1, 4), 8: (1, 2), 9: (2, 5), 10: (1, 3),
         11: (1, 2, 4, 6), 102: (1, 6)}
TAGS = {"regulatory_violation": "r", "internal_inconsistency": "i",
        "insufficient_information": "m"}
TYPES = ("r", "i", "ri", "rm", "im", "rim")


def ballot_status(first, second, third):
    """Require two valid votes. Never count a failed review as clean."""
    votes = [v for v in (first, second, third) if v is not None]
    if len(votes) < 2:
        return "quarantine"
    result = resolve(*votes)
    return "quarantine" if result == "adjudicate" else result


def read_audit(path, receipts=None):
    votes = defaultdict(dict)
    for receipt in map(json.loads, path.read_text().splitlines()):
        if receipt["provider"] != "Mistral":
            raise ValueError("unexpected provider")
        h = receipt["source_sha256"]
        key = next(k for k, name in MODELS.items() if name == receipt["model"])
        if key in votes[h]:
            raise ValueError(f"duplicate vote: {h}")
        votes[h][key] = receipt.get("report")
        if receipts is not None:
            receipts[h][key] = receipt
    return {h: ballot_status(v.get("d"), v.get("f"), v.get("m")) for h, v in votes.items()}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def rank(r):
    return digest("audited-v1/" + r["id"])


def tag(row):
    findings = json.loads(row["messages"][1]["content"])["findings"]
    return "".join(TAGS[f["type"]] for f in findings) or "a"


def difference(base, target, lo, hi):
    start = len(os.path.commonprefix([base, target]))
    tail = len(os.path.commonprefix([base[start:][::-1], target[start:][::-1]]))
    end = len(base) - tail
    if not lo <= start <= end <= hi or target == base:
        raise ValueError("missing or out-of-document edit")
    return start, end, target[start:len(target) - tail]


def compose(base, changes):
    """Apply non-overlapping spans in reverse order, rejecting ambiguous insertions."""
    limit = len(base) + 1
    for start, end, text in sorted(changes, reverse=True):
        if not 0 <= start <= end < limit:
            return None
        base = base[:start] + text + base[end:]
        limit = start
    return base


def augment(rows):
    """Reuse disjoint benign rewrites. Never add new adverse findings."""
    base = prompt(rows[0])
    lo, hi = document_bounds(base, rows[0]["country"])
    singles = {v: difference(base, prompt(r), lo, hi) for v, r in rows.items()
               if v in (1, 2, 3, 4, 5, 6, 101)}
    benign = ((3,), (4,), (3, 4), (101,), (3, 101), (4, 101))
    for v, row in rows.items():
        if v in (3, 4, 7, 10, 101):
            continue
        parts = PARTS.get(v, (v,))
        if not singles.keys() >= set(parts):
            continue
        if compose(base, [singles[i] for i in parts]) != prompt(row):
            continue
        # Version 11 also contains a benign edit 4. Its deletion leaves the same defects.
        core = tuple(i for i in parts if i != 4)
        for index, extras in enumerate(((),) + benign):
            selected = core + extras
            if (set(selected) == set(parts) or not singles.keys() >= set(selected)
                    or (v == 0 and len(extras) < 2)):
                continue
            changes = [singles[i] for i in selected]
            text = compose(base, changes)
            if text is None:
                continue
            # Never apply a neutral edit to the immediate neighborhood of a defect.
            if any(max(a, c) - min(b, d) < 40 for a, b, _ in changes
                   for c, d, _ in changes if a != c):
                continue
            number = 1000 + v * 10 + index
            label = "joined_" + "_".join(str(i) for i in selected)
            messages = [dict(row["messages"][0], content=text), row["messages"][1]]
            yield dict(row, id=f'{row["source_sha256"]}-{number}', version=number,
                       version_label=label, slice="combination", messages=messages)


def draw_groups(source, split, audit):
    meta = {r["source_sha256"]: r for r in verified_rows(source / "splits.jsonl")}
    prompts = json.loads((HERE / "three-types-prompts.json").read_text())
    edits = {e["source_sha256"]: e for e in json.loads((HERE / "reference_edits.json").read_text())}
    name = "test_oot" if split == "test" else split
    eligible = (r for r in verified_rows(source / (split + ".jsonl"))
                if audit.get(r["source_sha256"]) == "accepted"
                and r["slice"] in ("standard", "combination"))
    seen = set()
    for h, group in groupby(eligible, itemgetter("source_sha256")):
        if h in seen or meta[h]["split"] != name:
            raise ValueError(f"Invalid source order or split: {h}")
        seen.add(h)
        raw = {}
        for r in group:
            r["filed_on"] = meta[h]["filed_on"]
            if (r["country"], r["fund_family_id"]) != (meta[h]["country"], meta[h]["family_id"]):
                raise ValueError("Wrong family")
            if split == "test" and min(r["filed_on"], r["review_date"]) < "2026-06-01":
                raise ValueError("Pre-cutoff test case")
            raw[r["version"]] = r
        versions = (*range(12), 101, 102)
        rows = {r["version"]: r for r in candidates(raw, edits, prompts, split=name, versions=versions)}
        yield h, rows


def valid_spans(row):
    text = prompt(row)
    lo, hi = document_bounds(text, row["country"])
    findings = json.loads(row["messages"][1]["content"])["findings"]
    for f in findings:
        if f["type"] == "insufficient_information":
            if not f["question"] or f["edit"] is not None:
                return False
        elif (not f["edit"] or not f["edit"]["current_span"]
              or f["edit"]["current_span"] not in text[lo:hi]
              or bool(f["provision_ids"]) != (f["type"] == "regulatory_violation")
              or any(pid not in text[:lo] for pid in f["provision_ids"])):
            return False
    return True


def pick(options, count, copies):
    """Cycle across distinct filings before reusing a case."""
    if count > len(options) * copies:
        raise ValueError(f"Need {count} slots from {len(options)} candidates")
    by_source = defaultdict(list)
    for r in sorted(options, key=lambda r: (r["version"] >= 1000, r["version"] != 0,
                                          r["version"] != 101, rank(r))):
        by_source[r["source_sha256"]].append(r)
    ordered = []
    for level in range(max(map(len, by_source.values()), default=0)):
        ordered.extend(sorted((g[level] for g in by_source.values() if level < len(g)),
                              key=lambda r: (r["version"] >= 1000, rank(r))))
    return (ordered * copies)[:count]


def rebuild(source, audit_file, manifest, dest):
    receipts = defaultdict(dict)
    audit = read_audit(audit_file, receipts)
    dest.mkdir(parents=True, exist_ok=True)
    for split, ids in json.loads(manifest.read_text()).items():
        keep = set(ids)
        found = {}
        prompts = set()
        if split not in ("train", "validation", "test"):
            raise ValueError("unexpected split")
        for h, rows in draw_groups(source, split, audit):
            original = prompt(rows[0])
            marker = "[DOCUMENTO]" if rows[0]["country"] == "BR" else "[DOCUMENT]"
            context = "[CONTEXTO REGULATÓRIO]" if rows[0]["country"] == "BR" else "[REGULATORY CONTEXT]"
            document = original[original.index(context):]
            if marker not in document:
                raise ValueError("missing filing")
            first_pass = [receipts[h][k].get("report") for k in ("d", "f")]
            for receipt in receipts[h].values():
                verify_request(receipt, document, first_pass)
            for row in [*rows.values(), *augment(rows)]:
                if row["id"] not in keep:
                    continue
                key = digest(prompt(row))
                if key in prompts or not valid_spans(row):
                    raise ValueError(row["id"])
                found[row["id"]] = row
                prompts.add(key)
        if not ids or max(Counter(ids).values()) > (3 if split == "train" else 1):
            raise ValueError("empty draw or excessive repeat count")
        with (dest / (split + ".jsonl")).open("x", encoding="utf-8") as file:
            for case in ids:
                print(json.dumps(found[case], ensure_ascii=False), file=file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "audit_file", "manifest", "dest"):
        parser.add_argument(name, type=Path)
    rebuild(**vars(parser.parse_args()))
