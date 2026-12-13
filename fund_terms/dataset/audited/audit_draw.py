"""Select a reproducible balanced sample from eligible references."""
import argparse
import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

from audited_release import (TYPES, augment, digest, draw_groups, pick, prompt, rank,
                             read_audit, tag, valid_spans)


def quotas(country, per_verdict):
    low, extra = divmod(per_verdict, 6)
    # Offset rounding between countries. Each combination is within one of every other.
    order = ("r", "i", "ri", "rim", "rm", "im") if country == "BR" else (
        "rm", "im", "ri", "r", "i", "rim")
    if country == "US" and extra == 5:
        order = ("r", "i", "ri", "rim", "im", "rm")
    return {"a": per_verdict, "m": per_verdict,
            **{k: low + int(k in order[:extra]) for k in TYPES}}


def build_pool(source, split, audit, excluded):
    pool = defaultdict(list)
    seen = set()
    for source_id, rows in draw_groups(source, split, audit):
        if source_id in excluded:
            continue
        for row in chain(rows.values(), augment(rows)):
            key = digest(prompt(row))
            if key in seen or row["id"] in excluded or not valid_spans(row):
                continue
            seen.add(key)
            fields = ("id", "source_sha256", "version", "country")
            pool[row["country"], tag(row)].append({k: row[k] for k in fields})
    return pool


def select(pool, split, n):
    selected = []
    for country in ("BR", "US"):
        for key, count in quotas(country, n).items():
            selected.extend(pick(pool[country, key], count, 3 if split == "train" else 1))
    # Hash each exposure separately so repeated IDs do not sit next to each other.
    order = sorted(enumerate(selected), key=lambda pair: digest(f"{pair[0]}:{rank(pair[1])}"))
    return [row["id"] for _, row in order]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude", type=Path)
    args = parser.parse_args()
    blocked = set(args.exclude.read_text().splitlines()) if args.exclude else set()
    audit = read_audit(args.audit)
    draw = {}
    for split, count in (("train", 581), ("validation", 50), ("test", 50)):
        pool = build_pool(args.source, split, audit, blocked)
        draw[split] = select(pool, split, count)
    args.output.write_text(json.dumps(draw, indent=2) + "\n")
