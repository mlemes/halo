"""Replay the post-test question audit on the original combined A/B scores."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def audit(scores: Path, labels: dict[str, int]) -> dict[str, Counter]:
    counts = {name: Counter() for name in ("v6-a", "v6-b")}
    seen = {name: set() for name in counts}
    used = set()
    with scores.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            name = row["model"]
            if name not in counts or not row["gold_type_insufficient_information"]:
                continue
            key = (row["case_id"], row["seed"])
            if key in seen[name]:
                raise ValueError("duplicate case and seed")
            seen[name].add(key)
            (reference,) = (f["question"] for f in row["gold_findings"] if f["type"] == "insufficient_information")
            questions = [f["question"] for f in row["pred_findings"] if f.get("question")]
            count = counts[name]
            count["decisions"] += 1
            if questions:
                (question,) = questions
                digest = hashlib.sha256((reference + "\t" + question).encode()).hexdigest()
                used.add(digest)
                count["asked"] += 1
                count["same_fact"] += labels[digest]
                count[row["country"]] += labels[digest]
                count["both"] += labels[digest] * row["matched_type_insufficient_information"]
    if seen["v6-a"] != seen["v6-b"] or len(seen["v6-b"]) != 450 or used != set(labels):
        raise ValueError("requires the original paired test scores and complete label set")
    return counts


if __name__ == "__main__":
    decisions = json.loads(Path(__file__).with_name("question-labels.json").read_text(encoding="utf-8"))
    sys.stdout.write(json.dumps(audit(Path(sys.argv[1]), decisions), indent=2, sort_keys=True) + "\n")
