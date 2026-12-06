"""Rebuild the test fixtures from the generated test split.

The six cases are real filings, whose redistribution rights are still pending, so they stay
out of git. Usage:
    python3 fixtures/make_fixtures.py /mnt/hdd1/fund-casegen/dataset/test.jsonl
It writes fixtures/cases.jsonl (one BR original, combination, fictional amendment and clean
case, plus two US cases) and fixtures/gold_predictions.jsonl (mock answers equal to gold).
"""
import json
import sys
from pathlib import Path

WANT = {("BR", "standard", "original"): 1, ("BR", "combination", None): 1,
        ("BR", "fictional_amendment", None): 1, ("US", "standard", None): 2, ("BR", "empty", None): 1}


def main(src: str) -> None:
    out = Path(__file__).parent
    got, seen = [], {}
    with open(src, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gold = json.loads(r["messages"][1]["content"])
            keys = [("BR", "empty", None)] if not gold["findings"] and r["country"] == "BR" else []
            keys += [(r["country"], r["slice"], r["version_label"]), (r["country"], r["slice"], None)]
            for k in keys:
                if k in WANT and seen.get(k, 0) < WANT[k]:
                    seen[k] = seen.get(k, 0) + 1
                    got.append(r)
                    break
            if len(got) == sum(WANT.values()):
                break
    with open(out / "cases.jsonl", "w", encoding="utf-8") as f:
        for r in got:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "gold_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in got:
            f.write(json.dumps({"case_id": r["id"], "seed": None, "raw": r["messages"][1]["content"]}, ensure_ascii=False) + "\n")
    print(f"wrote {len(got)} cases")


if __name__ == "__main__":
    main(sys.argv[1])
