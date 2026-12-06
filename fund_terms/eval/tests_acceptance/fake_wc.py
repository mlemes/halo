"""Fake White Circle scorer: python fake_wc.py MODE --input IN --output OUT --answer_field answer"""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--answer_field", required=True)
a = ap.parse_args()
if a.mode == "fail":
    print("boom: simulated failure", file=sys.stderr)
    sys.exit(1)
if a.answer_field != "answer":
    sys.exit(3)
out = []
for line in open(a.input, encoding="utf-8"):
    r = json.loads(line)
    assert {"id", "prompt", "answer"} <= set(r), r
    if a.mode == "reward":
        out.append({"id": r["id"], "reward": 0.5})
    elif a.mode == "policy":
        out.append({"id": r["id"], "rewards": {"policy": 0.5, "other": 9.0}})
    elif a.mode == "first":
        out.append({"id": r["id"], "rewards": {"label": "ok", "a": 0.5, "b": 1.0}})
with open(a.output, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
