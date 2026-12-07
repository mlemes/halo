"""Fake White Circle scorer with Halo's score-offline-grpo interface: python fake_wc.py MODE --input IN --output OUT
(rows in: id, prompt, completions; rows out: the same plus rewards, one value per completion; no --answer_field)."""
import argparse, json, sys

ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--input", required=True)
ap.add_argument("--output", required=True)
a = ap.parse_args()
if a.mode == "fail":
    print("boom: simulated failure", file=sys.stderr)
    sys.exit(1)
out = []
for line in open(a.input, encoding="utf-8"):
    r = json.loads(line)
    assert {"id", "prompt", "completions"} <= set(r) and len(r["completions"]) == 1, r
    out.append({**r, "rewards": [0.5]})
with open(a.output, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
