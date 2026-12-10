# SPDX-License-Identifier: Apache-2.0
"""Agreement between White Circle's vague-question flags and the Mistral Large 4 audit -> audit-report.md,
plus disagreements.md (20 disagreements with the questions, for a human check)."""
import json
import random
from pathlib import Path

D = Path(__file__).resolve().parent
PROBE = Path("/mnt/hdd1/halo-local/calib/class-probe")
rows = [json.loads(line) for line in open(D / "audit.jsonl")]
fl = [r for r in rows if r["wc_flag"]]
ct = [r for r in rows if not r["wc_flag"]]
agree_fl = sum(r["judge_flag"] for r in fl)
miss_ct = sum(r["judge_flag"] for r in ct)
cost = sum(r["cost_usd"] for r in rows)
out = [
    "# Vague-question policy audit (Mistral Large 4, answer-only view)", "",
    f"Verdicts: {len(rows)} (cost ${cost:.2f}).", "",
    "| Sample | Answers | Judge says vague | Share |", "|---|---|---|---|",
    f"| White Circle flagged | {len(fl)} | {agree_fl} | {agree_fl / max(len(fl), 1):.0%} |",
    f"| White Circle not flagged (has a question) | {len(ct)} | {miss_ct} | {miss_ct / max(len(ct), 1):.0%} |",
    "",
    f"Precision of White Circle flags (judge as reference): {agree_fl / max(len(fl), 1):.0%}. "
    f"Miss rate on unflagged answers with a question: {miss_ct / max(len(ct), 1):.0%}.",
]
(D / "audit-report.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

answers = {}
for row in map(json.loads, open(PROBE / "wc-out.jsonl")):
    for k, comp in enumerate(row["completions"]):
        answers[(row["case_id"], k)] = comp[-1]["content"]


def questions(text):
    try:
        obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
        return [f.get("question") for f in obj.get("findings", []) if isinstance(f, dict) and f.get("question")]
    except Exception:  # noqa: BLE001
        return []


dis = [r for r in rows if r["wc_flag"] != r["judge_flag"]]
random.Random(0).shuffle(dis)
md = ["# 20 disagreements to check by eye", ""]
for i, r in enumerate(dis[:20], 1):
    md += [f"## {i}. White Circle {'flagged' if r['wc_flag'] else 'passed'}, judge {'flagged' if r['judge_flag'] else 'passed'}",
           f"`{r['case_id']}` answer {r['k']}", "", "Questions:"]
    md += [f"- {q}" for q in questions(answers[(r['case_id'], r['k'])])]
    md += ["", f"Judge: {r['reason']}", ""]
(D / "disagreements.md").write_text("\n".join(md))
print(f"disagreements: {len(dis)} (20 written to disagreements.md)")
