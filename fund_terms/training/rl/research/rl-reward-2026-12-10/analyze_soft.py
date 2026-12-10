# SPDX-License-Identifier: Apache-2.0
"""Spread and sanity report for soft_score.py variants -> soft-report.md."""
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent
V = ("task", "verdict", "soft", "soft_type", "mix", "mix_type", "gated")
rows = [json.loads(line) for line in open(D / "scores.jsonl")]
EPS = 1e-9


def spread(r, v):
    xs = [a[v] for a in r["answers"]]
    return max(xs) - min(xs)


out = ["# Partial-credit reward: spread on the full V2 rollouts", "",
       f"{len(rows)} cases, {sum(len(r['answers']) for r in rows)} answers.", ""]

# Sanity: L4 count reproduces the task score when the verdict is right.
bad = 0
for r in rows:
    for a in r["answers"]:
        if a["parsed"] and a["verdict"] == 1:
            total = a["n_pred"] + a["n_gold"]
            want = 1.0 if total == 0 else 2.0 * sum(1 for lv in a["levels"] if lv == 4) / total
            bad += abs(want - a["task"]) > 1e-6
out += [f"Sanity: answers with right verdict where 2*L4/total != task score: {bad}", ""]

out += ["| Variant | Mean | Groups with spread | Share | Spread >= 0.1 | Mean spread (if >0) |", "|---|---|---|---|---|---|"]
for v in V:
    s = [spread(r, v) for r in rows]
    pos = [x for x in s if x > EPS]
    out.append(f"| {v} | {st.mean(a[v] for r in rows for a in r['answers']):.3f} | {len(pos)} | "
               f"{len(pos) / len(rows):.0%} | {sum(x >= 0.1 for x in s)} | {st.mean(pos) if pos else 0:.3f} |")

lv = Counter(l for r in rows for a in r["answers"] for l in a["levels"])
out += ["", "Matched pairs by deepest level (L1 type, L2 clause/lenient, L3 strict fteval, L4 today's match):",
        "", "| L1 | L2 | L3 | L4 |", "|---|---|---|---|", "| " + " | ".join(str(lv[i]) for i in (1, 2, 3, 4)) + " |"]

out += ["", "Groups with spread by version (task vs mix):", "", "| Version | Cases | task | mix | mix_type |", "|---|---|---|---|---|"]
by = defaultdict(list)
for r in rows:
    by[f"{r['version']} {r['version_label']}"].append(r)
for k in sorted(by, key=lambda x: int(x.split()[0]) if x.split()[0].isdigit() else 99):
    rs = by[k]
    out.append(f"| {k} | {len(rs)} | " + " | ".join(
        f"{sum(spread(r, v) > EPS for r in rs) / len(rs):.0%}" for v in ("task", "mix", "mix_type")) + " |")

out += ["", "Groups with spread by country (task vs mix):", "", "| Country | Cases | task | mix |", "|---|---|---|---|"]
byc = defaultdict(list)
for r in rows:
    byc[r["country"]].append(r)
for k, rs in sorted(byc.items()):
    out.append(f"| {k} | {len(rs)} | " + " | ".join(f"{sum(spread(r, v) > EPS for r in rs) / len(rs):.0%}" for v in ("task", "mix")) + " |")

# Hacking check: mean mix of answers by verdict and by whether the answer predicts findings on a clean case.
clean = [a for r in rows if r["n_gold"] == 0 for a in r["answers"] if a["parsed"]]
out += ["", "Clean cases (gold has no findings): mean soft of answers with 0 findings vs >= 1 finding: "
        f"{st.mean([a['soft'] for a in clean if a['n_pred'] == 0] or [0]):.2f} vs "
        f"{st.mean([a['soft'] for a in clean if a['n_pred'] > 0] or [0]):.2f}"]
wrong = [a["mix"] for r in rows for a in r["answers"] if a["verdict"] == 0]
right = [a["mix"] for r in rows for a in r["answers"] if a["verdict"] == 1]
out += [f"Mean mix: verdict right {st.mean(right):.3f}, verdict wrong {st.mean(wrong):.3f}"]
nf = Counter(min(a.get("n_pred", 0), 6) for r in rows for a in r["answers"])
out += ["Predicted finding count (6 = 6+): " + ", ".join(f"{k}:{nf[k]}" for k in sorted(nf))]

(D / "soft-report.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
