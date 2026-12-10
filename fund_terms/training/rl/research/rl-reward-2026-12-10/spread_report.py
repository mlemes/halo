# SPDX-License-Identifier: Apache-2.0
"""Task-score spread and answer accuracy by country, fund type, case version and spread bucket."""
import collections, json, statistics as st
D = "/mnt/hdd1/halo-local/rl-full-brev-1210/"
meta = {}
for line in open("/mnt/hdd1/fund-casegen/upload/fund-terms-review/sft-2026-12-06/train.jsonl"):
    c = json.loads(line)
    meta[c["id"]] = (c["country"], c["category"], f"{c['version']} {c['version_label']}", json.loads(c["messages"][-1]["content"]).get("overall"))

def bucket(t):
    s = max(t) - min(t)
    if s == 0:
        return "0 all zero" if max(t) == 0 else "0 all equal >0"
    return "(0,0.25]" if s <= 0.25 else "(0.25,0.5]" if s <= 0.5 else "(0.5,1]"

agg = collections.defaultdict(lambda: collections.defaultdict(list))
for r in map(json.loads, open(D + "rollouts.jsonl")):
    co, cat, ver, gold = meta[r["case_id"]]
    verdicts = []
    for comp in r["completions"]:
        try:
            v = json.loads(comp).get("overall")
        except Exception:
            v = None
        verdicts.append(v)
    s = max(r["task"]) - min(r["task"])
    row = {"spread": s, "has_spread": s > 0, "acc": [v == gold for v in verdicts], "parsed": [v is not None for v in verdicts], "task": r["task"], "b": bucket(r["task"])}
    for key in (("country", co), ("fund", f"{co} {cat}"), ("version", ver), ("bucket", row["b"]), ("bucket×country", f"{row['b']} | {co}"), ("gold", f"{co} {gold}")):
        agg[key[0]][key[1]].append(row)

def line(name, rows):
    n = len(rows); sp = [x for x in rows if x["has_spread"]]
    acc = [a for x in rows for a in x["acc"]]; task = [t for x in rows for t in x["task"]]
    acc_sp = [a for x in sp for a in x["acc"]]; acc_ns = [a for x in rows if not x["has_spread"] for a in x["acc"]]
    return (f"| {name} | {n} | {len(sp)} ({len(sp)/n:.0%}) | {st.mean([x['spread'] for x in sp]) if sp else 0:.2f} | "
            f"{st.mean(acc):.0%} | {st.mean(acc_sp) if acc_sp else 0:.0%} | {st.mean(acc_ns) if acc_ns else 0:.0%} | {st.mean(task):.3f} |")

hdr = "| {} | groups | groups with spread | mean spread (spread groups) | verdict acc | verdict acc, spread groups | verdict acc, no-spread groups | mean task |\n|---|---|---|---|---|---|---|---|"
out = []
for dim in ("country", "fund", "gold", "version", "bucket", "bucket×country"):
    out.append(f"\n### By {dim}\n\n" + hdr.format(dim))
    keys = sorted(agg[dim], key=lambda k: (k.split()[0], -len(agg[dim][k])) if dim != "version" else int(k.split()[0]))
    out += [line(k, agg[dim][k]) for k in keys]
open(D + "spread-report.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
