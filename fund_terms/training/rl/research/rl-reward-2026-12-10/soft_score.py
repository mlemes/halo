# SPDX-License-Identifier: Apache-2.0
"""Offline check of a partial-credit reward on the full V2 rollouts (no White Circle, no GPU).

Per (predicted, gold) pair of the same type, credit by the deepest level reached:
  L1 0.25  same type
  L2 0.50  same clause_id, or a lenient fteval match (span sim >= .5 / provisions agree)
  L3 0.75  strict fteval match (provisions agree and exist in the prompt)
  L4 1.00  strict match that is also grounded and passes the task score's per-pair checks (today's match)
Pairs are assigned greedily, best credit first. soft = 2 * sum(credit) / (predicted + gold); both empty = 1.
soft_type averages that F1 over the finding types present in gold or prediction.

Variants per answer: task (current), verdict, soft, mix = 0.3 verdict + 0.7 soft, mix_type, gated = verdict * soft.

Usage: soft_score.py extract   (gold + metadata of the pool -> gold.jsonl)
       soft_score.py score     (-> scores.jsonl)
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

RL = Path("/home/mlemes/Projects/hackathons/halo-private/fund_terms/training/rl")
sys.path.insert(0, str(RL))
import task_score as ts  # noqa: E402
from fteval.matching import match_findings, parse_answer  # noqa: E402

D = Path(__file__).resolve().parent
ROLLOUTS = D.parent / "rollouts.jsonl"
TRAIN = "/mnt/hdd1/fund-casegen/upload/fund-terms-review/sft-2026-12-06/train.jsonl"
CREDIT = (0.25, 0.5, 0.75, 1.0)


def extract():
    wanted = {json.loads(line)["case_id"] for line in open(ROLLOUTS)}
    with open(D / "gold.jsonl", "w") as out:
        for line in open(TRAIN):
            c = json.loads(line)
            if c["id"] in wanted:
                out.write(json.dumps({"case_id": c["id"], "gold": ts.case_gold(c),
                                      **{k: c.get(k) for k in ("version", "version_label", "country", "category")}},
                                     ensure_ascii=False) + "\n")


def _clause(f):
    return ts._flat(f.get("clause_id")).lower()


def pair_level(p, g, prompt, flat_prompt, known):
    if p.get("type") != g.get("type"):
        return 0
    level = 1
    try:
        m = match_findings([p], [g], prompt)
    except ts._MALFORMED:
        return level
    if (_clause(p) and _clause(p) == _clause(g)) or m["lenient"]:
        level = 2
    if m["strict"]:
        level = 3
        try:
            if ts.is_grounded(p, prompt, known) and ts._pair_ok(p, g, flat_prompt, prompt):
                level = 4
        except ts._MALFORMED:
            pass
    return level


def soft_f1(preds, golds, invalid, levels):
    """levels: {(gi, pi): level}. Returns (F1, matched levels)."""
    total = len(preds) + invalid + len(golds)
    if total == 0:
        return 1.0, []
    pairs = sorted(((-lv, gi, pi) for (gi, pi), lv in levels.items() if lv), key=lambda x: x)
    ug, up, got = set(), set(), []
    for nlv, gi, pi in pairs:
        if gi not in ug and pi not in up:
            ug.add(gi), up.add(pi), got.append(-nlv)
    return 2.0 * sum(CREDIT[lv - 1] for lv in got) / total, got


def score_answer(raw, gold, prompt, flat_prompt, known):
    try:
        overall, findings, invalid = parse_answer(raw)
    except ts._MALFORMED:
        return {"verdict": 0.0, "soft": 0.0, "soft_type": 0.0, "levels": [], "parsed": False}
    findings = [f for f in findings if isinstance(f, dict)]
    golds = [g for g in (gold.get("findings") or []) if isinstance(g, dict)]
    verdict = float(overall is not None and overall == gold.get("overall"))
    levels = {(gi, pi): pair_level(p, g, prompt, flat_prompt, known)
              for gi, g in enumerate(golds) for pi, p in enumerate(findings)}
    soft, got = soft_f1(findings, golds, invalid, levels)
    types = {f.get("type") for f in findings} | {g.get("type") for g in golds}
    per = []
    for t in types:
        gi_t = [i for i, g in enumerate(golds) if g.get("type") == t]
        pi_t = [i for i, p in enumerate(findings) if p.get("type") == t]
        sub = {(gi_t.index(a), pi_t.index(b)): lv for (a, b), lv in levels.items() if a in gi_t and b in pi_t}
        per.append(soft_f1(pi_t, gi_t, invalid, sub)[0])
    soft_type = sum(per) / len(per) if per else soft
    return {"verdict": verdict, "soft": soft, "soft_type": soft_type, "levels": got,
            "n_pred": len(findings) + invalid, "n_gold": len(golds), "parsed": True}


def score_case(args):
    line, meta = args
    r = json.loads(line)
    prompt = ts.case_prompt({"messages": r["prompt"]}) if isinstance(r["prompt"], list) else r["prompt"]
    gold = meta["gold"]
    flat_prompt = ts._flat(prompt)
    known = frozenset(ts._known_ids(gold.get("findings") or []))
    answers = []
    for raw, task in zip(r["completions"], r["task"]):
        a = score_answer(raw, gold, prompt, flat_prompt, known)
        a["task"] = task
        a["mix"] = 0.3 * a["verdict"] + 0.7 * a["soft"]
        a["mix_type"] = 0.3 * a["verdict"] + 0.7 * a["soft_type"]
        a["gated"] = a["verdict"] * a["soft"]
        answers.append(a)
    return {"case_id": r["case_id"], **{k: meta[k] for k in ("version", "version_label", "country", "category")},
            "gold_overall": gold.get("overall"), "n_gold": len(gold.get("findings") or []), "answers": answers}


def score():
    meta = {}
    for line in open(D / "gold.jsonl"):
        m = json.loads(line)
        meta[m["case_id"]] = m

    def jobs():
        for line in open(ROLLOUTS):
            cid = json.loads(line[:200].split(', "prompt"')[0] + "}")["case_id"]
            yield line, meta[cid]

    n = 0
    with Pool(10) as pool, open(D / "scores.jsonl", "w") as out:
        for row in pool.imap(score_case, jobs(), chunksize=4):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
            if n % 500 == 0:
                print(n, flush=True)
    print("done", n)


if __name__ == "__main__":
    {"extract": extract, "score": score}[sys.argv[1]]()
