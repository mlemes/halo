"""Selection logic for larger, pre-release pools. See README for input contracts."""

import collections, hashlib, random, re
from collections import Counter as C
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.optimize import milp, LinearConstraint, Bounds
from scenarios import normalize, ident


def scrub(k, text):
    def repl(m):
        return (
            m[1] + "-" + str(100000 + int(hashlib.sha256((k + m[0]).encode()).hexdigest()[:8], 16) % 900000)
        )

    return re.sub(
        r"\b([A-Z]{2,6})-\d{3,}\b",
        repl,
        re.sub(r"(?i)^\s*SIMULADO\s*[—:–-]?\s*", "", text),
    )


def select_dev(rows):
    n = len(rows)
    if not n:
        return []
    # prefer independent, multi-premise cases, maximize breadth. No score from the blind predictions is used here.
    cons = []

    def cap(fn, limit):
        for v in set(map(fn, rows)):
            mask = np.array([int(fn(x) == v) for x in rows])
            if sum(mask) > limit:
                cons.append(LinearConstraint(mask, 0, limit))

    cap(lambda x: x["family"], 1)
    cap(lambda x: x["topic"], 9)
    cap(lambda x: x["category"], 27)
    cap(lambda x: x["action"], 47)
    cap(lambda x: (normalize(x["fund_quote"])[:60], x["rule"]), 1)
    cap(lambda x: normalize(x["fund_quote"])[:60], 2)
    cap(lambda x: normalize(x["q"]), 1)
    cons.append(LinearConstraint(np.ones(n), 0, 100))
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)).fit_transform(
        [x["q"] + " " + " ".join(x["b"]) for x in rows]
    )
    for i, j in np.argwhere(np.triu((v @ v.T).toarray(), 1) > 0.63):
        z = np.zeros(n)
        z[[i, j]] = 1
        cons.append(LinearConstraint(z, 0, 1))
    w = [
        10000
        + 100 * (x["tier"] == "A")
        + 10 * (x["action"] == "ASK")
        + x["quality"]
        + random.Random(x["id"]).random()
        for x in rows
    ]
    y = milp(-np.array(w), integrality=np.ones(n), bounds=Bounds(0, 1), constraints=cons)
    assert y.success
    return [r for r, t in zip(rows, y.x) if t > 0.5]


def filter_development(d, audits):
    bad = {}
    filtered = []
    for x in d:
        k = x["id"]
        c, reason = audits.get(k, ["?", ""])
        if k in {"L009", "L111", "L143", "L249"}:
            bad[k] = "contract_not_operational"
            continue
        if c not in ["A", "B"]:
            bad[k] = "review_" + c
            continue
        if x["action"] == "ASK" and re.search(
            "confirmar no regulamento|íntegra do regulamento|obter o regulamento|texto integral|redação integral|íntegra da cláusula",
            x["why"],
            re.I,
        ):
            bad[k] = "missing_source"
            continue
        x.update(tier=c, audit=reason, why=scrub(k, x["why"]))
        filtered.append(x)
    return select_dev(filtered)


def dedup(rows, tests):
    rows.sort(key=lambda x: (-x["rating"], ident(x["i"])))
    tt = [x["request"] + " " + " ".join(x["records"]) for x in tests]
    assert len(tt) == 100
    txt = tt + [x["q"] + " " + " ".join(x["b"]) for x in rows]
    a = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), dtype=np.float32).fit_transform(txt)
    # Collapse identifiers and quantities so trivial substitutions also match.
    z = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), dtype=np.float32).fit_transform(
        [re.sub(r"\b\w*\d\w*\b", " ", normalize(t)) for t in txt]
    )
    seen = set(normalize(x["request"]) for x in tests)
    keep = list(range(100))
    reasons = C()
    for start in range(100, len(txt), 200):
        sims = (a[start : start + 200] @ a.T).toarray()
        masks = (z[start : start + 200] @ z.T).toarray()
        for j, (sim, mask_) in enumerate(zip(sims, masks)):
            idx = start + j
            req = normalize(rows[idx - 100]["q"])
            if max(sim[:100]) >= 0.55 or max(mask_[:100]) >= 0.57:
                reasons["dev_similar"] += 1
                continue
            if req in seen or np.max(sim[keep]) >= 0.63 or np.max(mask_[keep]) >= 0.64:
                reasons["similar"] += 1
                continue
            seen.add(req)
            keep.append(idx)
    out = [rows[k - 100] for k in keep[100:]]
    print("dedup", reasons, len(out), C(x["a"] for x in out), flush=True)
    return out


def split(rows, pilot):
    eligible = [x for x in rows if x["fam"] not in pilot]
    fams = sorted(set(x["fam"] for x in eligible))
    rng = random.Random(428)
    total = C((k, x[k]) for x in rows for k in ["category", "a", "topic"])
    best = 999
    for _ in range(600):
        chosen = set(rng.sample(fams, max(1, round(0.22 * len(fams) * len(rows) / len(eligible)))))
        group = [x for x in eligible if x["fam"] in chosen]
        sub = C((k, x[k]) for x in group for k in ["category", "a", "topic"])
        score = (
            sum(
                (sub[k] - 0.22 * v) ** 2 / v * dict(a=6, category=1, topic=0.25)[k[0]]
                for k, v in total.items()
            )
            + abs(len(group) - 0.22 * len(rows)) * 0.2
        )
        if score < best:
            best = score
            hold = chosen
    for x in rows:
        x["split"] = "rl" if x["fam"] in hold else "sft"


def balanced(rows):
    # Input order follows the release's family split. Keep the same deterministic shuffle.
    rng = random.Random(471)
    rng.shuffle(rows)
    labels = ["PROCEED", "ASK", "INTERVENE"]
    for x in rows:
        x["id"] = ident("release1" + x["i"])[:14]
    sft = [x for x in rows if x["split"] == "sft"]
    groups = {l: [x for x in sft if x["a"] == l] for l in labels}
    n = min(map(len, groups.values()))
    for g in groups.values():
        counts = C()
        for x in g:
            x["priority"] = counts[x["fam"], x["topic"]]
            counts[x["fam"], x["topic"]] += 1
        g.sort(key=lambda x: (x.pop("priority"), -x["rating"]))
    # Select equal counts within each regulatory topic and fund category.
    bins = collections.defaultdict(lambda: {l: [] for l in labels})
    for l, g in groups.items():
        for x in g:
            bins[x["topic"], x["category"]][l].append(x["id"])
    units = []
    for key, h in bins.items():
        for j in range(min(map(len, h.values()))):
            units.append((key, j, [h[l][j] for l in labels]))
    rng.shuffle(units)
    units.sort(key=lambda u: u[1])

    chosen = {i for _, _, ids in units for i in ids}
    return [x for x in rows if x["id"] in chosen]


def cell(x):
    return (x["topic"], x["category"])


def wave(x):
    return 0 if x.get("split") == "rl" else 1 if int(x["i"][1:5]) < 4000 else 2


def bins(rows, key=cell):
    g = collections.defaultdict(C)
    for x in rows:
        g[key(x)][x["a"]] += 1
    return g


def cap(rows, key=cell):
    return sum(min(h[l] for l in labels) for h in bins(rows, key).values()) * 3


labels = ["ASK", "PROCEED", "INTERVENE"]


def clean(new, tests, master, pilot):
    old = [x for x in master if x["split"] == "rl"]
    tt = [x["request"] + " " + " ".join(x["records"]) for x in tests]
    seen = {normalize(x["request"]) for x in tests}
    tt += [x["q"] + " " + " ".join(x["b"]) for x in master if x["split"] == "sft"]
    seen.update(normalize(x["q"]) for x in master if x["split"] == "sft")
    rows = sorted(old + new, key=lambda x: (x.get("id") not in pilot, -x["rating"], ident(x["i"])))
    txt = tt + [x["q"] + " " + " ".join(x["b"]) for x in rows]
    a = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), dtype=np.float32).fit_transform(txt)
    z = TfidfVectorizer(ngram_range=(1, 2), dtype=np.float32).fit_transform(
        [re.sub(r"\b\w*\d\w*\b", " ", normalize(t)) for t in txt]
    )
    kept = []
    reasons = C()
    for start in range(len(tt), len(txt), 200):
        sims = (a[start : start + 200] @ a.T).toarray()
        ms = (z[start : start + 200] @ z.T).toarray()
        for j, (s, m) in enumerate(zip(sims, ms)):
            k = start + j
            x = rows[k - len(tt)]
            q = normalize(x["q"])
            if q in seen or s[: len(tt)].max() >= 0.55 or m[: len(tt)].max() >= 0.57:
                reasons["sft_or_dev"] += 1
                continue
            if kept and (s[kept].max() >= 0.63 or m[kept].max() >= 0.64):
                reasons["internal"] += 1
                continue
            seen.add(q)
            kept.append(k)
    out = [rows[k - len(tt)] for k in kept if rows[k - len(tt)].get("id") not in pilot]
    print("dedup", reasons, "remaining", len(out), "cap", cap(out))
    return out


def select_rl(rows):
    cons = []
    lo = []
    hi = []

    def add(coeff, l=0, h=0):
        cons.append(coeff)
        lo.append(l)
        hi.append(h)

    for key in [cell, wave]:
        for t in sorted(set(map(key, rows))):
            for l in labels[1:]:
                add([(int(x["a"] == l) - int(x["a"] == "ASK")) * int(key(x) == t) for x in rows])
    for k in sorted(set(x["fam"] for x in rows)):
        add([int(x["fam"] == k) for x in rows], 0, 36)
    for k in sorted(set(x["topic"] for x in rows)):
        add([int(x["topic"] == k) for x in rows], 0, 45)
    rng = random.Random(12)
    res = milp(
        c=[-10000 - x["rating"] - rng.random() for x in rows],
        integrality=1,
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.array(cons), lo, hi),
        options={"time_limit": 15},
    )
    assert res.x is not None
    out = [x for v, x in zip(res.x, rows) if v > 0.5]
    rng.shuffle(out)
    assert len(out) == cap(out) == cap(out, wave)
    print(
        "selected",
        len(out),
        C(x["a"] for x in out),
        C(wave(x) for x in out),
        len(bins(out)),
        len({x["fam"] for x in out}),
        C(x["category"] for x in out),
    )
    return out
