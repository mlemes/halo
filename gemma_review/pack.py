import gzip, json, random, collections, itertools, statistics
from pathlib import Path

read = lambda p: json.load(open(p))
states = {k: s for i in range(2) for k, s in json.load(gzip.open(f"sampleb{i}/rollouts")).items()}
pool = read("pool.json")
ratings = list(map(json.loads, open("ratings.jsonl")))
scores = {k: v for k, v, _ in ratings}
assert len(ratings) == len(scores) and all(0 <= v <= 1 for v in scores.values())
groups = []
correct = []
wrong = []
stats = collections.Counter()
for k, group in pool.items():
    if not all(z["key"] in scores for z in group):
        continue
    eps = []
    for z in group:
        key = z["key"]
        w = scores[key]
        local = 0.55 * z["ok"] + 0.10 * len(z["hits"])
        (correct if z["ok"] else wrong).append(w)
        eps.append(
            dict(key=key, turns=states[key]["turns"], wc=w, ok=z["ok"], reward=local + 0.25 * w, base=local)
        )
    assert len(eps) == 4 and min(e["reward"] for e in eps if e["ok"]) > max(
        e["reward"] for e in eps if not e["ok"]
    )
    stats["varied"] += len(set(e["wc"] for e in eps)) > 1
    for a, b in itertools.combinations(eps, 2):
        if a["ok"] != b["ok"]:
            diff = (a["wc"] - b["wc"]) * (1 if a["ok"] else -1)
            stats["win" if diff > 0 else "loss" if diff < 0 else "tie"] += 1
    groups.append(dict(id=k, episodes=eps))
print(
    len(groups), stats, statistics.mean(correct), statistics.mean(wrong), collections.Counter(scores.values())
)
assert len(groups) >= 12 and stats["varied"] > 0
random.Random(428).shuffle(groups)
for name in ["hybrid", "control"]:
    with gzip.open(name + ".gz", "wt") as f:
        for g in groups:
            if name == "control":
                for e in g["episodes"]:
                    e["reward"] = e["base"]
            print(json.dumps(g, separators=(",", ":")), file=f)
