import json, gzip, math, statistics, collections


def read(tag):
    return list(map(json.loads, gzip.open(tag + ".gz")))


x, y = map(read, ["hybrid", "control"])
assert len(x) == len(y) == 44
assert len(set(e["key"] for g in x for e in g["episodes"])) == 176
assert {e["key"] for g in x for e in g["episodes"]} == {l.split()[0] for l in open("sent")}
assert sum(int(l.split()[1]) for l in open("sent")) == 1764
changes = flips = 0
for a, b in zip(x, y):
    assert a["id"] == b["id"]
    for u, v in zip(a["episodes"], b["episodes"]):
        assert u["turns"] == v["turns"] and u["key"] == v["key"]
        assert abs(u["reward"] - v["reward"] - 0.25 * u["wc"]) < 1e-6
        assert len(u["turns"]) >= 5 and all(
            0 < t["loss_start"] < len(t["input_ids"]) <= 6144 for t in u["turns"]
        )

    def norm(g):
        s = [e["reward"] for e in g["episodes"]]
        return [(z - statistics.mean(s)) / (statistics.stdev(s) + 0.0001) for z in s]

    diffs = list(zip(norm(a), norm(b)))
    changes += int(any(abs(l - r) > 0.001 for l, r in diffs))
    flips += sum(l * r < 0 for l, r in diffs)
print("44 complete groups, differences in normalized advantages", changes, "sign changes", flips)
