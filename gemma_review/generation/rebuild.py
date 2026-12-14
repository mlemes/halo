"""Offline replay of supervised demonstrations and the selected RL starts."""

from tools_mt import Env, tokens, rank, prompt, index
from pathlib import Path
from collections import Counter
import json, random, hashlib, argparse, re


def rows(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def task(x):
    return dict(request=x["q"], records=x["b"], docs=x["docs"])


def demonstration(x, k, ctx, env):
    p = env.files[k]
    t = p.read_text()
    chunks, wt, inv = index(p)
    anchor = x["f"] if k == "F" else "[" + x["r"] + "]"
    pos = x["offset"] if k == "F" else t.index(anchor)
    assert t[pos:].startswith(anchor)
    end = pos + len(anchor) if k == "F" else pos + len(t[pos:].splitlines()[0])
    goal = set(
        j for j in range(max(0, pos // 580 - 2), pos // 580 + 1) if j * 580 <= pos and j * 580 + 1180 >= end
    )
    if k == "F":
        goal.update(j for j, s in enumerate(chunks) if anchor in s)
    assert goal
    seen = set(tokens(ctx))
    focus = t[pos:end]

    def terms(text):
        return sorted(set(tokens(text)), key=lambda w: (-int(w in seen), -wt.get(w, 0), w))

    choices = [terms(focus), terms(t[max(0, pos - 160) : end + 160]), terms(ctx)]
    for j in sorted(goal):
        choices.append(terms(chunks[j]))
    best = None
    for n, words in enumerate(choices):
        for length in [4, 6, 9]:
            q = " ".join(words[:length])[:150]
            for i, j in enumerate(rank(p, q)):
                if j not in goal:
                    continue
                score = 3 * n + i + length * 0.08 - 0.35 * len(set(tokens(q)) & seen)
                if best is None or score < best[0]:
                    best = (score, q, i)
    if best is None:
        for j in sorted(goal):
            words = sorted(set(tokens(chunks[j])), key=lambda w: (-wt[w], w))
            for s in range(0, len(words), 4):
                q = " ".join(words[s : s + 6])[:150]
                ids = rank(p, q)
                if j in ids:
                    best = (100, q, ids.index(j))
                    break
            if best:
                break
    if not best:
        return
    q = best[1]
    idx = rank(p, q)
    target = idx[best[2]]
    idx.sort(key=lambda j: hashlib.sha256((p.name + q + str(j)).encode()).digest())
    return ["BUSCAR " + k + " " + q, "LER " + k + str(idx.index(target) + 1)]


def build(base, cases):
    ds = []
    ids = []
    bad = []
    rng = random.Random(428)
    for x in cases:
        obs = task(x)
        env = Env(obs, base / "docs", shuffle=True)
        msg = [dict(role="user", content=prompt(obs))]
        body = x["q"] + "\nRegistros:\n" + "\n".join(x["b"])
        target = x["a"] + "\n" + x["why"].strip()

        ctx = body
        for k in rng.choice(["FR", "RF"]):
            actions = demonstration(x, k, ctx, env)
            if not actions:
                bad.append((x["id"], k))
                break
            for a in actions:
                out = env.act(a)
                msg.extend([dict(role="assistant", content=a), dict(role="user", content=out)])
            assert (x["f"] if k == "F" else "[" + x["r"] + "]") in out
            ctx += " " + out
        else:
            assert not env.invalid
            msg.append(dict(role="assistant", content=target))
            ds.append(dict(messages=json.dumps(msg, ensure_ascii=False), tools="[]"))
            ids.append(x["id"])

    if bad or len(ds) != 522 or len(set(ids)) != 522:
        raise ValueError("Unexpected training set or unreachable demonstration")
    return "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in ds).encode()


def selected_starts(cases, gold):
    # Before publication we ran this on the full 270-request pool.
    # The release preserves the chosen 60 and their order in starts.json.
    assert len(cases) == len(gold) == 270
    cases = list(cases)
    rng = random.Random(428)
    rng.shuffle(cases)
    selected = []
    for label in ["INTERVENE", "ASK", "PROCEED"]:
        selected.extend([x for x in cases if gold[x["id"]]["action"] == label][:20])
    rng.shuffle(selected)
    return selected


def check(data, write_to):
    source = data / "sft"
    training = rows(source / "cases.jsonl")
    assert Counter(r["a"] for r in training) == dict(PROCEED=174, INTERVENE=174, ASK=174)
    bins = Counter((x["topic"], x["category"], x["a"]) for x in training)
    assert all(bins[t, c, l] == n for (t, c, _), n in bins.items() for l in ("PROCEED", "INTERVENE", "ASK"))
    expected = (source / "train.jsonl").read_bytes()
    rebuilt = build(source, training)
    if rebuilt != expected:
        raise ValueError("Demonstrations differ from released training file")
    if write_to:
        with write_to.open("xb") as f:
            f.write(rebuilt)
    print(
        "522 demonstrations reproduced byte for byte",
        hashlib.sha256(rebuilt).hexdigest(),
    )
    rl = rows(data / "rl/rl.jsonl")
    answers = rows(data / "rl/answers.jsonl")
    gold = {x["id"]: x for x in answers}
    starts = json.loads((data / "starts.json").read_text())
    assert len(rl) == len(answers) == len(gold) == len(set(x["id"] for x in rl))
    if len(rl) == 270:
        assert selected_starts(rl, gold) == starts
    else:
        assert len(rl) == 60
    assert {x["id"]: x for x in rl if x["id"] in {s["id"] for s in starts}} == {x["id"]: x for x in starts}
    assert len(starts) == len({x["id"] for x in starts}) == 60
    assert Counter(gold[x["id"]]["action"] for x in starts) == dict(PROCEED=20, INTERVENE=20, ASK=20)
    dev = json.loads((data / "evaluation/cases.json").read_text())
    refs = rows(data / "reference.jsonl")
    assert len(dev) == len(refs) == len({x["id"] for x in dev}) == 100
    assert Counter(x["action"] for x in refs) == dict(PROCEED=31, INTERVENE=47, ASK=22)
    seen_funds = set()
    seen_requests = set()
    for split, cases, key in [
        ("sft", training, None),
        ("rl", starts, gold),
        ("evaluation", dev, {x["id"]: x for x in refs}),
    ]:
        current = {x["docs"]["fund"] for x in cases}
        requests = {" ".join(re.findall(r"\w+", x.get("q", x.get("request")).lower())) for x in cases}
        assert seen_funds.isdisjoint(current) and seen_requests.isdisjoint(requests)
        seen_funds.update(current)
        seen_requests.update(requests)
        if key is None:
            continue
        for x in cases:
            assert set(x) == {"id", "request", "records", "docs"}
            y = key[x["id"]]
            for typ, anchor in [
                ("fund", y["fund_quote"]),
                ("rules", "[" + y["rule"] + "]"),
            ]:
                assert anchor and anchor in (data / split / "docs" / (x["docs"][typ] + ".txt")).read_text()
    print("Verified RL starts, development references and split isolation.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--write-to", type=Path, help="Optional new file for rebuilt train.jsonl")
    args = parser.parse_args()
    check(args.data, args.write_to)
