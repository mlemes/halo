from tools_mt import *
import gzip, os, json, random
from transformers import AutoTokenizer

t = AutoTokenizer.from_pretrained(
    "google/gemma-4-E4B-it", revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
)
base = Path("rl")
gold = {x["id"]: x for x in map(json.loads, open(base / "answers.jsonl"))}
cases = json.load(open("starts.json"))
states = {}
for b in [0, 1]:
    x = json.load(gzip.open(f"sampleb{b}/rollouts"))
    assert set(x) == {s["id"] + "-" + str(i) for s in cases[b::2] for i in range(4)}
    states.update(x)
assert len(states) == 240
out = {}
counts = collections.Counter()
for c in cases:
    k = c["id"]
    g = gold[k]
    group = []
    for i in range(4):
        key = k + "-" + str(i)
        s = states[key]
        m = s["messages"]
        assert m[0] == dict(role="user", content=prompt(c)) and len(m) == 2 * len(s["turns"])
        env = Env(c, base / "docs")
        for j, u in enumerate(s["turns"]):
            h = 2 * j + 1
            txt = t.apply_chat_template(
                m[:h], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            assert t.encode(txt, add_special_tokens=False) == u["input_ids"][: u["loss_start"]]
            assert (
                t.decode(u["input_ids"][u["loss_start"] :], skip_special_tokens=True).strip()
                == m[h]["content"]
            )
            if h < len(m) - 1:
                assert m[h + 1] == dict(role="user", content=env.act(m[h]["content"]))
        assert [list(p) for p in env.reads] == s["reads"]
        valid = s["decision"] and not env.invalid and {r for r, _ in env.reads} == {"F", "R"}
        hits = set()
        for r, j in env.reads:
            if (g["fund_quote"] if r == "F" else "[" + g["rule"] + "]") in index(env.files[r])[0][j]:
                hits.add(r)
        ok = s["decision"] == g["action"]
        counts.update(dict(clean=int(bool(valid)), correct=int(ok), both=int(len(hits) == 2)))
        group.append(dict(key=key, ok=ok, hits=sorted(hits), valid=bool(valid), action=g["action"]))
    if all(z["valid"] for z in group) and 0 < sum(z["ok"] for z in group) < 4:
        out[k] = group
print(counts, len(out), collections.Counter(v[0]["action"] for v in out.values()))
Path("pool.json").write_text(json.dumps(out))
