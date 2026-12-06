"""Validate fixtures/assumptions against fixtures/cases.jsonl with an independent reference
implementation of SPEC sections 5-7. Run: python tests_acceptance/check_fixtures.py"""
import json, re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers as H

CASES = H.load_cases()
fails = []
def check(c, msg):
    if not c:
        fails.append(msg)

def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    out = []
    for t in s.split():
        t = t.strip("".join(ch for ch in set(t) if unicodedata.category(ch).startswith("P")))
        if t: out.append(t)
    return out
def sim(a, b):
    a, b = set(norm(a)), set(norm(b))
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0
def exists(pid, prompt): return "[%s]" % pid in prompt

def parse(raw):
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
    t = m.group(1) if m else raw[raw.find("{"): raw.rfind("}") + 1]
    try: o = json.loads(t)
    except Exception: return None
    if not isinstance(o, dict) or o.get("overall") not in ("approvable", "not_approvable", "insufficient_information") or not isinstance(o.get("findings"), list):
        return None
    return o

def match(pred, gold, prompt, strict):
    pairs = []
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if p["type"] != g["type"]: continue
            ov = len(set(p["provision_ids"]) & set(g["provision_ids"]))
            if g["type"] == "conflict":
                if not (p.get("edit") and g.get("edit")): continue
                s = sim(p["edit"]["current_span"], g["edit"]["current_span"])
                if s < 0.5: continue
                if strict and (ov == 0 or not all(exists(x, prompt) for x in p["provision_ids"])): continue
            else:
                s = 0.0
                if ov == 0: continue
                if strict and not all(exists(x, prompt) for x in p["provision_ids"]): continue
            pairs.append((-s, -ov, gi, pi))
    pairs.sort(); ug, up, res = set(), set(), []
    for _, _, gi, pi in pairs:
        if gi in ug or pi in up: continue
        ug.add(gi); up.add(pi); res.append((gi, pi))
    return res

check(len(CASES) == 6, "6 cases")
suff = ["-0", "-7", "-nr1", "-0", "-0", "-1"]
for i, c in enumerate(CASES):
    check(c["id"].endswith(suff[i]), "id order %d" % i)
    g = H.gold_obj(c); prompt = c["messages"][0]["content"]
    check(len(g["findings"]) == H.GOLD_COUNTS[i], "gold count %d" % i)
    for f in g["findings"]:
        check(all(exists(p, prompt) for p in f["provision_ids"]), "gold prov in prompt %d" % i)
        if f["edit"]: check(f["edit"]["current_span"] in prompt, "span in prompt %d" % i)
check([c["country"] for c in CASES] == ["BR"] * 4 + ["US"] * 2, "countries")
check([c["slice"] for c in CASES] == ["standard", "combination", "fictional_amendment", "standard", "standard", "standard"], "slices")
check(H.gold_obj(CASES[H.D6])["overall"] == "approvable", "D6 approvable")
check(sum(len([f for f in H.gold_obj(c)["findings"] if f["type"] == "conflict"]) for c in CASES) == 17, "17 conflicts")
check(CASES[H.A0]["version_label"] == "original" and CASES[H.D6]["version_label"] == "original" and CASES[H.U0]["version_label"] == "original", "original labels")
check(not any(c["version_label"] == "original" for c in (CASES[H.A7], CASES[H.NR1], CASES[H.U1])), "other labels")
check(exists("cvm175-pg-art40-inc1", CASES[H.D6]["messages"][0]["content"]), "D6 prompt has art40-inc1")
check(not exists(H.FAKE_PROV, CASES[H.U1]["messages"][0]["content"]), "fake prov absent")
check(not any(H.FALSE_SPAN.split()[0] in " ".join(norm(f["edit"]["current_span"])) for f in H.gold_obj(CASES[H.U0])["findings"] if f["edit"]), "false span disjoint")

raws = H.partial_raws(CASES)
tot = dict(pred=0, gold=0, s=0, l=0, ids=0, bad=0)
for i, c in enumerate(CASES):
    prompt = c["messages"][0]["content"]
    o = parse(raws[i]); check(o is not None, "partial parses %d" % i)
    pf, gf = o["findings"], H.gold_obj(c)["findings"]
    got = (len(pf), len(gf), len(match(pf, gf, prompt, True)), len(match(pf, gf, prompt, False)))
    check(got == H.PARTIAL_COUNTS[i], "partial counts %d: %s vs %s" % (i, got, H.PARTIAL_COUNTS[i]))
    for f in pf:
        for p in f["provision_ids"]:
            tot["ids"] += 1; tot["bad"] += (not exists(p, prompt))
    tot["pred"] += got[0]; tot["gold"] += got[1]; tot["s"] += got[2]; tot["l"] += got[3]
    # perfect + garbage
    po = parse(H.gold_raw(c)); check(len(match(po["findings"], gf, prompt, True)) == len(gf), "perfect self-match %d" % i)
    check(parse("not json") is None, "garbage unparsable")
check((tot["pred"], tot["gold"], tot["s"], tot["l"]) == (24, 23, 20, 21), "totals %s" % tot)
check((tot["ids"], tot["bad"]) == (39, 1), "citation totals %s" % tot)
# perturbed span really below 0.5 against every gold conflict of U1
ps = H.perturbed_span(H.gold_obj(CASES[H.U1])["findings"][0]["edit"]["current_span"])
check(all(sim(ps, f["edit"]["current_span"]) < 0.5 for f in H.gold_obj(CASES[H.U1])["findings"] if f["edit"]), "perturbed < 0.5")
# verdicts: macro-F1 17/27 sanity
check(parse(raws[H.U1])["overall"] == "insufficient_information", "U1 verdict wrong")
# mock/config files build and datasets resolve
import tempfile
with tempfile.TemporaryDirectory() as d:
    mf, ef = H.make_config(d, {"x": H.perfect_rows(CASES)})
    check((Path(d) / json.loads(ef.read_text())["dataset"]).resolve() == H.CASES_PATH, "dataset relpath")
    check(json.loads(mf.read_text())["models"]["x"]["mock_predictions"] == "preds_x.jsonl", "mock path")
if fails:
    print("FIXTURE CHECK FAILED:"); [print(" -", f) for f in fails]; sys.exit(1)
print("fixtures OK")
