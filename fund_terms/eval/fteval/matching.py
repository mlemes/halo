import json
import re
import unicodedata


AUDITED_DEFECTS = ("regulatory_violation", "internal_inconsistency")
DEFECTS = ("conflict", *AUDITED_DEFECTS)


def parse_answer(raw, *, audited=False):
    allowed = (*AUDITED_DEFECTS, "insufficient_information") if audited else ("conflict", "insufficient_information")
    if not isinstance(raw, str):
        return None, [], 0
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S | re.I)
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    obj = None
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                break
        except (ValueError, TypeError):
            pass
    if obj is None:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b >= a:
            try:
                obj = json.loads(text[a:b + 1])
            except (ValueError, TypeError):
                pass
    if not isinstance(obj, dict) or obj.get("overall") not in ("approvable", "not_approvable", "insufficient_information") or not isinstance(obj.get("findings"), list):
        return None, [], 0
    findings, invalid = [], 0
    for f in obj["findings"]:
        if not isinstance(f, dict) or f.get("type") not in allowed:
            invalid += 1
        else:
            findings.append(f)
    return obj["overall"], findings, invalid


def tokens(s):
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    return [re.sub(r"^[\W_]+|[\W_]+$", "", x) for x in re.sub(r"\s+", " ", s).split() if re.sub(r"^[\W_]+|[\W_]+$", "", x)]


def span_sim(a, b):
    aa, bb = set(tokens(a)), set(tokens(b))
    return len(aa & bb) / min(len(aa), len(bb)) if aa and bb else 0.0


def provision_id(x):
    # The prompt writes IDs as [id]; a model that copies the brackets still cites the same provision.
    s = str(x).strip()
    return s[1:-1].strip() if s.startswith("[") and s.endswith("]") else s


def provisions(f):
    p = f.get("provision_ids", [])
    return {provision_id(x) for x in p} if isinstance(p, list) else set()


def current_span(f):
    e = f.get("edit")
    return e.get("current_span") if isinstance(e, dict) else None


def match_findings(pred, gold, prompt):
    ids = set(re.findall(r"\[([^\]]+)\]", prompt or ""))
    out = {}
    for level in ("lenient", "strict"):
        pairs = []
        for gi, g in enumerate(gold):
            for pi, p in enumerate(pred):
                if p.get("type") != g.get("type"):
                    continue
                sim = span_sim(current_span(p), current_span(g)) if g.get("type") in DEFECTS else 0.0
                overlap = provisions(p) & provisions(g)
                # A finding may cite no provision (an internal contradiction, or a missing fact
                # that no rule covers); two such findings agree on provisions.
                agree = bool(overlap) or (not provisions(p) and not provisions(g))
                compatible = (bool(current_span(p)) and bool(current_span(g)) and sim >= .5) if g.get("type") in DEFECTS else agree
                if compatible and (level == "lenient" or (agree and provisions(p) <= ids)):
                    pairs.append((-sim, -len(overlap), gi, pi))
        pairs.sort()
        usedg, usedp, matches = set(), set(), []
        for _, _, gi, pi in pairs:
            if gi not in usedg and pi not in usedp:
                usedg.add(gi); usedp.add(pi); matches.append((gi, pi))
        out[level] = matches
    return out
