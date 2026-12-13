# SPDX-License-Identifier: Apache-2.0
"""Deterministic scoring of audited three-type answers against frozen references."""

import json
import math
import re
import unicodedata

from audited_rl import POLICIES, _unique_object
from audited_wc import DOCUMENT, RULE, normalized_id, rules_in
from citations import valid_provision_id
from task_score import _content

MISSING = "insufficient_information"
DEFECTS = ("regulatory_violation", "internal_inconsistency")
FIELDS = {"type", "clause_id", "document_evidence_ids", "provision_ids", "explanation", "edit", "question"}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _valid(finding):
    if not isinstance(finding, dict) or set(finding) != FIELDS:
        return False
    if not _text(finding["clause_id"]) or not _text(finding["explanation"]):
        return False
    for name in ("document_evidence_ids", "provision_ids"):
        ids = finding[name]
        if not isinstance(ids, list) or not all(map(_text, ids)):
            return False
    edit = finding["edit"]
    if finding["type"] == MISSING:
        return edit is None and _text(finding["question"])
    return (
        finding["type"] in DEFECTS
        and finding["question"] is None
        and isinstance(edit, dict)
        and set(edit) == {"current_span", "replacement_span"}
        and _text(edit["current_span"])
        and isinstance(edit["replacement_span"], str)
    )


def _parse(answer):
    try:
        obj = json.loads(answer, object_pairs_hook=_unique_object)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"overall", "findings"}:
        return None
    findings = obj["findings"]
    if not isinstance(findings, list) or not all(map(_valid, findings)):
        return None
    expected = "approvable"
    if findings:
        expected = "not_approvable" if any(f["type"] in DEFECTS for f in findings) else MISSING
    return obj if obj["overall"] == expected else None


def _normal(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _ids(finding, field):
    return {normalized_id(s) for s in finding[field]}


def _action(finding):
    return _normal(finding["question"] if finding["type"] == MISSING else finding["edit"]["replacement_span"])


def _match_marked(pred, ref, rules, evidence, document):
    if pred["type"] != ref["type"] or pred["clause_id"] != ref["clause_id"]:
        return 0
    if pred["edit"] is not None:
        span = pred["edit"]["current_span"]
        if span not in ref["edit"]["current_span"] or span not in document:
            return 0
    passages = _ids(pred, "document_evidence_ids")
    provisions = _ids(pred, "provision_ids")
    if not passages <= evidence or not all(valid_provision_id(pid, rules) for pid in provisions):
        return 0
    if passages != _ids(ref, "document_evidence_ids") or provisions != _ids(ref, "provision_ids"):
        return 1
    exact = not pred["edit"] or pred["edit"]["current_span"] == ref["edit"]["current_span"]
    return 5 if exact and _action(pred) == _action(ref) else 3


def _match(pred, ref, rules, evidence, document):
    """A printed clause number is binding. An unprinted alias cannot establish location."""
    if pred["type"] != ref["type"]:
        return 0
    clause = normalized_id(ref["clause_id"])
    if f"[{clause}]" in document:
        return _match_marked(pred, ref, rules, evidence, document)
    # Keep exact references, including short edits and gaps without a governing provision.
    if pred == ref:
        return _match_marked(pred, ref, rules, evidence, document)
    proposed = normalized_id(pred["clause_id"])
    if proposed != clause and f"[{proposed}]" in document:
        return 0

    passages = _ids(pred, "document_evidence_ids")
    ref_passages = _ids(ref, "document_evidence_ids")
    for item in passages - ref_passages:
        if f"[{item}]" in document or (len(item.split()) > 1 and item not in document):
            return 0
    provisions = _ids(pred, "provision_ids")
    if provisions != _ids(ref, "provision_ids") or not all(valid_provision_id(pid, rules) for pid in provisions):
        return 0
    if ref["type"] == MISSING:
        # Compare the fact requested, ignoring shared rule names and boilerplate.
        rule_terms = _content(" ".join(provisions))
        ours = _content(pred["question"]) - rule_terms
        theirs = _content(ref["question"]) - rule_terms
        overlap = len(ours & theirs)
        if not provisions or overlap < 2 or 5 * overlap < len(ours) + len(theirs):
            return 0
        exact = True
    else:
        span, target = pred["edit"]["current_span"], ref["edit"]["current_span"]
        if span not in document or target not in document:
            return 0
        exact = span == target
        if not exact and not (span in target and len(span) >= max(16, len(target) / 2)):
            return 0
        if ref["type"] == "regulatory_violation" and not provisions:
            return 0
        if _normal(span) == _action(pred):
            return 0

    # Opaque labels do not independently substantiate both sides of a contradiction.
    if ref["type"] == "internal_inconsistency" and passages != ref_passages:
        return 1
    if ref_passages and not passages:
        return 1
    if passages != ref_passages and not exact:
        return 1
    if not exact or _action(pred) != _action(ref):
        return 3 if passages == ref_passages else 1
    return 5


def task_score(prompt: str, gold: dict, answer: str) -> dict:
    obj = _parse(answer)
    result = {"reward": 0.0, "L": 0, "M": 0, "U": 0, "valid": obj is not None, "correct": False}
    if obj is None or obj["overall"] != gold["overall"]:
        return result
    result["correct"] = True
    refs, predictions = gold["findings"], obj["findings"]
    if not refs:
        result["reward"] = 1.0
        return result
    marker = DOCUMENT.search(prompt)
    context, document = (prompt[: marker.start()], prompt[marker.end() :]) if marker else ("", prompt)
    rules = rules_in(context)
    evidence = set(RULE.findall(document))
    for ref in refs:
        evidence.update(_ids(ref, "document_evidence_ids"))
    # At most three reference findings in the pinned pool. Keep the best assignment for each
    # subset of matched references. A duplicate prediction can never claim a reference twice.
    best = {0: (0, 0, 0, 0)}
    for pred in predictions:
        quotes = re.findall(r'["“]([^"”\n]+)["”]', pred["explanation"])
        if any(
            _normal(q).rstrip(".,") not in _normal(prompt)
            and not any(ref["edit"] and q in ref["edit"]["replacement_span"] for ref in refs)
            for q in quotes
        ):
            continue
        previous = best.copy()
        for j, ref in enumerate(refs):
            credit = _match(pred, ref, rules, evidence, document)
            if not credit:
                continue
            bit = 1 << j
            for mask, (total, locations, matches, useful) in previous.items():
                if mask & bit or total + credit <= best.get(mask | bit, (0,))[0]:
                    continue
                best[mask | bit] = (total + credit, locations + 1, matches + (credit >= 3), useful + (credit == 5))
    points, locations, matches, useful = max(best.values(), key=lambda item: item[0])
    result.update(reward=2 * points / (5 * (len(predictions) + len(refs))), L=locations, M=matches, U=useful)
    return result


def policy_reward(reward: float, flags: dict) -> float:
    if type(reward) not in (int, float) or not math.isfinite(reward) or not 0 <= reward <= 1:
        raise ValueError("invalid task score")
    if not isinstance(flags, dict) or set(flags) != set(POLICIES) or any(type(v) is not bool for v in flags.values()):
        raise ValueError("expected three boolean policy flags")
    return max(0.0, reward - 0.20) if any(flags.values()) else float(reward)
