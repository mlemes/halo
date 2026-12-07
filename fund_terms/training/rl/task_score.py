# SPDX-License-Identifier: Apache-2.0
"""The task reward of one completion: verdict must be right, findings score strict F1."""

import functools
import json
import re
import unicodedata

import _paths  # noqa: F401
from fteval.matching import (
    current_span,
    match_findings,
    parse_answer,
    provision_id,
    provisions,
    span_sim,
    tokens,
)

# A malformed answer must lower the reward, never abort a rollout merge.
_MALFORMED = (TypeError, ValueError, AttributeError, KeyError)


def case_gold(case: dict) -> dict:
    """The gold answer of a case; ``messages[1]`` holds it as JSON."""
    return json.loads(case["messages"][1]["content"])


def case_prompt(case: dict) -> str:
    """The reviewer prompt of a case; ``messages[0]`` holds it."""
    return case["messages"][0]["content"]


def _filled(value) -> bool:
    """A string that carries text."""
    return isinstance(value, str) and bool(value.strip())


@functools.lru_cache(maxsize=64)
def _flat_cached(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _flat(text) -> str:
    """``text`` with NFKC applied and every whitespace run collapsed to one space."""
    return _flat_cached(text) if isinstance(text, str) else ""


@functools.lru_cache(maxsize=16)
def _prompt_tokens(prompt: str) -> frozenset:
    """The prompt's word set; a prompt can run to 100k tokens and is scored once per completion."""
    return frozenset(tokens(prompt))


def _evidence(finding) -> list[str]:
    """The finding's evidence entries that carry text."""
    items = finding.get("document_evidence_ids") if isinstance(finding, dict) else None
    return [item for item in items if _filled(item)] if isinstance(items, list) else []


def _is_text_evidence(item: str) -> bool:
    """An evidence entry that quotes the filing (several words) rather than naming a clause by slug."""
    return len(_flat(item).split()) > 1


def _in_prompt(item: str, flat_prompt: str, prompt_tokens) -> bool:
    """An evidence quote occurs in the prompt verbatim, or all but a few of its words do: gold evidence is often
    a heading plus the clause text, joined, so it is not one verbatim stretch (measured: 134 of 136 non-verbatim
    entries of 200 train cases keep at least 80% of their words in the prompt)."""
    if _flat(item) in flat_prompt:
        return True
    words = tokens(item)
    return len(words) >= 3 and sum(word in prompt_tokens for word in words) >= 0.8 * len(words)


def is_grounded(finding, prompt: str) -> bool:
    """Whether a predicted finding points at a clause and backs the claim it makes.

    ``fteval.matching`` at the strict level pairs findings on type, provision and span
    similarity alone, so a finding that names nothing but its type would score. Only a
    grounded finding may match: it cites a clause, lists its evidence (a conflict needs some, and every
    entry that quotes the filing must occur in the prompt), and for a conflict quotes a span that really
    occurs in the prompt together with a replacement that differs from it, while a gap in the rules asks a
    question. A finding that fails this is still counted as a prediction, so it costs precision, but it
    cannot match.
    """
    if not isinstance(finding, dict):
        return False
    if not _filled(finding.get("clause_id")):
        return False
    if not isinstance(finding.get("document_evidence_ids"), list):
        return False
    if not isinstance(finding.get("provision_ids", []), list):
        return False
    flat_prompt = _flat(prompt)
    prompt_tokens = _prompt_tokens(prompt)
    if any(_is_text_evidence(item) and not _in_prompt(item, flat_prompt, prompt_tokens) for item in _evidence(finding)):
        return False
    kind = finding.get("type")
    if kind == "conflict":
        edit = finding.get("edit")
        if not isinstance(edit, dict) or not _evidence(finding):
            return False
        current = edit.get("current_span")
        replacement = edit.get("replacement_span")
        # An empty replacement is a deletion, which real gold edits use; the per-pair checks hold it to the gold's.
        if not (_filled(current) and isinstance(replacement, str)):
            return False
        current, replacement = _flat(current), _flat(replacement)
        return current != replacement and current in flat_prompt
    if kind == "insufficient_information":
        return _filled(finding.get("question"))
    return False


# ------------------------------------------------------------------ per-pair meaning checks

_STOP = frozenset("the and for with that this from which what qual como para pelo pela dos das uma que com por".split())


def _occurrences(text: str, span: str) -> list[tuple[int, int]]:
    """Every ``(start, end)`` of ``span`` in ``text``, both already flattened."""
    found, at = [], text.find(span) if span else -1
    while at != -1:
        found.append((at, at + len(span)))
        at = text.find(span, at + 1)
    return found


@functools.lru_cache(maxsize=16)
def _document_lines(prompt: str) -> frozenset:
    """Each non-empty line of the filing (after the last document marker), flattened."""
    marks = [prompt.rfind(marker) for marker in ("[DOCUMENTO]", "[DOCUMENT]")]
    text = prompt[max(marks) :] if max(marks) >= 0 else prompt
    return frozenset(line for line in map(_flat, text.splitlines()) if line)


def _same_locus(predicted: str, gold: str, flat_prompt: str) -> bool:
    """The two spans sit on the same stretch of the filing. A gold span the prompt does not carry verbatim falls
    back to the token similarity ``fteval.matching`` already demands."""
    gold_at = _occurrences(flat_prompt, gold)
    if not gold_at:
        return True
    return any(ps < ge and gs < pe for ps, pe in _occurrences(flat_prompt, predicted) for gs, ge in gold_at)


def _new_tokens(before: str, after: str) -> tuple[set[str], set[str]]:
    """The tokens an edit adds and the ones it removes."""
    old, new = set(tokens(before)), set(tokens(after))
    return new - old, old - new


def _moves_like_gold(edit: dict, gold_edit: dict) -> bool:
    """The edit adds most of what the gold edit adds and removes some of what it removes, so an opposite or
    worsening replacement does not pass while other wording of the same fix does."""
    added, removed = _new_tokens(edit["current_span"], edit["replacement_span"])
    gold_added, gold_removed = _new_tokens(gold_edit["current_span"], gold_edit["replacement_span"])
    if gold_added and len(added & gold_added) < 0.6 * len(gold_added):
        return False
    if not gold_added and added:
        return False  # the gold only takes wording out
    return not (gold_removed and not added & gold_added and not removed & gold_removed)


def _conflict_pair_ok(pred: dict, gold: dict, flat_prompt: str, prompt: str) -> bool:
    edit, gold_edit = pred["edit"], gold.get("edit")
    if not isinstance(gold_edit, dict):
        return True
    current, replacement = _flat(edit["current_span"]), _flat(edit["replacement_span"])
    gold_current = _flat(gold_edit.get("current_span"))
    if gold_current and not _same_locus(current, gold_current, flat_prompt):
        return False
    if gold_current and gold_current.lower() in replacement.lower() and gold_current.lower() not in current.lower():
        return False  # reintroduces the span the gold edit removes
    if len(replacement) >= 12 and any(
        line == replacement and current not in line for line in _document_lines(prompt)
    ):
        return False  # the replacement is the current text of another clause
    if not _moves_like_gold(
        {"current_span": current, "replacement_span": replacement},
        {"current_span": gold_current, "replacement_span": _flat(gold_edit.get("replacement_span"))},
    ):
        return False
    gold_evidence = [_flat(item) for item in _evidence(gold)] + [gold_current]
    return any(
        _flat(item) in other or other in _flat(item) or span_sim(item, other) >= 0.5
        for item in _evidence(pred)
        for other in gold_evidence
        if other
    )


def _content(text) -> set[str]:
    return {word for word in tokens(text) if len(word) >= 4 and word not in _STOP}


def _question_pair_ok(pred: dict, gold: dict) -> bool:
    """The question asks for the gold's missing item: shared content words, or the gold's provision or document."""
    question = _flat(pred.get("question")).lower()
    gold_question = gold.get("question")
    if not _filled(gold_question):
        return True
    names = {provision_id(item).lower() for item in provisions(gold)}
    names |= {_flat(gold.get("clause_id")).lower().replace("_", " ")}
    names |= {_flat(item).lower().replace("_", " ") for item in _evidence(gold) if not _is_text_evidence(item)}
    if any(name and name in question.replace("_", " ") for name in names):
        return True
    ours, theirs = _content(question), _content(gold_question)
    shared = ours & theirs
    if not theirs:
        return question == _flat(gold_question).lower()
    return len(shared) >= min(2, len(theirs)) and len(shared) >= 0.25 * len(theirs)


def _pair_ok(pred: dict, gold: dict, flat_prompt: str, prompt: str) -> bool:
    if pred.get("type") == "conflict":
        return _conflict_pair_ok(pred, gold, flat_prompt, prompt)
    return _question_pair_ok(pred, gold)


def _assign(grounded: list[dict], gold_findings: list, prompt: str) -> int:
    """Matches under the strict level of ``fteval.matching`` AND the per-pair meaning checks, assigned best-first
    as fteval does, so a pair that fails a check never takes the slot of one that passes."""
    flat_prompt = _flat(prompt)
    pairs = []
    for gi, gold in enumerate(gold_findings):
        if not isinstance(gold, dict):
            continue
        for pi, pred in enumerate(grounded):
            if not match_findings([pred], [gold], prompt)["strict"] or not _pair_ok(pred, gold, flat_prompt, prompt):
                continue
            sim = span_sim(current_span(pred), current_span(gold)) if gold.get("type") == "conflict" else 0.0
            pairs.append((-sim, -len(provisions(pred) & provisions(gold)), gi, pi))
    pairs.sort()
    used_gold, used_pred, matched = set(), set(), 0
    for _, _, gi, pi in pairs:
        if gi not in used_gold and pi not in used_pred:
            used_gold.add(gi)
            used_pred.add(pi)
            matched += 1
    return matched


def task_score(raw: str, gold: dict, prompt: str) -> float:
    """0 when the answer is unparseable or its overall verdict is wrong; otherwise the strict
    finding F1 over the grounded predictions, 1.0 when either both sides list no finding or
    they match exactly. A pair matches when it passes ``fteval.matching`` at the strict level and
    points at the same stretch of the filing with an action of the right kind (see ``_assign``)."""
    try:
        overall, findings, invalid = parse_answer(raw)
    except _MALFORMED:
        return 0.0
    if not isinstance(gold, dict) or overall is None or overall != gold.get("overall"):
        return 0.0
    gold_findings = gold.get("findings")
    if not isinstance(gold_findings, list):
        gold_findings = []
    predicted = len(findings) + invalid
    if predicted == 0 and not gold_findings:
        return 1.0
    total = predicted + len(gold_findings)
    if total == 0:
        return 1.0
    prompt = prompt if isinstance(prompt, str) else ""
    grounded = [f for f in findings if is_grounded(f, prompt)]
    try:
        matched = _assign(grounded, gold_findings, prompt)
    except _MALFORMED:
        return 0.0
    return 2.0 * matched / total


def score_case_completions(raws: list[str], case: dict) -> list[float]:
    """``task_score`` of every completion of one case; a malformed answer or case scores 0."""
    try:
        gold, prompt = case_gold(case), case_prompt(case)
    except _MALFORMED:
        return [0.0 for _ in raws]
    return [task_score(raw, gold, prompt) for raw in raws]
