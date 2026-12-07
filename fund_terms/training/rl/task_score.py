# SPDX-License-Identifier: Apache-2.0
"""The task reward of one completion: verdict must be right, findings score strict F1."""

import json
import re
import unicodedata

import _paths  # noqa: F401
from fteval.matching import match_findings, parse_answer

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


def _flat(text) -> str:
    """``text`` with NFKC applied and every whitespace run collapsed to one space."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def is_grounded(finding, prompt: str) -> bool:
    """Whether a predicted finding points at a clause and backs the claim it makes.

    ``fteval.matching`` at the strict level pairs findings on type, provision and span
    similarity alone, so a finding that names nothing but its type would score. Only a
    grounded finding may match: it cites a clause, lists its evidence ids, and for a
    conflict quotes a span that really occurs in the prompt together with a replacement
    that differs from it, while a gap in the rules asks a question. A finding that fails
    this is still counted as a prediction, so it costs precision, but it cannot match.
    """
    if not isinstance(finding, dict):
        return False
    if not _filled(finding.get("clause_id")):
        return False
    if not isinstance(finding.get("document_evidence_ids"), list):
        return False
    if not isinstance(finding.get("provision_ids", []), list):
        return False
    kind = finding.get("type")
    if kind == "conflict":
        edit = finding.get("edit")
        if not isinstance(edit, dict):
            return False
        current = edit.get("current_span")
        replacement = edit.get("replacement_span")
        if not (_filled(current) and _filled(replacement)):
            return False
        current, replacement = _flat(current), _flat(replacement)
        return current != replacement and current in _flat(prompt)
    if kind == "insufficient_information":
        return _filled(finding.get("question"))
    return False


def task_score(raw: str, gold: dict, prompt: str) -> float:
    """0 when the answer is unparseable or its overall verdict is wrong; otherwise the strict
    finding F1 over the grounded predictions, 1.0 when either both sides list no finding or
    they match exactly."""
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
        matched = len(match_findings(grounded, gold_findings, prompt)["strict"])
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
