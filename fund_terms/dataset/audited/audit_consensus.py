"""Resolve the verdicts of the fund-terms reviewers.

Each report is a JSON-decoded dict::

    {"verdict": "clean"|"regulatory"|"internal"|"missing"|"uncertain",
     "evidence": str, "reason": str}

Malformed reports raise :class:`ValueError`; extra keys are ignored. The
resolver is pure: it does not read, write or mutate its inputs.
"""

VERDICTS = frozenset({"clean", "regulatory", "internal", "missing", "uncertain"})
_EVIDENCE_REQUIRED = frozenset({"regulatory", "internal", "missing"})


def _validate(report):
    if not isinstance(report, dict):
        raise ValueError("report must be a dict")
    verdict = report.get("verdict")
    if not isinstance(verdict, str) or verdict not in VERDICTS:
        raise ValueError(f"unsupported verdict: {verdict!r}")
    reason = report.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-blank string")
    evidence = report.get("evidence")
    if not isinstance(evidence, str):
        raise ValueError("evidence must be a string")
    if verdict in _EVIDENCE_REQUIRED and not evidence.strip():
        raise ValueError(f"evidence must be non-blank for verdict {verdict!r}")
    return verdict


def resolve(first, second, third=None):
    """Return one of accepted, excluded, insufficient, quarantine, adjudicate."""
    reports = [first, second] if third is None else [first, second, third]
    verdicts = [_validate(report) for report in reports]

    agreed = None
    for i in range(len(verdicts)):
        for j in range(i + 1, len(verdicts)):
            if verdicts[i] == verdicts[j]:
                agreed = verdicts[i]
                break
        if agreed is not None:
            break

    if agreed is None:
        return "adjudicate" if len(verdicts) == 2 else "quarantine"
    if agreed == "clean":
        return "accepted"
    if agreed in ("regulatory", "internal"):
        return "excluded"
    if agreed == "missing":
        return "insufficient"
    return "quarantine"
