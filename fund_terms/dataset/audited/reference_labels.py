"""Reference labels for paired raw SFT rows."""

import json


REGULATORY = "regulatory_violation"
INTERNAL = "internal_inconsistency"
MISSING = "insufficient_information"
# Conflict order is fixed by COMBINATION_NAMES in casegen/validate.py.
_EXPECTED = {
    0: (), 1: (REGULATORY,), 2: (INTERNAL,), 3: (), 4: (),
    5: (MISSING,), 6: (MISSING,), 7: (REGULATORY,),
    8: (REGULATORY, INTERNAL), 9: (INTERNAL, MISSING),
    10: (REGULATORY,), 11: (REGULATORY, INTERNAL, MISSING),
}


def _answer(row):
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("messages must contain exactly user and assistant rows")
    user, assistant = messages
    if (not isinstance(user, dict) or user.get("role") != "user"
            or not isinstance(user.get("content"), str)
            or not isinstance(assistant, dict) or assistant.get("role") != "assistant"
            or not isinstance(assistant.get("content"), str)):
        raise ValueError("malformed user/assistant messages")
    try:
        answer = json.loads(assistant["content"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("assistant content must be a JSON object") from exc
    if (not isinstance(answer, dict) or not isinstance(answer.get("overall"), str)
            or not isinstance(answer.get("findings"), list)):
        raise ValueError("malformed answer: expected overall and findings")
    for finding in answer["findings"]:
        if (not isinstance(finding, dict) or finding.get("type") not in ("conflict", MISSING)
                or not isinstance(finding.get("clause_id"), str)
                or not finding["clause_id"]):
            raise ValueError("malformed raw finding")
    return answer


def _identity(finding):
    return finding["type"], finding["clause_id"]


def reference_answer(original, variant):
    """Return the expected answer for a raw original/variant JSONL row pair."""
    return paired_answer(original, variant, "test_oot")


def paired_answer(original, variant, split):
    """Derive labels from variants in the same specified source split."""
    if not isinstance(original, dict) or not isinstance(variant, dict):
        raise ValueError("rows must be dictionaries")
    sha = original.get("source_sha256")
    if not isinstance(sha, str) or not sha or variant.get("source_sha256") != sha:
        raise ValueError("rows must have the same nonempty source_sha256")
    if split not in ("train", "validation", "test_oot"):
        raise ValueError("unknown split")
    if original.get("split") != split or variant.get("split") != split:
        raise ValueError("rows must be in the requested split")
    country = original.get("country")
    if country not in ("BR", "US") or variant.get("country") != country:
        raise ValueError("rows must have the same supported country")
    if type(original.get("version")) is not int or original["version"] != 0:
        raise ValueError("original version must be integer 0")
    version = variant.get("version")
    if type(version) is not int or version not in _EXPECTED:
        raise ValueError("unsupported variant version")

    base = _answer(original)
    changed = _answer(variant)
    expected = _EXPECTED[version]
    if not expected:
        return {"overall": "approvable", "findings": []}

    inherited = {_identity(f) for f in base["findings"]}
    remaining = [dict(f) for f in changed["findings"] if _identity(f) not in inherited]
    conflicts = [f for f in remaining if f["type"] == "conflict"]
    kinds = [kind for kind in expected if kind != MISSING]
    if len(remaining) != len(expected) or len(conflicts) != len(kinds):
        raise ValueError("remaining raw finding counts do not match variant version")
    for finding, kind in zip(conflicts, kinds):
        finding["type"] = kind
    return {"overall": "not_approvable" if conflicts else MISSING, "findings": remaining}
