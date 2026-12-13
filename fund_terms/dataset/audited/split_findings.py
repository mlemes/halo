"""Convert fund-terms SFT rows to the split finding taxonomy.

Each input row is a single-turn chat row.  The user prompt is rewritten with
the country-specific replacement prefix supplied by the caller; everything
from the context marker onwards is preserved.  Assistant conflict findings
are split into ``regulatory_violation`` (non-empty provision citations) and
``internal_inconsistency`` (an explicit empty citation list).
"""

import copy
import json

_MARKERS = {
    "BR": "[CONTEXTO REGULATÓRIO]",
    "US": "[REGULATORY CONTEXT]",
}


def _convert_finding(finding):
    if not isinstance(finding, dict):
        raise ValueError("finding must be an object")

    finding_type = finding.get("type")
    if finding_type == "insufficient_information":
        return
    if finding_type != "conflict":
        raise ValueError(
            "unknown finding type: {!r}".format(finding_type)
        )

    provision_ids = finding.get("provision_ids")
    if not isinstance(provision_ids, list):
        raise ValueError("conflict finding has absent or malformed citations")

    if provision_ids:
        if any(
            not isinstance(provision_id, str) or not provision_id.strip()
            for provision_id in provision_ids
        ):
            raise ValueError("conflict finding has malformed citations")
        finding["type"] = "regulatory_violation"
    else:
        finding["type"] = "internal_inconsistency"


def convert(row, prompts):
    """Return a converted copy of ``row`` without mutating either argument.

    ``prompts`` maps each country (``"BR"`` or ``"US"``) to the replacement
    user-prompt prefix, excluding the context marker.
    """
    if not isinstance(row, dict):
        raise ValueError("row must be an object")

    country = row.get("country")
    try:
        marker = _MARKERS[country]
    except KeyError:
        raise ValueError("unknown country: {!r}".format(country)) from None
    try:
        replacement_prefix = prompts[country]
    except (KeyError, TypeError):
        raise ValueError(
            "missing replacement prompt for country: {!r}".format(country)
        ) from None
    if not isinstance(replacement_prefix, str):
        raise ValueError(
            "replacement prompt for {!r} must be a string".format(country)
        )

    converted = copy.deepcopy(row)
    messages = converted.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 2
        or not isinstance(messages[0], dict)
        or not isinstance(messages[1], dict)
        or messages[0].get("role") != "user"
        or messages[1].get("role") != "assistant"
    ):
        raise ValueError("row must contain user and assistant messages")

    user_content = messages[0].get("content")
    if not isinstance(user_content, str):
        raise ValueError("user message content must be a string")
    marker_index = user_content.find(marker)
    if marker_index < 0:
        raise ValueError("user message is missing the context marker")
    messages[0]["content"] = replacement_prefix + user_content[marker_index:]

    assistant_content = messages[1].get("content")
    if not isinstance(assistant_content, str):
        raise ValueError("assistant message content must be a JSON string")
    try:
        answer = json.loads(assistant_content)
    except json.JSONDecodeError as exc:
        raise ValueError("assistant message content is not valid JSON") from exc
    if not isinstance(answer, dict) or not isinstance(
        answer.get("findings"), list
    ):
        raise ValueError("assistant answer must contain a findings list")

    for finding in answer["findings"]:
        _convert_finding(finding)

    messages[1]["content"] = json.dumps(answer, ensure_ascii=False)
    return converted


def replay(source, destination):
    """Replay the frozen draw against raw training and length-filtered validation."""
    from pathlib import Path
    import hashlib

    here = Path(__file__).parent
    prompts = json.loads((here / "three-types-prompts.json").read_text(encoding="utf-8"))
    draw = list(map(int, (here / "three-types.lines").read_text().splitlines()))
    expected = {
        "train": "79e7dab16a2a8ca451a950136c5c6644dd75c4fa9a23b5a73e9926511e0cabc9",
        "validation": "cf08df9db6558989427f12f87d924d4283ee06512df6c59541a635a5b3ac7095",
    }
    for split, digest in expected.items():
        with (source / f"{split}.jsonl").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected {split} input SHA-256")

    destination.mkdir(parents=True, exist_ok=False)
    for split in expected:
        order = draw if split == "train" else range(1, 1350)
        wanted = set(order)
        with (source / f"{split}.jsonl").open("rb") as stream:
            rows = {i: raw for i, raw in enumerate(stream, 1) if i in wanted}
        with (destination / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for i in order:
                row = convert(json.loads(rows[i]), prompts)
                print(json.dumps(row, ensure_ascii=False), file=output)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=replay.__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    replay(args.source, args.destination)
