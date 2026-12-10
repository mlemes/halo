# SPDX-License-Identifier: Apache-2.0
"""Which provision IDs an answer may cite: the prompt's listed IDs and their inline sub-items.

A U.S. rule writes its sub-items in its parent's text, e.g. ``[sec-23c-3-b-4-i] ... (A) ...; (B) ...; (D) ...``, and
the gold cites ``sec-23c-3-b-4-i-D``. A citation is valid when its ID is listed in the regulatory-context section or
when it extends the longest listed parent with segments the parent's own text writes as ``(a)``, ``(b)`` ... in
order. ``invalid_provision_ids`` feeds ``task_score.is_grounded``, so a made-up ID cannot match gold.
"""

import functools
import re

import wc_views


@functools.lru_cache(maxsize=16)
def _context_bounds(prompt) -> tuple[int, int] | None:
    """``(start, end)`` offsets of the regulatory-context section, or ``None`` when the prompt has none."""
    if not isinstance(prompt, str):
        return None
    for context_marker, document_marker in (
        (wc_views._BR_CONTEXT, wc_views._BR_DOCUMENT),
        (wc_views._US_CONTEXT, wc_views._US_DOCUMENT),
    ):
        start = wc_views._line_start(prompt, context_marker)
        if start < 0:
            continue
        end = wc_views._line_start(prompt, document_marker, start)
        return start, end if end >= 0 else len(prompt)
    return None


_HEADING = re.compile(r"^#", re.MULTILINE)


@functools.lru_cache(maxsize=16)
def supplied_provisions(prompt: str) -> dict[str, str]:
    """Each provision ID the prompt supplies, mapped to its text.

    A provision starts a line with ``[<id>]``; its text runs from there to the next provision line or the end of the
    regulatory-context section, with the first occurrence of an ID winning. ``{}`` when the prompt has no such
    section."""
    bounds = _context_bounds(prompt)
    if bounds is None:
        return {}
    start, end = bounds
    context = prompt[start:end]
    matches = list(wc_views._PROVISION_ID.finditer(context))
    provisions: dict[str, str] = {}
    for index, match in enumerate(matches):
        provision = match.group(1)
        if provision in provisions:
            continue
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(context)
        # A section heading ("## Seção II") ends the provision too, so its "(i)" is never read as the provision's.
        heading = _HEADING.search(context, match.end(), stop)
        if heading:
            stop = heading.start()
        provisions[provision] = context[match.end() : stop].strip()
    return provisions


def valid_provision_id(pid, provisions: dict[str, str]) -> bool:
    """Whether ``pid`` is a listed ID or extends the longest listed parent with its inline ``(a)``/``(b)`` segments."""
    if not isinstance(pid, str):
        return False
    # The prompt writes IDs in brackets ("[cvm175-pg-art1]"); a citation that copies them names the same provision,
    # and fteval matches it, so the brackets are not part of the ID.
    pid = pid.strip()
    if pid.startswith("[") and pid.endswith("]"):
        pid = pid[1:-1].strip()
    if pid in provisions:
        return True
    parts = pid.split("-")
    for count in range(len(parts) - 1, 0, -1):
        parent = "-".join(parts[:count])
        if parent not in provisions:
            continue
        text, position = provisions[parent], 0
        for segment in parts[count:]:
            found = text.find(f"({segment})", position)
            if found < 0:
                return False
            position = found + 1
        return True
    return False


def invalid_provision_ids(finding: dict, prompt: str) -> list[str]:
    """The finding's ``provision_ids`` that are not valid, in order; a non-string entry comes back as its ``repr``.

    An empty list when the prompt has no regulatory-context section: there is nothing to check against."""
    if not isinstance(finding, dict):
        return []
    ids = finding.get("provision_ids")
    if not isinstance(ids, list) or _context_bounds(prompt) is None:
        return []
    provisions = supplied_provisions(prompt)
    return [
        pid if isinstance(pid, str) else repr(pid)
        for pid in ids
        if not valid_provision_id(pid, provisions)
    ]
