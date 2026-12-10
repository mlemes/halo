# SPDX-License-Identifier: Apache-2.0
"""Per-policy input views for White Circle scoring.

White Circle refuses a message over 262,144 bytes and judges an over-long prompt poorly. The review prompt is
mostly regulatory text, so each policy gets the smallest input it can judge: the invented-clause policy reads a
compact prompt (the instructions, an index of provision IDs, and the document) and the unresolved-fact policy reads
the answer alone. ``view_rows`` builds one row per input row for a view, and ``wc_cache.combine`` averages the two
per-policy rewards back onto the original completions.
"""

import re

MAX_MESSAGE_BYTES = 200_000
VIEW_VERSION = "1"
VIEWS = ("compact", "answer_only")
ANSWER_ONLY_STUB = (
    "[The regulatory context and the document are omitted from this prompt. Judge the assistant's answer alone.]"
)

_BR_CONTEXT = "[CONTEXTO REGULATÓRIO]"
_BR_DOCUMENT = "[DOCUMENTO]"
_US_CONTEXT = "[REGULATORY CONTEXT]"
_US_DOCUMENT = "[DOCUMENT]"
_BR_HEADER = (
    "[CONTEXTO REGULATÓRIO — índice: somente os IDs das disposições fornecidas; o texto das regras foi omitido]"
)
_US_HEADER = "[REGULATORY CONTEXT — index: only the IDs of the provisions supplied; the rule text is omitted]"

_PROVISION_ID = re.compile(r"^\[([a-z0-9][a-z0-9.\-]*)\]", re.MULTILINE)


def split_text(text: str, limit: int = MAX_MESSAGE_BYTES) -> list[str]:
    """Cut ``text`` into consecutive non-empty pieces of at most ``limit`` UTF-8 bytes.

    A piece ends right after a newline whenever the bytes fit; a line longer than ``limit`` is cut at a character
    boundary, never inside a multi-byte character. Joining the pieces gives ``text`` back, and text that fits is
    returned whole (an empty string gives ``[""]``)."""
    if limit < 4:
        raise ValueError(f"limit must be at least 4 bytes, got {limit}")
    if not text:
        return [""]
    pieces = []
    remaining = text
    while remaining:
        if len(remaining.encode("utf-8")) <= limit:
            pieces.append(remaining)
            break
        used, end = 0, 0
        while end < len(remaining):
            size = len(remaining[end].encode("utf-8"))
            if used + size > limit:
                break
            used += size
            end += 1
        newline = remaining.rfind("\n", 0, end)
        cut = newline + 1 if newline >= 0 else end
        pieces.append(remaining[:cut])
        remaining = remaining[cut:]
    return pieces


def provision_ids(context: str) -> list[str]:
    """The IDs of lines that start with ``[<id>]``, in first-seen order and without repeats."""
    ids = []
    seen = set()
    for match in _PROVISION_ID.finditer(context):
        provision = match.group(1)
        if provision not in seen:
            seen.add(provision)
            ids.append(provision)
    return ids


def _line_start(text: str, marker: str, after: int = 0) -> int:
    """The offset of the first ``marker`` at a line start at or after ``after``, or -1."""
    match = re.compile(rf"^{re.escape(marker)}", re.MULTILINE).search(text, after)
    return match.start() if match else -1


def _section_markers(text: str) -> tuple[int, int, str]:
    """The context and document marker offsets and the language's header line."""
    for context_marker, document_marker, header in (
        (_BR_CONTEXT, _BR_DOCUMENT, _BR_HEADER),
        (_US_CONTEXT, _US_DOCUMENT, _US_HEADER),
    ):
        # Markers count only at a line start, so an inline mention in the instructions is not a section.
        start = _line_start(text, context_marker)
        anywhere = _line_start(text, document_marker)
        if start < 0 and anywhere < 0:
            continue
        if start < 0 or anywhere < 0:
            raise ValueError(f"the prompt has only one of {context_marker} and {document_marker}")
        end = _line_start(text, document_marker, start)
        if end < 0:
            raise ValueError(f"{document_marker} precedes {context_marker}")
        return start, end, header
    raise ValueError("the prompt has neither a Brazilian nor a U.S. regulatory-context section")


def compact_text(text: str) -> str:
    """The prompt with the context section replaced by an index of its provision IDs.

    Everything before the context marker is kept, then a header line and one ``[<id>]`` line per provision, then the
    document section from its marker to the end, verbatim. No rule text survives."""
    start, end, header = _section_markers(text)
    ids = "".join(f"[{provision}]\n" for provision in provision_ids(text[start:end]))
    return text[:start] + header + "\n" + ids + "\n" + text[end:]


def view_prompt(prompt: list[dict], view: str) -> list[dict]:
    """The prompt as one policy sees it; the input is never mutated."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}; expected one of {VIEWS}")
    if (
        not isinstance(prompt, list)
        or len(prompt) != 1
        or not isinstance(prompt[0], dict)
        or prompt[0].get("role") != "user"
        or not isinstance(prompt[0].get("content"), str)
    ):
        raise ValueError("prompt must be a list of exactly one user message with string content")
    if view == "answer_only":
        return [{"role": "user", "content": ANSWER_ONLY_STUB}]
    return [{"role": "user", "content": piece} for piece in split_text(compact_text(prompt[0]["content"]))]


def view_rows(rows: list[dict], view: str) -> list[dict]:
    """One new row per input row, in order, carrying that row's index and the view's prompt."""
    return [
        {
            "case_id": row.get("case_id"),
            "row_index": index,
            "prompt": view_prompt(row["prompt"], view),
            "completions": row["completions"],
        }
        for index, row in enumerate(rows)
    ]
