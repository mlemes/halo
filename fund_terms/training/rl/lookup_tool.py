# SPDX-License-Identifier: Apache-2.0
"""The single ``lookup`` tool: provisions by ID, document evidence by verbatim quote.

A real case prompt tags only the rules of the regulatory context with ``[provision-id]``; the
filing after ``[DOCUMENTO]`` / ``[DOCUMENT]`` is raw Markdown with no bracket tags, and gold
``clause_id`` / ``document_evidence_ids`` are free slugs that never appear in the prompt. So the
tool resolves a provision ID to its rule text and resolves document evidence by searching the
document for a verbatim quote, never by a clause tag.
"""

import json
import re
import unicodedata

import _paths  # noqa: F401
from task_score import case_prompt

TOOL_NAME = "lookup"

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Return the exact text, source and review date of one provision of the regulatory context, "
            "or the passage of the document that contains a verbatim quote. Give exactly one of id and quote."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": (
                        "Provision ID of the regulatory context, bracketed or not, for example "
                        "cvm175-pg-art40-inc1. Returns the rule text verbatim."
                    ),
                },
                "quote": {
                    "type": "string",
                    "description": (
                        "Verbatim wording from the document, at least 12 characters (whitespace and NFKC "
                        "normalized for matching). Returns the paragraph containing it, its location and "
                        "the document source."
                    ),
                },
            },
            "anyOf": [{"required": ["id"]}, {"required": ["quote"]}],
        },
    },
}

CONTEXT_MARKERS = ("[CONTEXTO REGULATÓRIO]", "[REGULATORY CONTEXT]")
DOCUMENT_MARKERS = ("[DOCUMENTO]", "[DOCUMENT]")

QUOTE_MIN_CHARS = 12
DOCUMENT_SOURCE_FALLBACK = "document"

# Tag IDs carry no spaces, so the document's checkbox noise ("[ X ] Aprovado") never matches.
_TAG = re.compile(r"^\[([A-Za-z0-9][A-Za-z0-9._:/-]*)\]\s*(.*)$")
# A bracketed line that is not a tag: checkbox noise, dropped so it cannot glue onto a clause.
_BRACKETED = re.compile(r"^\[[^\]]*\]")
_REVIEW_DATE = re.compile(r"(?:Data de revisão|Review date)\s*:\s*(\d{4}-\d{2}-\d{2})")
# The prompt template ends with the review date after the filing (casegen prompts.py): it is the prompt's own line,
# not document evidence, so it is cut from the searchable document text.
_DATE_TRAILER = re.compile(r"\n*[ \t]*(?:Data de revisão|Review date)[ \t]*:[ \t]*\d{4}-\d{2}-\d{2}[ \t]*\s*\Z")
_WHITESPACE = re.compile(r"\s+")


class Packet(dict):
    """Rule ID -> rule entry, plus the document the quote search runs over.

    It stays a plain ``dict`` of rule entries (JSON-serializable, ID lookups unchanged) and carries
    the document's text, source and date as an attribute, so ``build_packet`` keeps one argument.
    """

    document: "Document | None" = None


class Document:
    """The case document: its exact text after the document marker, its source, its date."""

    def __init__(self, text: str, source: str, date: str | None) -> None:
        self.text = text
        self.source = source
        self.date = date


def _sections(prompt: str) -> tuple[list[str], str]:
    """Lines of the rules and the exact text of the document, split at their marker lines."""
    lines = prompt.splitlines(keepends=True)
    starts: list[int] = []
    offset = 0
    for line in lines:
        starts.append(offset)
        offset += len(line)
    context = document = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if context is None and stripped in CONTEXT_MARKERS:
            context = index
        elif document is None and stripped in DOCUMENT_MARKERS and (context is None or index > context):
            document = index
            break
    rules = lines[(context + 1) if context is not None else 0 : document if document is not None else len(lines)]
    if document is None:
        return rules, ""
    text = prompt[starts[document] + len(lines[document]) :]
    return rules, _DATE_TRAILER.sub("", text)


def _source(rules: list[str]) -> str:
    """The ruleset header and its version line, the provenance every rule entry carries."""
    header = version = None
    for line in rules:
        stripped = line.strip()
        if header is None and stripped.startswith("# Ruleset"):
            header = stripped
        elif version is None and stripped.startswith("[") and stripped.endswith("]") and "versão:" in stripped:
            version = stripped
        if header and version:
            break
    return "\n".join(part for part in (header, version) if part)


def _paragraphs(lines: list[str]) -> list[tuple[str, str]]:
    """``[id] text`` paragraphs, continuation lines kept on their own line; a blank line or a
    heading ends one."""
    paragraphs: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            current = None
            continue
        match = _TAG.match(stripped)
        if match:
            current = [match.group(2)]
            paragraphs.append((match.group(1), current))
        elif _BRACKETED.match(stripped):
            continue
        elif current is not None:
            current.append(stripped)
    return [(tag, "\n".join(parts)) for tag, parts in paragraphs]


def _document_source(text: str) -> str:
    """The document's leading HTML comment line, or ``"document"`` when the filing has none."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            return stripped
        break
    return DOCUMENT_SOURCE_FALLBACK


def build_packet(case: dict) -> Packet:
    """Rule ID -> entry for the case's rules, with the case document attached for quote searches."""
    prompt = case_prompt(case)
    rules, document_text = _sections(prompt)
    dates = _REVIEW_DATE.findall(prompt)
    date = case.get("review_date") or (dates[-1] if dates else None)  # the trailer is the last such line
    packet = Packet()
    packet.document = Document(document_text, _document_source(document_text), date)
    source = _source(rules)
    for tag, text in _paragraphs(rules):
        packet.setdefault(tag, {"id": tag, "kind": "rule", "text": text, "source": source, "date": date})
    return packet


def _normalize_id(value) -> str:
    text = "" if value is None else str(value).strip()
    if len(text) >= 2 and text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return text


def lookup(packet: dict[str, dict], id) -> dict:
    """One rule by ID, bracketed or not; a miss echoes the ID as asked.

    Document tags are not indexed: a ``[c-1]`` that happens to sit in the filing is a miss, so
    document evidence is reached with a quote.
    """
    entry = packet.get(_normalize_id(id))
    if entry is None:
        return {"found": False, "id": id, "error": "not_found"}
    return {
        "found": True,
        "id": entry["id"],
        "kind": entry["kind"],
        "text": entry["text"],
        "source": entry["source"],
        "date": entry["date"],
    }


def _normalize_with_map(text: str) -> tuple[str, list[int], list[int]]:
    """NFKC + whitespace-collapsed text, with the original start and end offset of every character.

    Normalization can expand one source character and shrink a whitespace run, so the map is what
    turns a match in the normalized text back into the original span.
    """
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index].isspace():
            run_end = index
            while run_end < length and text[run_end].isspace():
                run_end += 1
            out.append(" ")
            starts.append(index)
            ends.append(run_end)
            index = run_end
            continue
        for char in unicodedata.normalize("NFKC", text[index]):
            out.append(char)
            starts.append(index)
            ends.append(index + 1)
        index += 1
    return "".join(out), starts, ends


def _normalize_quote(quote: str) -> str:
    """The quote under the same per-character NFKC transform the document gets, whitespace collapsed."""
    expanded = "".join(unicodedata.normalize("NFKC", char) for char in quote)
    return _WHITESPACE.sub(" ", expanded).strip()


def _blocks(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every blank-line-delimited block of the document text."""
    blocks: list[tuple[int, int]] = []
    current: list[int] | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        if not line.strip():
            if current is not None:
                blocks.append((current[0], current[1]))
                current = None
            continue
        current = [start, offset] if current is None else [current[0], offset]
    if current is not None:
        blocks.append((current[0], current[1]))
    return blocks


def _paragraph_of(blocks: list[tuple[int, int]], offset: int) -> int:
    for index, (start, end) in enumerate(blocks):
        if start <= offset < end:
            return index
    return len(blocks) - 1 if blocks else 0


def lookup_quote(packet: dict[str, dict], quote) -> dict:
    """The document paragraph that contains ``quote`` (whitespace/NFKC-normalized), or a miss.

    The quote must appear verbatim (case included). The returned passage is the original text of
    the blank-line-delimited block(s) the quote touches, line breaks untouched, so a finding can quote it back.
    """
    document = getattr(packet, "document", None)
    normalized_quote = _normalize_quote(quote)
    if len(normalized_quote) < QUOTE_MIN_CHARS:
        return {"found": False, "quote": quote, "error": "quote_too_short"}
    if document is None or not document.text:
        return {"found": False, "quote": quote, "error": "not_found"}
    normalized_text, starts, ends = _normalize_with_map(document.text)
    matches = 0
    found_at = normalized_text.find(normalized_quote)
    scan = found_at
    while scan != -1:
        matches += 1
        scan = normalized_text.find(normalized_quote, scan + len(normalized_quote))
    if found_at == -1:
        return {"found": False, "quote": quote, "error": "not_found"}
    char_start = starts[found_at]
    char_end = ends[found_at + len(normalized_quote) - 1]
    blocks = _blocks(document.text)
    paragraph = _paragraph_of(blocks, char_start)
    # A quote that runs across blank lines returns every block it touches, so the reply holds the whole quote.
    last = _paragraph_of(blocks, max(char_start, char_end - 1))
    block_start = blocks[paragraph][0] if blocks else char_start
    block_end = blocks[last][1] if blocks else char_end
    return {
        "found": True,
        "kind": "document",
        "quote": quote,
        "passage": document.text[block_start:block_end].rstrip("\n"),
        "location": {
            "paragraph": paragraph,
            "paragraph_end": last,
            "line": document.text.count("\n", 0, char_start) + 1,
            "char_start": char_start,
            "char_end": char_end,
        },
        "matches": matches,
        "source": document.source,
        "date": document.date,
    }


def execute_tool_call(packet: dict[str, dict], arguments: str) -> str:
    """Run one model tool call; ``arguments`` is the JSON the model emitted, the reply is JSON too.

    Exactly one of ``id`` and ``quote`` must be given, as a string; anything else is bad_arguments.
    """
    bad = json.dumps({"found": False, "id": None, "error": "bad_arguments"}, ensure_ascii=False)
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return bad
    if not isinstance(parsed, dict):
        return bad
    given = [key for key in ("id", "quote") if key in parsed]
    if len(given) != 1 or not isinstance(parsed[given[0]], str):
        return bad
    if given[0] == "id":
        return json.dumps(lookup(packet, parsed["id"]), ensure_ascii=False)
    return json.dumps(lookup_quote(packet, parsed["quote"]), ensure_ascii=False)
