"""Conservative, offline alignment of Firecrawl tables to a local PDF page.

The merge deliberately uses the local extraction as the page skeleton.  Only
source lines proven to correspond to rows in a returned table are replaced.
"""

from __future__ import annotations

import html.parser
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class _TableHTMLParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[tuple[str, list[list[str]]]] = []
        self._table: list[list[str]] | None = None
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._raw: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        raw = self.get_starttag_text() or f"<{tag}>"
        if tag == "table":
            self._table, self._raw = [], [raw]
        elif self._table is not None:
            self._raw.append(raw)
            if tag == "tr":
                self._row = []
            elif tag in {"td", "th"} and self._row is not None:
                self._cell = []

    def handle_endtag(self, tag: str) -> None:
        if self._table is None:
            return
        self._raw.append(f"</{tag}>")
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append("".join(self._cell).strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(cell.strip() for cell in self._row):
                self._table.append(self._row)
            self._row = None
        elif tag == "table":
            self.tables.append(("".join(self._raw), self._table))
            self._table = self._row = self._cell = None
            self._raw = []

    def handle_data(self, data: str) -> None:
        if self._table is not None:
            self._raw.append(data)
        if self._cell is not None:
            self._cell.append(data)


class _BBoxTextParser(html.parser.HTMLParser):
    """Collect words from Poppler's local bbox output, without layout guesses."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_word = False
        self.words: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "word":
            self.in_word = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "word":
            self.in_word = False

    def handle_data(self, data: str) -> None:
        if self.in_word:
            self.words.append(data)


@dataclass(frozen=True)
class _Table:
    start: int
    end: int
    raw: str
    rows: tuple[tuple[str, ...], ...]


_PIPE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_WORD = re.compile(
    r"(?:R\$|US\$|\$)?\s*-?\d[\d.,]*(?:\s*%)?|[a-zA-ZÀ-ÿ]+", re.I | re.UNICODE
)
_NUMBER = re.compile(r"(?<!\w)(?:R\$|US\$|\$)?\s*-?\d[\d.,]*(?:\s*%)?(?!\w)", re.I)
_FOOTNOTE = re.compile(r"^\s*(?:\(\d{1,3}\)|[*†‡§])\s+\S")
_MARKER = re.compile(r"\(\s*\d{1,3}\s*\)|[*†‡§]|[⁰¹²³⁴⁵⁶⁷⁸⁹]")


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(re.sub(r"\s+", "", token).casefold() for token in _WORD.findall(value))


def _pipe_rows(block: str) -> tuple[tuple[str, ...], ...]:
    rows = []
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or "|" not in stripped or _PIPE_SEP.match(stripped):
            continue
        cells = tuple(cell.strip() for cell in stripped.strip("|").split("|"))
        if any(cells):
            rows.append(cells)
    return tuple(rows)


def _find_tables(text: str) -> list[_Table]:
    lines = text.splitlines(keepends=True)
    tables: list[_Table] = []
    i = 0
    offset = 0
    while i < len(lines):
        line = lines[i].rstrip("\r\n")
        if "|" in line and i + 1 < len(lines) and _PIPE_SEP.match(lines[i + 1].rstrip("\r\n")):
            start = offset
            j = i
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                j += 1
            raw = "".join(lines[i:j]).rstrip("\r\n")
            tables.append(_Table(start, start + len("".join(lines[i:j])), raw, _pipe_rows(raw)))
            offset += sum(map(len, lines[i:j]))
            i = j
            continue
        offset += len(lines[i])
        i += 1

    # Parse HTML separately; the exact HTML source block is retained for output.
    parser = _TableHTMLParser()
    parser.feed(text)
    search_from = 0
    for raw, rows in parser.tables:
        start = text.find(raw, search_from)
        if start < 0:
            # HTMLParser canonicalizes tags; recover a source range by locating
            # the next table element and its closing tag.
            start = text.lower().find("<table", search_from)
            end = text.lower().find("</table>", start) + len("</table>") if start >= 0 else -1
            if start < 0 or end < len("</table>"):
                continue
            raw = text[start:end]
        end = start + len(raw)
        search_from = end
        tables.append(_Table(start, end, raw, tuple(tuple(r) for r in rows)))
    return sorted(tables, key=lambda table: table.start)


def _row_matches(row: tuple[str, ...], source: str) -> bool:
    expected = _tokens(" ".join(row))
    actual = _tokens(source)
    if not expected or len(expected) < 2:
        return False
    # Replacing a source span is safe only if it has no extra visible tokens.
    if expected != actual:
        return False
    if _MARKER.findall(" ".join(row)) != _MARKER.findall(source):
        return False
    return True


def _candidate_spans(lines: list[str], row: tuple[str, ...]) -> list[tuple[int, int]]:
    spans = []
    for start in range(len(lines)):
        if not lines[start].strip():
            continue
        # Poppler can split a single wide table row across several short
        # layout lines. Exact token equality keeps this expansion safe while
        # accommodating wrapping beyond the common one-to-three-line case.
        for end in range(start + 1, min(len(lines), start + 8) + 1):
            segment = " ".join(line.strip() for line in lines[start:end])
            if _row_matches(row, segment):
                spans.append((start, end))
            # A matching line should not be extended into neighboring prose.
            if end > start + 1 and not lines[end - 1].strip():
                break
    # Prefer the shortest source span that proves the complete row. Longer
    # windows commonly absorb neighboring rows and create false ambiguity.
    return [
        span for span in spans
        if not any(
            other != span and other[0] >= span[0] and other[1] <= span[1]
            for other in spans
        )
    ]


def _align_table(
    local_lines: list[str], rows: tuple[tuple[str, ...], ...], table_no: int, start_floor: int = 0
) -> list[tuple[int, int]]:
    if len(rows) < 2:
        raise ValueError(f"TABLE_TOO_FEW_ROWS: table {table_no} has fewer than two visible rows")
    candidates = [_candidate_spans(local_lines, row) for row in rows]
    if any(not spans for spans in candidates):
        missing = [str(i + 1) for i, spans in enumerate(candidates) if not spans]
        raise ValueError(f"TABLE_ROW_NOT_ALIGNED: table {table_no} returned row(s) {', '.join(missing)} do not align to local text")

    solutions: list[list[tuple[int, int]]] = []

    def search(index: int, previous_end: int, selected: list[tuple[int, int]]) -> None:
        if len(solutions) > 1:
            return
        if index == len(candidates):
            solutions.append(selected.copy())
            return
        for start, end in candidates[index]:
            if start >= previous_end:
                selected.append((start, end))
                search(index + 1, end, selected)
                selected.pop()

    search(0, start_floor, [])
    if not solutions:
        raise ValueError(f"TABLE_ROW_ORDER_MISMATCH: table {table_no} rows cannot be aligned in source order")
    if len(solutions) != 1:
        raise ValueError(f"TABLE_ALIGNMENT_AMBIGUOUS: table {table_no}: ambiguous row alignment (duplicate or repeated source rows)")
    return solutions[0]


def _strong_correspondence(local: str, remote: str) -> bool:
    local_tokens, remote_tokens = _tokens(local), _tokens(remote)
    if not local_tokens or not remote_tokens:
        return not local.strip() and not remote.strip()
    # Repeated words and their order matter: set overlap accepts excerpts.
    if local_tokens != remote_tokens:
        return False
    local_nums = [x.casefold() for x in _NUMBER.findall(local)]
    remote_nums = [x.casefold() for x in _NUMBER.findall(remote)]
    if sorted(local_nums) != sorted(remote_nums):
        return False
    return sorted(_MARKER.findall(local)) == sorted(_MARKER.findall(remote))


def _pdf_geometry_confirms_local(local_text: str, pdf_path: str | Path, page: int) -> bool:
    """Confirm local text against independently extracted words from this PDF page."""
    if page < 1:
        return False
    try:
        result = subprocess.run(
            ["pdftotext", "-bbox-layout", "-f", str(page), "-l", str(page), str(pdf_path), "-"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode:
        return False
    parser = _BBoxTextParser()
    try:
        parser.feed(result.stdout.decode("utf-8", errors="strict"))
    except UnicodeDecodeError:
        return False
    geometry_text = " ".join(parser.words)
    # Exact token sequence preserves every word, numeric punctuation, sign,
    # percent marker, and footnote marker while ignoring line/column wrapping.
    return bool(_tokens(local_text)) and _tokens(local_text) == _tokens(geometry_text)


def _cell_signature(value: str | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Keep cell boundaries and exact visible tokens, including signs/markers."""
    text = value or ""
    return _tokens(text), tuple(_MARKER.findall(text))


def _table_signature(rows: list[list[str | None]]) -> tuple[tuple[tuple[str, ...], ...], ...]:
    """Trim only columns that are empty in every row, preserving coordinates."""
    width = max((len(row) for row in rows), default=0)
    cells = [[_cell_signature(row[i] if i < len(row) else None) for i in range(width)] for row in rows]
    keep = [i for i in range(width) if any(cells[r][i][0] or cells[r][i][1] for r in range(len(cells)))]
    return tuple(tuple(row[i] for i in keep) for row in cells)


def _pdf_table_confirms_cells(
    rows: tuple[tuple[str, ...], ...], pdf_path: str | Path, page_number: int
) -> bool:
    """Require every returned row/cell to match one complete source PDF table."""
    if page_number < 1:
        return False
    try:
        import pdfplumber
    except ImportError:
        return False
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_number > len(pdf.pages):
                return False
            page = pdf.pages[page_number - 1]
            source_tables = [table.extract() for table in page.find_tables()]
    except Exception:
        return False

    returned = _table_signature([list(row) for row in rows])
    if len(returned) < 2 or any(not row or not any(cell[0] or cell[1] for cell in row) for row in returned):
        return False
    # Compare rows and their individual cells. Flattening is unsafe: for example,
    # moving an amount from column 2 to column 3 leaves the same page token stream.
    for table in source_tables:
        source = _table_signature([list(row) for row in table if row])
        if source == returned:
            return True
    return False


def merge_pdf_page(
    local_text: str,
    firecrawl_markdown: str,
    *,
    source_pdf_path: str | Path | None = None,
    source_page: int | None = None,
) -> str:
    """Merge returned table rows into a local PDF page, or raise ``ValueError``.

    Pages without a returned table are held because token correspondence cannot
    prove the source page contains no omitted table. Table approval requires a verified source file and
    physical page, with matching cells extracted from a real source table.
    Callers should flag/wait on ``ValueError``; unqueued pages should bypass
    this function and retain their local text unchanged.
    """
    tables = _find_tables(firecrawl_markdown)
    if not tables:
        raise ValueError("NO_TABLE_CONTENT_MISMATCH: no table returned and visible content does not strongly correspond to local page")

    if source_pdf_path is None or source_page is None:
        raise ValueError("TABLE_SOURCE_GEOMETRY_REQUIRED")
    if not _pdf_table_confirms_cells(tables[0].rows, source_pdf_path, source_page):
        raise ValueError("TABLE_SOURCE_CELLS_UNVERIFIED: table_source_cells_unverified")
    if len(tables) > 1 and not all(
        _pdf_table_confirms_cells(table.rows, source_pdf_path, source_page) for table in tables[1:]
    ):
        raise ValueError("TABLE_SOURCE_CELLS_UNVERIFIED: table_source_cells_unverified")

    local_lines = local_text.splitlines(keepends=True)
    replacements: list[tuple[int, int, str]] = []
    prior_end = 0
    for index, table in enumerate(tables, 1):
        try:
            aligned = _align_table(
                [line.rstrip("\r\n") for line in local_lines], table.rows, index, prior_end
            )
        except ValueError:
            raise
        if aligned[0][0] < prior_end:
            raise ValueError("MULTIPLE_TABLES_ORDER_MISMATCH: returned tables overlap or appear out of source order")
        for (_, previous_end), (next_start, _) in zip(aligned, aligned[1:]):
            if any(line.strip() for line in local_lines[previous_end:next_start]):
                raise ValueError(
                    f"TABLE_INTERSTITIAL_TEXT_AMBIGUOUS: table {index}: footnote/unit placement ambiguous because source text lies between rows"
                )
        # Replace the contiguous proven table span; surrounding page lines stay
        # byte-for-byte intact. Interstitial nonblank text was rejected above.
        start = aligned[0][0]
        end = aligned[-1][1]
        row_ranges = iter(aligned)
        current = next(row_ranges)
        kept: list[str] = []
        for line_no in range(start, end):
            if line_no >= current[1]:
                current = next(row_ranges, (-1, -1))
            if current[0] <= line_no < current[1]:
                continue
        # Whitespace breaks could be a layout clue. Keep them verbatim.
            kept.append(local_lines[line_no])
        newline = "\r\n" if "\r\n" in local_text else "\n"
        replacement = table.raw
        if kept:
            replacement += newline + "".join(kept)
        elif local_lines[end - 1].endswith(("\n", "\r")):
            replacement += newline
        replacements.append((start, end, replacement))
        prior_end = end

    result = local_lines[:]
    for start, end, replacement in reversed(replacements):
        result[start:end] = [replacement]
    return "".join(result)

