"""Recover a physical PDF page as Markdown with source-ruled HTML tables."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import file_digest, sha256
from html import escape
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Iterable

Box = tuple[float, float, float, float]
Word = dict[str, Any]
REVISION = "pdf-ruled-v1"
RULED_SETTINGS = {"snap_tolerance": 1, "join_tolerance": 1, "intersection_tolerance": 1}
# Text must stay within the snapped cell, apart from slight glyph overhang.
BOUNDARY_SLACK = 0.75
LINE_SLOP = 3
NUMBER = re.compile(r"[\d−+%‰]|(?<!\w)-(?!\w)")
VALUE = re.compile(
    r"(?:[+−-]?\s*(?:R\$|\$|€)?\s*\d+(?:[.,]\d+)*\s*[%‰]?"
    r"|\(\s*\d+(?:[.,]\d+)*\s*[%‰]?\s*\))"
)


class UncertainPage(ValueError):
    """The page cannot be returned as final Markdown."""


@dataclass
class Cell:
    box: Box
    row: int
    column: int
    rowspan: int
    colspan: int
    words: list[Word] = field(default_factory=list)


@dataclass
class Grid:
    box: Box
    xs: list[float]
    ys: list[float]
    cells: list[Cell]
    method: str = "ruled"
    left: list[Word] = field(default_factory=list)
    right: list[Word] = field(default_factory=list)


def _box(word: Word) -> Box:
    return word["x0"], word["top"], word["x1"], word["bottom"]


def _bounds(words: list[Word]) -> Box:
    return (min(w["x0"] for w in words), min(w["top"] for w in words),
            max(w["x1"] for w in words), max(w["bottom"] for w in words))


def _intersects(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _contains_word(outer: Box, word: Box) -> bool:
    # Font boxes include space for descenders even when the glyph has none.
    y_slack = min(1.1, (word[3] - word[1]) / 10)
    return (outer[0] - BOUNDARY_SLACK <= word[0] and outer[1] - y_slack <= word[1]
            and outer[2] + BOUNDARY_SLACK >= word[2] and outer[3] + y_slack >= word[3])


def _center_inside(box: Box, inside: Box) -> bool:
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return inside[0] < x < inside[2] and inside[1] < y < inside[3]


def _make_grid(table: Any) -> Grid:
    xs = sorted({x for cell in table.cells for x in cell[::2]})
    ys = sorted({y for cell in table.cells for y in cell[1::2]})
    x_index = {x: i for i, x in enumerate(xs)}
    y_index = {y: i for i, y in enumerate(ys)}
    covered = set()
    cells = []
    for box in table.cells:
        x0, y0, x1, y1 = box
        col, row = x_index[x0], y_index[y0]
        end_col, end_row = x_index[x1], y_index[y1]
        slots = {(r, c) for r in range(row, end_row) for c in range(col, end_col)}
        if not slots or covered & slots:
            raise UncertainPage("overlapping_grid_cells")
        covered.update(slots)
        cells.append(Cell(box, row, col, end_row - row, end_col - col))
    if len(covered) != (len(xs) - 1) * (len(ys) - 1):
        raise UncertainPage("incomplete_grid")
    return Grid(table.bbox, xs, ys, sorted(cells, key=lambda c: (c.row, c.column)))


def _lines(words: Iterable[Word]) -> list[list[Word]]:
    lines: list[list[Word]] = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if not lines or word["top"] - lines[-1][0]["top"] > LINE_SLOP:
            lines.append([])
        lines[-1].append(word)
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def _line_text(words: Iterable[Word]) -> list[str]:
    return [" ".join(w["text"] for w in line) for line in _lines(words)]


def _tokens(text: str) -> Counter[str]:
    return Counter(unicodedata.normalize("NFC", text).split())


def _verify_local(words: list[Word], local_text: str) -> str:
    source_lines = _line_text(words)
    source_tokens = _tokens("\n".join(source_lines))
    local_tokens = _tokens(local_text)
    if source_tokens and source_tokens == local_tokens:
        return "exact_token_multiset"

    # Extractors sometimes split a typographic word differently. A complete
    # physical line must still match in character order, and every token
    # containing a numeral or a financial sign must retain its boundaries.
    def line_signatures(lines: Iterable[str]) -> Counter[str]:
        return Counter("".join(unicodedata.normalize("NFC", line).split())
                       for line in lines if line.strip())

    if (source_tokens and {t: n for t, n in source_tokens.items() if NUMBER.search(t)}
            == {t: n for t, n in local_tokens.items() if NUMBER.search(t)}):
        if line_signatures(source_lines) == line_signatures(local_text.splitlines()):
            return "exact_line_characters_and_numeric_tokens"
        if "".join(unicodedata.normalize("NFC", " ".join(source_lines)).split()) == "".join(
                unicodedata.normalize("NFC", local_text).split()):
            return "exact_ordered_characters_and_numeric_tokens"
    raise UncertainPage("local_source_text_mismatch")


def _own_word(grid: Grid, word: Word) -> None:
    box = _box(word)
    candidates = [c for c in grid.cells if _center_inside(box, c.box)]
    if len(candidates) != 1 or not _contains_word(candidates[0].box, box):
        raise UncertainPage("word_crosses_cell_boundary")
    if any(not _center_inside(_box(ch), candidates[0].box)
           for ch in word["chars"] if ch["text"].strip()):
        raise UncertainPage("word_crosses_cell_boundary")
    candidates[0].words.append(word)


def _confirmed_table(grid: Grid) -> bool:
    # A border around prose or around a single section-title strip is weak
    # evidence. Require co-occurring populated cells in separate columns,
    # including cells whose rowspan applies to the current row.
    if len(grid.ys) < 3 or len(grid.xs) < 3:
        return False
    rows = Counter()
    for cell in grid.cells:
        if cell.words:
            rows.update(range(cell.row, cell.row + cell.rowspan))
    return sum(count >= 2 for count in rows.values()) >= 2


def _grid_regions(tables: list[Any], words: list[Word]) -> list[Grid]:
    grids = []
    for table in sorted(tables, key=lambda t: (t.bbox[1], t.bbox[0])):
        # A narrow decorative box wholly inside a cell has no independent
        # column geometry. Its text is owned by the surrounding cell.
        if len({x for b in table.cells for x in b[::2]}) == 2:
            continue
        grid = _make_grid(table)
        for word in words:
            box = _box(word)
            if _center_inside(box, grid.box):
                _own_word(grid, word)
            elif _intersects(box, grid.box):
                raise UncertainPage("word_crosses_table_boundary")
        if _confirmed_table(grid):
            grids.append(grid)
        elif len({(c.column, c.colspan) for c in grid.cells if c.words}) > 1:
            raise UncertainPage("unconfirmed_grid_structure")

    if not grids:
        raise UncertainPage("no_confirmed_ruled_table")
    for before, after in zip(grids, grids[1:]):
        if before.box[3] > after.box[1]:
            raise UncertainPage("overlapping_table_bands")
    return grids


def _bold(words: Iterable[Word]) -> bool:
    return all("bold" in ch["fontname"].lower() for word in words for ch in word["chars"])


def _column_runs(line: list[Word]) -> list[list[Word]]:
    runs: list[list[Word]] = []
    for word in line:
        if not runs or word["x0"] - runs[-1][-1]["x1"] >= 14:
            runs.append([])
        runs[-1].append(word)
    return runs


def _stable_value_anchor(boxes: list[Box]) -> bool:
    starts = [box[0] for box in boxes]
    ends = [box[2] for box in boxes]
    return min(max(starts) - min(starts), max(ends) - min(ends)) <= 1


def _aligned_grids(page: Any, words: list[Word]) -> list[Grid]:
    """Recognize isolated, headed forms with repeated label/value anchors."""
    lines = _lines(words)
    rows = [_column_runs(line) for line in lines]
    boxes = [_bounds(line) for line in lines]
    texts = [[" ".join(w["text"] for w in run) for run in row] for row in rows]
    grids = []
    for start, header in enumerate(rows):
        ncols = len(header)
        if ncols < 2 or not _bold(lines[start]):
            continue
        if not all(len(run) <= 6 and any(c.isalpha() for c in text)
                   and not VALUE.fullmatch(text) for run, text in zip(header, texts[start])):
            continue
        end = start + 1
        while end < len(rows) and len(rows[end]) == ncols:
            label, *values = texts[end]
            if (len(rows[end][0]) > 12 or not any(c.isalpha() for c in label)
                    or not all(VALUE.fullmatch(value) for value in values)):
                break
            end += 1
        if end - start < 4:
            continue
        pitch = [boxes[i + 1][1] - boxes[i][1] for i in range(start, end - 1)]
        if min(pitch) < 8 or max(pitch) - min(pitch) > 2:
            continue
        if (start > 0 and boxes[start][1] - boxes[start - 1][1] < 1.5 * max(pitch)
                or end < len(boxes) and boxes[end][1] - boxes[end - 1][1] < 1.5 * max(pitch)):
            continue
        columns = list(zip(*rows[start:end]))
        column_boxes = [[_bounds(run) for run in column] for column in columns]
        if not all(_stable_value_anchor(column[1:]) for column in column_boxes):
            continue
        lefts = [min(b[0] for b in column) for column in column_boxes]
        rights = [max(b[2] for b in column) for column in column_boxes]
        gutters = list(zip(rights[:-1], lefts[1:]))
        if any(right - left < 14 for left, right in gutters):
            continue
        band = boxes[start:end]
        box = lefts[0], band[0][1], rights[-1], band[-1][3]
        # A broken ruled grid must not be flattened by the alignment proof.
        if any(box[0] < e["x1"] and e["x0"] < box[2]
               and box[1] < e["bottom"] and e["top"] < box[3] for e in page.edges):
            continue
        if any(before[3] >= after[1] for before, after in zip(band, band[1:])):
            continue
        xs = [box[0], *((left + right) / 2 for left, right in gutters), box[2]]
        ys = [box[1], *((a[3] + b[1]) / 2 for a, b in zip(band, band[1:])), box[3]]
        cells = [
            Cell((xs[c], ys[r], xs[c + 1], ys[r + 1]), r, c, 1, 1, run)
            for r, row in enumerate(rows[start:end]) for c, run in enumerate(row)
        ]
        grids.append(Grid(box, xs, ys, cells, method="aligned_value_form"))
    return grids


def _ambiguous_prose(words: list[Word]) -> bool:
    corridors: list[tuple[float, float, int]] = []
    previous_top = float("-inf")
    for line in _lines(words):
        top = min(w["top"] for w in line)
        gaps = [(a["x1"], b["x0"]) for a, b in zip(line[1:-2], line[2:-1])
                if b["x0"] - a["x1"] >= 24]
        ongoing = []
        if top - previous_top <= 25:
            for left, right in gaps:
                for old_left, old_right, rows in corridors:
                    overlap = max(left, old_left), min(right, old_right)
                    if overlap[1] - overlap[0] >= 18:
                        if rows == 2:
                            return True
                        ongoing.append((*overlap, rows + 1))
        corridors = [(left, right, 1) for left, right in gaps] + ongoing
        previous_top = top
    return False


def _layout_outside(grids: list[Grid], words: list[Word]) -> list[list[Word]]:
    bands: list[list[Word]] = [[] for _ in range(len(grids) + 1)]
    cell_words = {id(word) for grid in grids for cell in grid.cells for word in cell.words}
    for word in words:
        if id(word) in cell_words:
            continue
        center_y = (word["top"] + word["bottom"]) / 2
        for i, grid in enumerate(grids):
            x0, top, x1, bottom = grid.box
            if center_y < top:
                bands[i].append(word)
                break
            if center_y <= bottom:
                if word["x1"] <= x0:
                    grid.left.append(word)
                elif word["x0"] >= x1:
                    grid.right.append(word)
                else:
                    raise UncertainPage("ambiguous_outside_order")
                break
        else:
            bands[-1].append(word)
    for region in [*bands, *(side for grid in grids for side in (grid.left, grid.right))]:
        if _ambiguous_prose(region):
            raise UncertainPage("ambiguous_outside_order")
    return bands


def _header_rows(grid: Grid) -> set[int]:
    rows: set[int] = set()
    for row in range(len(grid.ys) - 2):
        populated = [c for c in grid.cells if c.row == row and c.words]
        if not populated or any(c.rowspan != 1 for c in populated):
            break
        if not all(_bold(c.words)
                   and any(ch.isalpha() for w in c.words for ch in w["text"])
                   for c in populated):
            break
        # A sole populated position spanning only part of the top row is
        # insufficient to assign column-header semantics.
        if len(populated) == 1 and populated[0].colspan != len(grid.xs) - 1:
            break
        rows.add(row)
    return rows


def _escaped_lines(words: list[Word]) -> str:
    return "<br>".join(escape(line, quote=False) for line in _line_text(words))


def _render_table(grid: Grid) -> tuple[str, dict[str, Any]]:
    header = _header_rows(grid)
    lines = ["<table>", "<tbody>"]
    provenance: list[dict[str, Any]] = []
    rows = defaultdict(list)
    for cell in grid.cells:
        rows[cell.row].append(cell)
    for row in range(len(grid.ys) - 1):
        lines.append("<tr>")
        for cell in rows[row]:
            tag = "th" if row in header else "td"
            attrs = ""
            if cell.rowspan > 1:
                attrs += f' rowspan="{cell.rowspan}"'
            if cell.colspan > 1:
                attrs += f' colspan="{cell.colspan}"'
            lines.append(f"<{tag}{attrs}>{_escaped_lines(cell.words)}</{tag}>")
            provenance.append({
                "row": row, "column": cell.column, "rowspan": cell.rowspan,
                "colspan": cell.colspan, "bbox": cell.box, "words": len(cell.words),
                "header": tag == "th",
            })
        lines.append("</tr>")
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines), {"method": grid.method, "bbox": grid.box, "x_edges": grid.xs,
                              "y_edges": grid.ys, "cells": provenance}


def _recover(page: Any, local_text: str, provenance: dict[str, Any]) -> str:
    tables = page.find_tables(RULED_SETTINGS)
    provenance["detected_grids"] = len(tables)
    provenance["ruled_settings"] = RULED_SETTINGS.copy()
    visible_chars = [c for c in page.chars if c["text"].strip()]
    if any(not c["upright"] for c in visible_chars):
        raise UncertainPage("rotated_source_text")
    words = page.extract_words(return_chars=True)
    if Counter(map(id, visible_chars)) != Counter(
            id(c) for w in words for c in w["chars"] if c["text"].strip()):
        raise UncertainPage("unassigned_source_characters")
    provenance["source_words"] = len(words)
    grids = _grid_regions(tables, words) if tables else _aligned_grids(page, words)
    if not grids:
        raise UncertainPage("no_ruled_grid")
    provenance["local_check"] = _verify_local(words, local_text)
    bands = _layout_outside(grids, words)
    partitioned = [w for band in bands for w in band]
    for grid in grids:
        partitioned.extend(grid.left)
        partitioned.extend(grid.right)
        partitioned.extend(w for cell in grid.cells for w in cell.words)
    if Counter(map(id, partitioned)) != Counter(map(id, words)):
        raise UncertainPage("nonexclusive_text_ownership")

    chunks = []
    blocks: list[dict[str, Any]] = []

    def add(content: str, kind: str, detail: dict[str, Any]) -> None:
        anchor = f"pdf-page-{provenance['physical_page']}-block-{len(blocks) + 1}"
        blocks.append({"anchor": anchor, "kind": kind, **detail})
        chunks.append(f"<!-- {anchor} -->\n\n{content}")

    def add_prose(prose: list[Word], position: str) -> None:
        if prose:
            add(f"<p>{_escaped_lines(prose)}</p>", "prose",
                {"position": position, "bbox": _bounds(prose), "words": len(prose)})

    for i, grid in enumerate(grids):
        add_prose(bands[i], "above" if i == 0 else "between")
        add_prose(grid.left, "beside_left")
        content, detail = _render_table(grid)
        add(content, "table", detail)
        add_prose(grid.right, "beside_right")
    add_prose(bands[-1], "below")
    provenance["blocks"] = blocks
    return "\n\n".join(chunks) + "\n"


def recover_pdf_page(pdf_path: str | Path, page: int, local_text: str) -> dict[str, Any]:
    """Per-page builder entry point using an original PDF and 1-based physical page.

    A 'ready' result contains Markdown and coordinate provenance in PDF points
    (origin at the upper left). A 'held' result has a machine-readable reason
    and no Markdown. Pass the builder's independently hash-verified original.
    """
    import pdfplumber
    from pdfminer.pdfexceptions import PDFException
    from pdfminer.psparser import PSException

    path = Path(pdf_path)
    provenance = {
        "revision": REVISION, "pdfplumber": pdfplumber.__version__, "physical_page": page,
        "local_text_sha256": sha256(local_text.encode("utf-8")).hexdigest(),
    }
    try:
        with path.open("rb") as source:
            provenance["pdf_sha256"] = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            with pdfplumber.open(source) as pdf:
                if not 1 <= page <= len(pdf.pages):
                    raise UncertainPage("physical_page_out_of_range")
                markdown = _recover(pdf.pages[page - 1], local_text, provenance)
    except UncertainPage as exc:
        return {"status": "held", "reason": str(exc), "markdown": None, "provenance": provenance}
    except (OSError, PDFException, PSException):
        return {"status": "held", "reason": "pdf_unreadable", "markdown": None,
                "provenance": provenance}
    return {"status": "ready", "reason": None, "markdown": markdown, "provenance": provenance}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--page", type=int, required=True, help="1-based physical page")
    parser.add_argument("--local-text", type=Path, required=True, help="local UTF-8 page text")
    args = parser.parse_args()
    try:
        local_text = args.local_text.read_bytes().decode("utf-8")
    except (OSError, UnicodeError):
        parser.error("local text must be a readable UTF-8 file")
    try:
        result = recover_pdf_page(args.pdf, args.page, local_text)
    except ModuleNotFoundError as exc:
        if exc.name != "pdfplumber":
            raise
        parser.error("install the pinned dependency from dataset/requirements-local.txt")
    json.dump(result, sys.stdout, ensure_ascii=False)
    print()
    return 0 if result["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
