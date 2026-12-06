#!/usr/bin/env python3
"""Offline Step 2: extract local source prose and identify PDF table pages.

This is intentionally a local-only processor.  It reads an existing source
manifest and the original files already materialised beside it, extracts PDF
page prose with Poppler, and uses local layout evidence to queue only PDF pages
that need structured table extraction.  HTML and DOCX tables are read directly
from their markup.  Nothing is fetched and no markup is executed.

Output is a content-addressed, resumable cache.  ``queue.json`` is the
machine-readable aggregate; ``documents/<cache-key>.json`` holds each source's
page decisions and ``pages/<cache-key>/`` holds the extracted page text.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import html.parser
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

PROCESSOR_REVISION = "local-step2-2026-12-04.2"
PARSER_REVISIONS = {"html": "sec-html-1", "text": "sec-text-1"}
SCHEMA_VERSION = 1
HASH_RE = re.compile(r"[0-9a-f]{64}")
TEXT_EXTENSIONS = {"pdf", "htm", "html", "docx", "txt", "text"}
FORMAT_ALIASES = {"htm": "html", "html": "html", "txt": "text", "text": "text"}
BLOCK_TAGS = {
    "address", "article", "br", "caption", "div", "footer", "h1", "h2", "h3",
    "h4", "h5", "h6", "header", "li", "p", "section", "table", "tr", "td",
    "th", "ul", "ol",
}
NUMBER_RE = re.compile(
    r"(?:R\$|US\$|\$)?\s*\d[\d.,]*\s*%?"
    r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    r"|\bD[+-]?\d+\b",
    re.IGNORECASE,
)
MARKER_RE = re.compile(r"\(\d{1,2}\)|[*†‡§]")
FOOTNOTE_LINE_RE = re.compile(r"^\s*(?:\(\d{1,2}\)|[*†‡§])\s*\S")
CONTINUATION_RE = re.compile(r"\b(?:continua(?:ção|do)?|continued|continuation)\b", re.IGNORECASE)
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

DEFAULT_CONFIG: dict[str, Any] = {
    "pdf": {
        "text_command": "pdftotext",
        "text_mode": "layout",
        "table_detector": "pdfplumber-lines-text-v1",
        "min_table_rows": 2,
        "min_numeric_rows": 2,
        "min_cell_gap_pt": 12.0,
        "gap_height_factor": 1.2,
        "scan_max_chars": 80,
        "scan_max_words": 12,
        "ocr_dpi": 200,
    },
    "html": {"parser": "stdlib-html.parser", "table_detector": "dom-structure"},
    "docx": {"parser": "stdlib-zipfile-elementtree", "table_detector": "document-structure"},
    "routing": {"pdf_tables_only": True, "include_footnote_companions": True},
}


class InputError(ValueError):
    """The input manifest or command line is not usable."""


class SourceError(ValueError):
    """A declared source cannot be resolved to the expected physical bytes."""


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_cache_key(config_sha: str, source_sha: str, country: str, source_id: str, fmt: str) -> str:
    parts = [PROCESSOR_REVISION, config_sha, source_sha, country, source_id]
    if fmt in PARSER_REVISIONS:
        parts.append(PARSER_REVISIONS[fmt])
    return digest("\0".join(parts).encode("utf-8"))


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def pdf_tool_versions(ocr: bool) -> dict[str, str]:
    """Probe once per run, before workers start; missing tools remain observable."""
    try:
        plumber = importlib.metadata.version("pdfplumber")
    except importlib.metadata.PackageNotFoundError:
        plumber = "unavailable"
    versions = {"pdfplumber": plumber}
    commands = ["pdfinfo", "pdftotext"] + (["pdftoppm", "tesseract"] if ocr else [])
    for command in commands:
        try:
            result = subprocess.run([command, "-v" if command != "tesseract" else "--version"],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
            output = (result.stdout + result.stderr).decode("utf-8", errors="replace").strip()
            versions[command] = output.splitlines()[0] if result.returncode == 0 and output else "unavailable"
        except (OSError, subprocess.TimeoutExpired):
            versions[command] = "unavailable"
    return versions


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path.resolve())


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def clean_text(value: str) -> str:
    value = value.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [line.rstrip() for line in value.split("\n")]
    text = "\n".join(lines).strip()
    while "\n\n\n\n" in text:
        text = text.replace("\n\n\n\n", "\n\n\n")
    return text


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, re.UNICODE))


def decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def run_command(command: list[str], *, timeout: int = 900, text: bool = False) -> str | bytes:
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"required command not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"command timed out after {timeout}s: {' '.join(command[:3])}") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command[:3])}: {detail[:300]}"
        )
    return result.stdout.decode("utf-8", errors="replace") if text else result.stdout


# ---------------------------------------------------------------------------
# Source manifests and physical resolution


def manifest_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_dir():
        path = path / "manifest.json"
    if not path.is_file():
        raise InputError(f"source manifest not found: {path}")
    return path.resolve()


def infer_batch_root(path: Path) -> Path:
    for parent in (path.parent, *path.parents):
        if parent.name == "batch":
            return parent
    return path.parent


def infer_country(doc: dict[str, Any], path: Path) -> str | None:
    value = doc.get("country") or doc.get("jurisdiction")
    if value:
        return str(value).upper()
    lowered = [part.lower() for part in path.parts]
    if "br" in lowered or "brazil" in lowered:
        return "BR"
    if "us" in lowered or "united-states" in lowered:
        return "US"
    return None


def source_format(doc: dict[str, Any], path: Path) -> str:
    declared = str(doc.get("format") or "").lower().lstrip(".")
    if declared:
        return FORMAT_ALIASES.get(declared, declared)
    suffix = path.suffix.lower().lstrip(".")
    return FORMAT_ALIASES.get(suffix, suffix)


def source_identity(doc: dict[str, Any], sha256: str) -> str:
    for key in ("document_id", "accessionNumber", "filing_id", "id_doc"):
        value = doc.get(key)
        if value not in (None, ""):
            return str(value)
    return sha256


def path_candidates(doc: dict[str, Any], manifest: Path, batch_root: Path) -> list[Path]:
    roots = [manifest.parent, batch_root]
    source_manifest = doc.get("source_manifest")
    if source_manifest:
        source_root = manifest.parent.parent / source_manifest
        if source_root.name == "manifest.json":
            source_root = source_root.parent
        roots.append(batch_root / Path(source_manifest).parent)
        roots.append(source_root)
    names = [
        doc.get("output_path"), doc.get("local_path"), doc.get("archive_local_path"),
        doc.get("source_path"),
    ]
    candidates: list[Path] = []
    seen: set[str] = set()
    for name in names:
        if not name:
            continue
        declared = Path(str(name))
        paths = [declared] if declared.is_absolute() else [root / declared for root in roots]
        for path in paths:
            key = str(path)
            if key not in seen:
                seen.add(key)
                candidates.append(path)
    return candidates


def resolve_source(doc: dict[str, Any], manifest: Path, batch_root: Path) -> tuple[Path, str]:
    declared = str(doc.get("sha256") or "").lower()
    if not HASH_RE.fullmatch(declared):
        raise SourceError("manifest record lacks a valid sha256")
    existing: list[tuple[Path, str]] = []
    for candidate in path_candidates(doc, manifest, batch_root):
        if not candidate.is_file():
            continue
        actual = hash_file(candidate)
        if actual == declared:
            return candidate.resolve(), actual
        existing.append((candidate, actual))
    if existing:
        detail = ", ".join(f"{display_path(path)}={actual}" for path, actual in existing[:3])
        raise SourceError(f"SHA-256 mismatch: manifest declares {declared}; found {detail}")
    tried = ", ".join(display_path(path) for path in path_candidates(doc, manifest, batch_root)[:5])
    raise SourceError(f"source file not found or unreadable; tried: {tried}")


def normalise_job(
    doc: dict[str, Any],
    index: int,
    manifest: Path,
    manifest_sha: str,
    batch_root: Path,
    config_sha: str,
) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise InputError(f"manifest document {index} is not an object")
    declared_sha = str(doc.get("sha256") or "").lower()
    country = infer_country(doc, manifest)
    if not country:
        raise InputError(f"manifest document {index} has no country/jurisdiction")
    resolved, actual_sha = resolve_source(doc, manifest, batch_root)
    fmt = source_format(doc, resolved)
    if fmt not in TEXT_EXTENSIONS:
        raise InputError(f"manifest document {index} has unsupported format {fmt!r}")
    status = str(doc.get("status") or "").lower()
    if status and status not in {"downloaded", "complete", "ok", "verified"}:
        raise SourceError(f"manifest document {index} has source status {status!r}")
    source_id = source_identity(doc, actual_sha)
    cache_key = source_cache_key(config_sha, actual_sha, country, source_id, fmt)
    return {
        "index": index,
        "manifest": manifest,
        "manifest_path": display_path(manifest),
        "manifest_sha256": manifest_sha,
        "batch_root": batch_root,
        "config_sha256": config_sha,
        "cache_key": cache_key,
        "record": doc,
        "country": country,
        "format": fmt,
        "source_id": source_id,
        "declared_sha256": declared_sha,
        "source_sha256": actual_sha,
        "resolved_path": resolved,
        "resolved_path_display": display_path(resolved),
        "declared_path": display_path(resolved) if not doc.get("local_path") else str(doc.get("local_path")),
    }


# ---------------------------------------------------------------------------
# PDF table and page decisions


def parse_poppler_tsv(raw: str) -> tuple[dict[int, list[dict[str, Any]]], dict[int, tuple[float, float]]]:
    pages: dict[int, list[dict[str, Any]]] = defaultdict(list)
    dimensions: dict[int, tuple[float, float]] = {}
    for line in raw.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        try:
            level = int(parts[0])
            page = int(parts[1])
            left, top = float(parts[6]), float(parts[7])
            width, height = float(parts[8]), float(parts[9])
        except ValueError:
            continue
        text = parts[11]
        if level == 1 and text == "###PAGE###":
            dimensions[page] = (width, height)
        elif level == 5 and text:
            pages[page].append(
                {"left": left, "top": top, "width": width, "height": height, "text": text}
            )
    return dict(pages), dimensions


def parse_tesseract_tsv(raw: str) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    for line in raw.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 12:
            continue
        try:
            level = int(parts[0])
            left, top = float(parts[6]), float(parts[7])
            width, height = float(parts[8]), float(parts[9])
            confidence = float(parts[10])
        except ValueError:
            continue
        text = parts[11]
        if level == 5 and text and confidence >= 0:
            words.append(
                {"left": left, "top": top, "width": width, "height": height, "text": text}
            )
    return words


def tesseract_words_to_text(words: list[dict[str, Any]]) -> str:
    rows: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda item: (item["top"], item["left"])):
        if not rows or abs(word["top"] - rows[-1][0]["top"]) > max(2.0, 0.35 * word["height"]):
            rows.append([word])
        else:
            rows[-1].append(word)
    lines = []
    for row in rows:
        lines.append(" ".join(word["text"] for word in sorted(row, key=lambda item: item["left"])))
    return clean_text("\n".join(lines))


def group_words_into_rows(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda item: (item["top"], item["left"])):
        if not rows or abs(word["top"] - rows[-1][0]["top"]) > max(2.0, 0.35 * word["height"]):
            rows.append([word])
        else:
            rows[-1].append(word)
    return [sorted(row, key=lambda item: item["left"]) for row in rows]


def rows_to_cells(words: list[dict[str, Any]], config: dict[str, Any]) -> list[list[str]]:
    if not words:
        return []
    row = sorted(words, key=lambda item: item["left"])
    cells: list[list[dict[str, Any]]] = [[row[0]]]
    min_gap = float(config["min_cell_gap_pt"])
    factor = float(config["gap_height_factor"])
    for previous, current in zip(row, row[1:]):
        gap = current["left"] - (previous["left"] + previous["width"])
        threshold = max(min_gap, factor * max(previous["height"], current["height"]))
        if gap >= threshold:
            cells.append([current])
        else:
            cells[-1].append(current)
    return [
        clean_text(" ".join(word["text"] for word in cell))
        for cell in cells
    ]


def detect_table(words: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    rows = group_words_into_rows(words)
    table_rows = [rows_to_cells(row, config) for row in rows]
    table_rows = [row for row in table_rows if len(row) >= 2]
    numeric_rows = []
    for row in table_rows:
        outside_first = " ".join(row[1:])
        if NUMBER_RE.search(outside_first):
            numeric_rows.append(row)
    min_rows = int(config["min_table_rows"])
    min_numeric = int(config["min_numeric_rows"])
    detected = len(table_rows) >= min_rows and len(numeric_rows) >= min_numeric
    reasons = [
        f"row/cell layout evidence: {len(table_rows)} row(s) with 2+ cells",
        f"numeric/date/D-value evidence outside first cell: {len(numeric_rows)} row(s)",
        f"threshold: at least {min_rows} layout row(s) and {min_numeric} numeric row(s)",
    ]
    if not detected:
        reasons.append("no supported table evidence on this page")
    return {
        "detected": detected,
        "detector": "poppler-tsv-gap-v1",
        "row_count": len(table_rows),
        "numeric_row_count": len(numeric_rows),
        "reason": reasons,
        "sample_rows": table_rows[:3],
    }


def detect_native_table(page: Any) -> dict[str, Any]:
    """Apply the published pilot probe's line detector and text fallback."""
    def rows(table: Any) -> list[list[str]]:
        return [populated for row in table.extract()
                if len(populated := [cell.strip() for cell in row if cell and cell.strip()]) >= 2]

    numeric = re.compile(r"\d+[/.,]\d|\d\s*%|^D\+?\d")
    def numeric_count(table_rows: list[list[str]]) -> int:
        return sum(any(numeric.search(cell) for cell in row[1:]) for row in table_rows)

    for table in page.find_tables():
        table_rows = rows(table)
        if len(table_rows) >= 2:
            return {"detected": True, "detector": "pdfplumber-lines", "row_count": len(table_rows),
                    "numeric_row_count": numeric_count(table_rows), "reason": ["line-based table"],
                    "sample_rows": table_rows[:3]}
    for table in page.find_tables(table_settings={"vertical_strategy": "text", "horizontal_strategy": "text",
                                                   "min_words_vertical": 3, "min_words_horizontal": 2}):
        table_rows = rows(table)
        count = numeric_count(table_rows)
        if count >= 2:
            return {"detected": True, "detector": "pdfplumber-text", "row_count": len(table_rows),
                    "numeric_row_count": count, "reason": ["aligned numeric table"],
                    "sample_rows": table_rows[:3]}
    return {"detected": False, "detector": "pdfplumber-lines-text", "row_count": 0,
            "numeric_row_count": 0, "reason": ["no supported table evidence on this page"], "sample_rows": []}


def is_sparse_text(text: str, words: list[dict[str, Any]], config: dict[str, Any]) -> bool:
    return len(text.strip()) < int(config["scan_max_chars"]) and len(words) < int(config["scan_max_words"])


def pdf_page_count(path: Path) -> int:
    raw = run_command(["pdfinfo", str(path)], timeout=120, text=True)
    match = re.search(r"^Pages:\s+(\d+)\s*$", raw, re.MULTILINE)
    if not match:
        raise RuntimeError("pdfinfo did not report a page count")
    return int(match.group(1))


def split_layout_pages(raw: str, page_count: int, issues: list[str]) -> list[str]:
    pages = raw.split("\f")
    if pages and pages[-1] == "":
        pages.pop()
    if len(pages) < page_count:
        issues.append(f"pdftotext returned {len(pages)} page(s), pdfinfo reports {page_count}")
        pages.extend([""] * (page_count - len(pages)))
    elif len(pages) > page_count:
        issues.append(f"pdftotext returned {len(pages)} page(s), pdfinfo reports {page_count}; extra pages ignored")
        pages = pages[:page_count]
    return pages


def ocr_pdf_page(
    path: Path,
    page: int,
    config: dict[str, Any],
    language: str,
) -> tuple[str, list[dict[str, Any]] | None, str | None]:
    if not shutil.which("pdftoppm") or not shutil.which("tesseract"):
        return "", None, "OCR requested but pdftoppm/tesseract is not installed"
    with tempfile.TemporaryDirectory(prefix="local-sources-ocr-") as directory:
        prefix = Path(directory) / "page"
        try:
            run_command(
                [
                    "pdftoppm", "-f", str(page), "-l", str(page),
                    "-r", str(config["ocr_dpi"]), "-png", "-singlefile",
                    str(path), str(prefix),
                ],
                timeout=300,
            )
            image = prefix.with_suffix(".png")
            if not image.is_file():
                return "", None, "pdftoppm produced no page image"
            raw = run_command(
                ["tesseract", str(image), "stdout", "-l", language, "tsv"],
                timeout=300,
                text=True,
            )
        except RuntimeError as exc:
            return "", None, str(exc)
    words = parse_tesseract_tsv(raw)
    if not words:
        return "", None, "tesseract returned no words"
    return tesseract_words_to_text(words), words, None


def marker_tokens(table: dict[str, Any], text: str) -> list[str]:
    markers: set[str] = set()
    for row in table.get("sample_rows", []):
        for cell in row:
            markers.update(MARKER_RE.findall(cell))
    for line in text.splitlines():
        if FOOTNOTE_LINE_RE.match(line):
            match = MARKER_RE.search(line)
            if match:
                markers.add(match.group(0))
    return sorted(markers)


def annotate_companions(pages: list[dict[str, Any]]) -> None:
    """Add audit-only footnote/continuation hints without queuing unproven pages."""
    for position, page in enumerate(pages):
        routing = page["routing"]
        if not routing["queue"]:
            continue
        markers = set(routing.get("footnote_markers", []))
        companions: list[dict[str, Any]] = []
        if position + 1 < len(pages):
            following = pages[position + 1]
            next_text = following.get("_text", "")
            next_markers = set(marker_tokens(following["table"], next_text))
            shared = sorted(markers & next_markers)
            if shared or CONTINUATION_RE.search(next_text[:800]):
                companions.append(
                    {
                        "page": following["page"],
                        "kind": "footnote_or_table_continuation",
                        "markers": shared,
                        "evidence": "next page has a matching footnote marker or continuation wording",
                    }
                )
        if position > 0:
            previous = pages[position - 1]
            current_text = page.get("_text", "")
            if CONTINUATION_RE.search(current_text[:500]) and not previous["routing"]["queue"]:
                companions.append(
                    {
                        "page": previous["page"],
                        "kind": "possible_previous_table_page",
                        "markers": [],
                        "evidence": "current page contains continuation wording",
                    }
                )
        routing["companion_pages"] = companions


def extract_pdf(
    job: dict[str, Any],
    config: dict[str, Any],
    *,
    ocr: bool,
    ocr_language: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    pdf_config = config["pdf"]
    routing_config = config["routing"]
    path = job["resolved_path"]
    issues: list[str] = []
    page_count = pdf_page_count(path)
    layout = run_command(["pdftotext", "-layout", str(path), "-"], text=True)
    text_pages = split_layout_pages(layout, page_count, issues)
    tsv = run_command(["pdftotext", "-tsv", str(path), "-"], text=True)
    words_by_page, _dimensions = parse_poppler_tsv(tsv)
    pages: list[dict[str, Any]] = []
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        if len(pdf.pages) != page_count:
            raise RuntimeError("pdfplumber and pdfinfo disagree on page count")
        native_tables = []
        for page in pdf.pages:
            try:
                native_tables.append(detect_native_table(page) if page.chars else None)
            finally:
                page.close()
    for page_number in range(1, page_count + 1):
        text = clean_text(text_pages[page_number - 1])
        words = words_by_page.get(page_number, [])
        table = native_tables[page_number - 1] or detect_table([], pdf_config)
        sparse = is_sparse_text(text, words, pdf_config)
        status = "text"
        ocr_reason = None
        if sparse:
            if ocr:
                ocr_text, ocr_words, ocr_error = ocr_pdf_page(
                    path, page_number, pdf_config, ocr_language
                )
                if ocr_text:
                    text = ocr_text
                    words = ocr_words or []
                    table = detect_table(words, pdf_config)
                    status = "ocr_text"
                else:
                    status = "scanned_unresolved"
                    ocr_reason = ocr_error or "OCR produced no usable text"
            else:
                status = "scanned_unresolved"
                ocr_reason = "no/sparse extractable text; image-only or blank page (OCR not requested)"
        if not text and status == "text":
            status = "empty"
        table = {**table, "sample_rows": table.get("sample_rows", [])}
        routing = {
            "queue": bool(table["detected"] and routing_config["pdf_tables_only"]),
            "reasons": list(table["reason"]),
            "footnote_markers": marker_tokens(table, text),
            "companion_pages": [],
        }
        pages.append(
            {
                "page": page_number,
                "native_page": page_number,
                "status": status,
                "text_path": f"pages/{job['cache_key']}/p{page_number:04d}.txt",
                "text_chars": len(text),
                "text_words": word_count(text),
                "table": table,
                "routing": routing,
                "ocr": {
                    "requested": ocr,
                    "language": ocr_language if ocr else None,
                    "error": ocr_reason,
                },
                "_text": text,
            }
        )
    annotate_companions(pages)
    return pages, issues


# ---------------------------------------------------------------------------
# HTML and DOCX local structure extraction


class StructuredHTMLParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[dict[str, Any]] = []
        self.stack: list[dict[str, Any]] = []
        self.text_parts: list[str] = []
        self.skip_depth = 0
        self.xbrl_header_depth = 0
        self.table_order = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "ix:header":
            self.xbrl_header_depth += 1
            return
        if self.xbrl_header_depth:
            return
        if tag in {"script", "style"}:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "table":
            self.stack.append(
                {"rows": [], "row": None, "cell": None, "order": self.table_order}
            )
            self.table_order += 1
        elif tag == "tr" and self.stack:
            self.stack[-1]["row"] = []
        elif tag in {"td", "th"} and self.stack:
            table = self.stack[-1]
            if table["row"] is None:
                table["row"] = []
            table["cell"] = []
            table["row"].append(table["cell"])
        if tag in BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in BLOCK_TAGS and not self.skip_depth and not self.xbrl_header_depth:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "ix:header" and self.xbrl_header_depth:
            self.xbrl_header_depth -= 1
            return
        if self.xbrl_header_depth:
            return
        if tag in {"script", "style"}:
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag in {"td", "th"} and self.stack:
            self.stack[-1]["cell"] = None
        elif tag == "tr" and self.stack:
            table = self.stack[-1]
            if table["row"]:
                table["rows"].append(table["row"])
            table["row"] = None
        elif tag == "table" and self.stack:
            table = self.stack.pop()
            if table["row"]:
                table["rows"].append(table["row"])
            rows = [
                [clean_text("".join(cell)) for cell in row]
                for row in table["rows"]
            ]
            rows = [row for row in rows if any(row)]
            if rows:
                self.tables.append(
                    {
                        "index": len(self.tables),
                        "order": table["order"],
                        "rows": rows,
                        "row_count": len(rows),
                        "cell_count": sum(len(row) for row in rows),
                        "origin": "native_html_markup",
                        "semantic_role": "unverified",
                    }
                )
        if tag in BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth or self.xbrl_header_depth:
            return
        self.text_parts.append(data)
        for table in self.stack:
            if table["cell"] is not None:
                table["cell"].append(data)


def remove_sec_spacing_spans(value: str) -> str:
    # Some SEC filings use tiny near-white x characters between visible
    # letters and groups of five or more between visible words.
    pattern = r'<span\s+style="font-size:1pt;color:#fcfcfc">(x+)</span>'
    return re.sub(pattern, lambda m: " " if len(m.group(1)) >= 5 else "", value, flags=re.I)


def extract_html(path: Path) -> tuple[str, list[dict[str, Any]], list[str]]:
    raw = path.read_bytes()
    if b"\x00" in raw[:1024]:
        raise RuntimeError("HTML source contains NUL bytes")
    parser = StructuredHTMLParser()
    parser.feed(remove_sec_spacing_spans(decode_text(raw)))
    parser.close()
    text = clean_text("".join(parser.text_parts))
    tables = sorted(parser.tables, key=lambda table: table["order"])
    for index, table in enumerate(tables):
        table["index"] = index
        table.pop("order", None)
    return text, tables, []


def extract_local_text(path: Path) -> str:
    value = decode_text(path.read_bytes())
    # EDGAR submissions may contain multiple DOCUMENTs; sequence 1 is the
    # primary filing, while later documents can be exhibits or encoded images.
    wrapped = bool(re.search(r"(?im)^\s*<DOCUMENT>\s*$", value))
    if wrapped:
        documents = re.findall(r"(?ims)^\s*<DOCUMENT>\s*$([\s\S]*?)^\s*</DOCUMENT>\s*$", value)
        primary = [d for d in documents if re.search(r"(?im)^\s*<SEQUENCE>\s*1\s*$", d)]
        if len(primary) != 1:
            raise RuntimeError("EDGAR submission has no unique sequence 1 document")
        match = re.search(r"(?is)<TEXT\s*>(.*?)</TEXT\s*>", primary[0])
        if not match:
            raise RuntimeError("EDGAR primary document has no TEXT body")
        value = match.group(1)
    is_edgar = bool(re.search(r"(?im)^\s*<(?:PAGE|TABLE|CAPTION)>\s*$", value))
    if is_edgar:
        # These SGML markers have no content; retain every line and its
        # spacing, including fixed-width table columns.
        value = re.sub(r"(?i)</?(?:PAGE|TABLE|CAPTION|S|C)\s*>", "", value)
    if (wrapped or is_edgar) and re.search(r"(?is)<(?:html|body)\b", value):
        parser = StructuredHTMLParser()
        parser.feed(remove_sec_spacing_spans(value))
        parser.close()
        value = "".join(parser.text_parts)
    return clean_text(value)


def docx_element_text(element: ElementTree.Element) -> str:
    return "".join(node.text or "" for node in element.iter(W_NS + "t"))


def extract_docx(path: Path) -> tuple[str, list[dict[str, Any]], list[str]]:
    try:
        with zipfile.ZipFile(path) as archive:
            if "word/document.xml" not in archive.namelist():
                raise RuntimeError("DOCX lacks word/document.xml")
            root = ElementTree.fromstring(archive.read("word/document.xml"))
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"invalid DOCX zip: {exc}") from exc
    except ElementTree.ParseError as exc:
        raise RuntimeError(f"invalid DOCX XML: {exc}") from exc
    body = root.find(W_NS + "body")
    if body is None:
        raise RuntimeError("DOCX document.xml lacks a body")
    blocks: list[str] = []
    tables: list[dict[str, Any]] = []
    for child in body:
        if child.tag == W_NS + "p":
            paragraph = clean_text(docx_element_text(child))
            if paragraph:
                blocks.append(paragraph)
        elif child.tag == W_NS + "tbl":
            rows = []
            for row in child.findall(W_NS + "tr"):
                cells = [clean_text(docx_element_text(cell)) for cell in row.findall(W_NS + "tc")]
                if any(cells):
                    rows.append(cells)
            if rows:
                tables.append(
                    {
                        "index": len(tables),
                        "rows": rows,
                        "row_count": len(rows),
                        "cell_count": sum(len(row) for row in rows),
                    }
                )
                blocks.append("\n".join(" | ".join(row) for row in rows))
    return clean_text("\n\n".join(blocks)), tables, []


# ---------------------------------------------------------------------------
# Per-document processing, cache and aggregate


def cache_paths(output: Path, cache_key: str) -> tuple[Path, Path]:
    return output / "documents" / f"{cache_key}.json", output / "pages" / cache_key


def artifact_reusable(
    artifact: Path,
    page_dir: Path,
    job: dict[str, Any],
) -> tuple[bool, dict[str, Any] | None]:
    try:
        data = json.loads(artifact.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, None
    processor = data.get("processor", {})
    source = data.get("source", {})
    if processor.get("revision") != PROCESSOR_REVISION:
        return False, None
    if processor.get("config_sha256") != job["config_sha256"]:
        return False, None
    if data.get("cache_key") != job["cache_key"]:
        return False, None
    if source.get("sha256") != job["source_sha256"]:
        return False, None
    if source.get("resolved_path") != job["resolved_path_display"]:
        return False, None
    if data.get("status") not in {"processed", "partial"}:
        return False, None
    content = data.get("content", {})
    text_path = content.get("text_path")
    if text_path and not (artifact.parent.parent / text_path).is_file():
        return False, None
    for page in content.get("pages", []):
        if not (artifact.parent.parent / page.get("text_path", "")).is_file():
            return False, None
    return True, data


def source_block(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "manifest": job["manifest_path"],
        "manifest_sha256": job["manifest_sha256"],
        "record": job["record"],
        "country": job["country"],
        "format": job["format"],
        "source_id": job["source_id"],
        "sha256": job["source_sha256"],
        "declared_path": job["declared_path"],
        "resolved_path": job["resolved_path_display"],
    }


def write_artifact(output: Path, job: dict[str, Any], data: dict[str, Any]) -> Path:
    artifact, _page_dir = cache_paths(output, job["cache_key"])
    atomic_write(artifact, (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())
    return artifact


def failed_artifact(job: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "schema": "fund-terms-local-document",
        "version": SCHEMA_VERSION,
        "processor": {
            "name": "process_local_sources.py",
            "revision": PROCESSOR_REVISION,
            "config_sha256": job["config_sha256"],
        },
        "cache_key": job["cache_key"],
        "source": source_block(job),
        "status": "failed",
        "reason": reason,
        "content": {},
    }


def process_document(
    job: dict[str, Any],
    output: Path,
    config: dict[str, Any],
    *,
    refresh: bool,
    ocr: bool,
    ocr_language: str,
) -> dict[str, Any]:
    artifact, page_dir = cache_paths(output, job["cache_key"])
    if not refresh:
        reusable, cached = artifact_reusable(artifact, page_dir, job)
        if reusable and cached is not None:
            return cached
    try:
        fmt = job["format"]
        if fmt == "pdf":
            pages, issues = extract_pdf(job, config, ocr=ocr, ocr_language=ocr_language)
            page_dir.mkdir(parents=True, exist_ok=True)
            for page in pages:
                atomic_write(
                    output / page["text_path"],
                    (page.pop("_text", "") + "\n").encode("utf-8"),
                )
            text_total = "\n\n".join(
                (output / page["text_path"]).read_text(encoding="utf-8").rstrip("\n")
                for page in pages
            ).strip()
            if text_total:
                atomic_write(page_dir / "document.txt", (text_total + "\n").encode("utf-8"))
            content = {
                "kind": "pdf",
                "page_count": len(pages),
                "pages": pages,
                "text_path": f"pages/{job['cache_key']}/document.txt" if text_total else None,
                "tables": [],
            }
            nonempty = [page for page in pages if page["text_chars"]]
            if not nonempty:
                status, reason = "failed", "no extractable text on any PDF page"
            else:
                unresolved = any(page["status"] == "scanned_unresolved" for page in pages)
                partial = unresolved or issues or any(page["status"] == "empty" for page in pages)
                status = "partial" if partial else "processed"
                reason = None
                if partial:
                    reasons = list(issues)
                    if unresolved:
                        reasons.append("one or more pages are unresolved image-only/sparse scans")
                    if any(page["status"] == "empty" for page in pages):
                        reasons.append("one or more pages have no extractable text")
                    reason = "; ".join(reasons)
        elif fmt == "html":
            text, tables, issues = extract_html(job["resolved_path"])
            page_dir.mkdir(parents=True, exist_ok=True)
            text_path = page_dir / "document.txt"
            atomic_write(text_path, (text + "\n").encode("utf-8"))
            content = {
                "kind": "html",
                "page_count": None,
                "pages": [],
                "text_path": f"pages/{job['cache_key']}/document.txt",
                "tables": tables,
            }
            if not text and not tables:
                status, reason = "failed", "HTML produced no prose or table text"
            else:
                status, reason = "processed", None
        elif fmt == "docx":
            text, tables, issues = extract_docx(job["resolved_path"])
            page_dir.mkdir(parents=True, exist_ok=True)
            text_path = page_dir / "document.txt"
            atomic_write(text_path, (text + "\n").encode("utf-8"))
            content = {
                "kind": "docx",
                "page_count": None,
                "pages": [],
                "text_path": f"pages/{job['cache_key']}/document.txt",
                "tables": tables,
            }
            if not text and not tables:
                status, reason = "failed", "DOCX produced no prose or table text"
            else:
                status, reason = "processed", None
        elif fmt == "text":
            text = extract_local_text(job["resolved_path"])
            page_dir.mkdir(parents=True, exist_ok=True)
            text_path = page_dir / "document.txt"
            atomic_write(text_path, (text + "\n").encode("utf-8"))
            content = {
                "kind": "text",
                "page_count": None,
                "pages": [],
                "text_path": f"pages/{job['cache_key']}/document.txt",
                "tables": [],
            }
            if not text:
                status, reason = "failed", "plain-text source is empty"
            else:
                status, reason = "processed", None
        else:
            raise RuntimeError(f"unsupported format: {fmt}")
    except Exception as exc:  # keep one bad source from hiding the rest of the run
        data = failed_artifact(job, f"{type(exc).__name__}: {exc}")
        write_artifact(output, job, data)
        return data
    data = {
        "schema": "fund-terms-local-document",
        "version": SCHEMA_VERSION,
        "processor": {
            "name": "process_local_sources.py",
            "revision": PROCESSOR_REVISION,
            "config": config,
            "config_sha256": job["config_sha256"],
        },
        "cache_key": job["cache_key"],
        "source": source_block(job),
        "status": status,
        "reason": reason,
        "content": content,
    }
    write_artifact(output, job, data)
    return data


def document_summary(job: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    content = data.get("content", {})
    pages = content.get("pages", [])
    return {
        "cache_key": job["cache_key"],
        "artifact": f"documents/{job['cache_key']}.json",
        "country": job["country"],
        "format": job["format"],
        "source_id": job["source_id"],
        "source_sha256": job["source_sha256"],
        "source_manifest": job["manifest_path"],
        "source_manifest_sha256": job["manifest_sha256"],
        "declared_path": job["declared_path"],
        "resolved_path": job["resolved_path_display"],
        "status": data.get("status"),
        "reason": data.get("reason"),
        "kind": content.get("kind"),
        "page_count": content.get("page_count"),
        "page_count_with_text": sum(1 for page in pages if page.get("text_chars")),
        "table_pages": sum(1 for page in pages if page.get("routing", {}).get("queue")),
        "table_count": len(content.get("tables", [])),
        "unresolved_scans": sum(1 for page in pages if page.get("status") == "scanned_unresolved"),
        "text_path": content.get("text_path"),
    }


def pending_pages(job: dict[str, Any], data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pending: list[dict[str, Any]] = []
    scans: list[dict[str, Any]] = []
    for page in data.get("content", {}).get("pages", []):
        if page.get("routing", {}).get("queue"):
            pending.append(
                {
                    "country": job["country"],
                    "source_id": job["source_id"],
                    "source_sha256": job["source_sha256"],
                    "source_manifest": job["manifest_path"],
                    "source_manifest_sha256": job["manifest_sha256"],
                    "declared_path": job["declared_path"],
                    "resolved_path": job["resolved_path_display"],
                    "document_cache_key": job["cache_key"],
                    "page": page["page"],
                    "native_page": page["native_page"],
                    "reason": page["routing"]["reasons"],
                    "table_row_count": page["table"]["row_count"],
                    "table_numeric_row_count": page["table"]["numeric_row_count"],
                    "footnote_markers": page["routing"].get("footnote_markers", []),
                    "companion_pages": page["routing"].get("companion_pages", []),
                    "page_text": page["text_path"],
                }
            )
        if page.get("status") == "scanned_unresolved":
            scans.append(
                {
                    "country": job["country"],
                    "source_id": job["source_id"],
                    "source_sha256": job["source_sha256"],
                    "source_manifest": job["manifest_path"],
                    "document_cache_key": job["cache_key"],
                    "page": page["page"],
                    "native_page": page["native_page"],
                    "reason": page.get("ocr", {}).get("error")
                    or "image-only/sparse page has no usable local text",
                    "page_text": page["text_path"],
                }
            )
    return pending, scans


def load_source_manifest(value: str | Path) -> tuple[Path, str, dict[str, Any]]:
    path = manifest_path(value)
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw)
    except ValueError as exc:
        raise InputError(f"invalid JSON in {display_path(path)}: {exc}") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("documents"), list):
        raise InputError(f"manifest lacks a documents array: {display_path(path)}")
    return path, digest(raw), manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline Step 2: extract local source prose and queue evidenced PDF table pages."
    )
    parser.add_argument(
        "--source", action="append", required=True,
        help="source manifest.json or edition directory (repeat for multiple editions)",
    )
    parser.add_argument("--output", required=True, help="local cache/output directory (git-ignored)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument(
        "--batch-root", help="optional root for manifest local_path values; otherwise infer a 'batch' ancestor",
    )
    parser.add_argument(
        "--country", action="append", help="only process this country code (repeatable)",
    )
    parser.add_argument("--ocr", action="store_true", help="OCR only low-text PDF pages when local tools exist")
    parser.add_argument("--ocr-lang", default="por", help="Tesseract language for --ocr (default: por)")
    parser.add_argument("--refresh", action="store_true", help="ignore existing document cache")
    parser.add_argument("--allow-missing", action="store_true", help="exit zero even if some sources fail")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    countries = {value.upper() for value in args.country} if args.country else None
    config = {**DEFAULT_CONFIG, "ocr": {"enabled": bool(args.ocr), "language": args.ocr_lang}}
    config_sha = digest(canonical_json(config).encode("utf-8"))
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    try:
        inputs: list[dict[str, Any]] = []
        jobs: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for value in args.source:
            path, manifest_sha, manifest = load_source_manifest(value)
            batch_root = Path(args.batch_root).resolve() if args.batch_root else infer_batch_root(path)
            inputs.append(
                {
                    "manifest": display_path(path),
                    "sha256": manifest_sha,
                    "documents": len(manifest["documents"]),
                }
            )
            for index, doc in enumerate(manifest["documents"]):
                try:
                    job = normalise_job(doc, index, path, manifest_sha, batch_root, config_sha)
                except (InputError, SourceError, OSError) as exc:
                    failures.append(
                        {
                            "source_manifest": display_path(path),
                            "source_manifest_sha256": manifest_sha,
                            "record_index": index,
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                if countries and job["country"] not in countries:
                    continue
                if job["cache_key"] in seen_keys:
                    continue
                seen_keys.add(job["cache_key"])
                jobs.append(job)
        if not jobs and not failures:
            raise InputError("no documents selected by the supplied manifests/country filter")
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if any(job["format"] == "pdf" for job in jobs):
        config["pdf"] = {**config["pdf"], "tool_versions": pdf_tool_versions(args.ocr)}
        config_sha = digest(canonical_json(config).encode("utf-8"))
        for job in jobs:
            job["config_sha256"] = config_sha
            job["cache_key"] = source_cache_key(
                config_sha, job["source_sha256"], job["country"], job["source_id"], job["format"]
            )

    summaries: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    scans: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_document, job, output, config,
                refresh=args.refresh, ocr=args.ocr, ocr_language=args.ocr_lang,
            ): job
            for job in jobs
        }
        for future in concurrent.futures.as_completed(futures):
            job = futures[future]
            try:
                data = future.result()
            except Exception as exc:  # defensive: process_document already catches extraction errors
                data = failed_artifact(job, f"{type(exc).__name__}: {exc}")
                write_artifact(output, job, data)
            summary = document_summary(job, data)
            summaries.append(summary)
            page_refs, scan_refs = pending_pages(job, data)
            pending.extend(page_refs)
            scans.extend(scan_refs)
            if data.get("status") == "failed":
                failures.append(
                    {
                        "source_manifest": job["manifest_path"],
                        "source_manifest_sha256": job["manifest_sha256"],
                        "source_id": job["source_id"],
                        "source_sha256": job["source_sha256"],
                        "resolved_path": job["resolved_path_display"],
                        "reason": data.get("reason") or "document extraction failed",
                    }
                )

    summaries.sort(key=lambda item: (item["country"], item["source_id"], item["cache_key"]))
    pending.sort(key=lambda item: (item["country"], item["source_id"], item["page"], item["document_cache_key"]))
    scans.sort(key=lambda item: (item["country"], item["source_id"], item["page"], item["document_cache_key"]))
    failures.sort(key=lambda item: (item.get("country", ""), item.get("source_id", ""), item.get("reason", "")))
    status_counts = Counter(item["status"] for item in summaries)
    format_counts = Counter(item["format"] for item in summaries)
    country_counts = Counter(item["country"] for item in summaries)
    page_total = sum(item.get("page_count") or 0 for item in summaries)
    page_with_text = sum(item.get("page_count_with_text") or 0 for item in summaries)
    queue = {
        "schema": "fund-terms-local-source-queue",
        "version": SCHEMA_VERSION,
        "processor": {
            "name": "process_local_sources.py",
            "revision": PROCESSOR_REVISION,
            "config": config,
            "config_sha256": config_sha,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs,
        "filters": {"countries": sorted(countries) if countries else None},
        "summary": {
            "input_documents": sum(item["documents"] for item in inputs),
            "selected_documents": len(jobs),
            "processed_documents": status_counts.get("processed", 0),
            "partial_documents": status_counts.get("partial", 0),
            "failed_documents": status_counts.get("failed", 0),
            "pending_pdf_pages": len(pending),
            "unresolved_scans": len(scans),
            "by_country": dict(sorted(country_counts.items())),
            "by_format": dict(sorted(format_counts.items())),
            "pdf_pages": {
                "total": page_total,
                "with_text": page_with_text,
                "without_text": page_total - page_with_text,
                "table_pages": len(pending),
            },
        },
        "documents": summaries,
        "pending_pdf_pages": pending,
        "unresolved_scans": scans,
        "failures": failures,
    }
    queue_path = output / "queue.json"
    atomic_write(queue_path, (json.dumps(queue, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())
    print(
        json.dumps(
            {
                "output": display_path(output),
                "queue": display_path(queue_path),
                "summary": queue["summary"],
                "failures": len(failures),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    for failure in failures:
        print(
            f"failure: {failure.get('source_id') or failure.get('record_index')} "
            f"({failure.get('source_manifest')}): {failure.get('reason')}",
            file=sys.stderr,
        )
    if failures and not args.allow_missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
