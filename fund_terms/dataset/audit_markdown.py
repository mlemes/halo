#!/usr/bin/env python3
"""Costless, read-only attrition audit for build_markdown output."""
from __future__ import annotations

import argparse
import hashlib
from html.parser import HTMLParser
import io
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from markdown_native import WINGDINGS_2, transcribe_wingdings_2_checkbox
from process_local_sources import decode_text, remove_sec_spacing_spans

SHA = re.compile(r"^[0-9a-f]{64}$")
GROUPABLE_NUMBER = r"(?:\d{1,3}(?:[,.'’\u00a0\u202f]\d{3})+|\d+)"
CURRENCY_PREFIX = r"(?:[+−-]?[$€£¥][ \u00a0\u202f]?|[$€£¥][+−-])"
NUMBER_SUFFIX = r"(?:[ \u00a0\u202f]?(?:%|percent|bps|basis[ \u00a0\u202f]+points))?(?![A-Za-z0-9])"
NUMBER = rf"(?:{GROUPABLE_NUMBER}(?:[.,]\d+)?|\.\d+){NUMBER_SUFFIX}"
CURRENCY_NUMBER = rf"(?:\d{{1,3}}(?: \d{{3}})+(?:[.,]\d+)?{NUMBER_SUFFIX}|{NUMBER})"
NUMERIC = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|"
    rf"{CURRENCY_PREFIX}\({CURRENCY_NUMBER}\)|\({CURRENCY_PREFIX}{CURRENCY_NUMBER}\)|"
    rf"\({NUMBER}\)|"
    # With a currency prefix an ordinary space can be a thousands separator.
    # Otherwise keep the two values in an ambiguous pair such as "100 200".
    rf"{CURRENCY_PREFIX}{CURRENCY_NUMBER}|"
    rf"(?<![A-Za-z0-9])[+−-]?{NUMBER}",
    re.I,
)
MD_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
MD_NOTE_REF = re.compile(r"\[\^[^\]]+\]:?")
MD_FLOW_BREAK = re.compile(r"(\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*|(?: {2,}|\\)\r?\n)")
SEC_DOC = re.compile(r"<DOCUMENT\s*>(.*?)</DOCUMENT\s*>", re.DOTALL | re.IGNORECASE)
SEC_SEQ1 = re.compile(r"^[ \t]*<SEQUENCE[ \t]*>[ \t]*1[ \t]*(?:</SEQUENCE[ \t]*>[ \t]*)?\r?$",
                      re.MULTILINE | re.IGNORECASE)
SEC_TEXT = re.compile(r"<TEXT\s*>(.*?)</TEXT\s*>", re.DOTALL | re.IGNORECASE)
W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
HIDDEN_TAGS = {"head", "script", "style", "noscript", "template", "title", "meta", "link", "ix:header", "ix:hidden", "ix:references", "ix:resources"}
BLOCK_TAGS = {"p", "div", "tr", "td", "th", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "section", "article", "header", "footer", "aside", "main", "nav", "table", "caption", "dt", "dd", "br", "hr"}
HIDDEN_STYLE = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.I)
HTML_FORMATS = {"html", "htm", "xhtml"}
HTML_SPACE = re.compile(r"[ \t\r\n\f]+")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(text: str) -> str:
    # Text already came from a visible markup or document parser. Preserve literal
    # angle brackets and entities as text, along with the source field boundaries.
    text = text.replace("\\%", "%").replace("\\$", "$")
    text = re.sub(r"[*_`~]+", "", text)
    return text.lower()


def tokens(text: str) -> Counter[str]:
    return Counter(_numeric_key(m) for m in NUMERIC.finditer(normalized(text)))


def _numeric_key(match: re.Match[str]) -> str:
    return re.sub(r"\s+", "", match[0]).replace("’", "'").replace("−", "-")


def _cell_key(text: str) -> str:
    text = NUMERIC.sub(_numeric_key, text)
    return "\n".join(part for line in text.split("\n") if (part := " ".join(line.split())))


@dataclass
class TableRow:
    cells: list[tuple[str, str, str]] = field(default_factory=list)
    cell_start: int = 0
    span: tuple[str, str] | None = None


class VisibleHTMLParser(HTMLParser):
    """Extract visible text from HTML using a per-element hidden stack."""

    def __init__(self, *, markdown: bool = False, html_soft_wrap: bool = False) -> None:
        super().__init__(convert_charrefs=True)
        self.markdown = markdown
        self.html_soft_wrap = html_soft_wrap
        self.stack: list[tuple[str, bool, bool]] = []
        self.parts: list[str] = []
        self.table_rows: list[TableRow | None] = []
        self.numeric_rows: Counter[tuple[tuple[str, str, str], ...]] = Counter()

    @staticmethod
    def _is_hidden_attrs(attrs: list[tuple[str, str | None]]) -> bool:
        for k, v in attrs:
            key = k.lower()
            val = (v or "").strip().lower()
            if key == "hidden":
                return True
            if key == "aria-hidden" and val == "true":
                return True
            if key == "style" and HIDDEN_STYLE.search(val):
                return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        parent_hidden = self.stack[-1][1] if self.stack else False
        is_hidden = parent_hidden or t in HIDDEN_TAGS or self._is_hidden_attrs(attrs)
        if t in VOID_TAGS:
            if not is_hidden and t in BLOCK_TAGS:
                self.parts.append("\n")
            return
        style = dict(attrs).get("style") or ""
        self.stack.append((t, is_hidden, bool(WINGDINGS_2.search(style))))
        if not is_hidden and t in BLOCK_TAGS:
            self.parts.append("\n")
        if not is_hidden:
            if t == "table":
                self.table_rows.append(None)
            elif t == "tr" and self.table_rows:
                self.table_rows[-1] = TableRow()
            elif t in {"td", "th"} and self.table_rows and (row := self.table_rows[-1]):
                values = dict(attrs)
                row.cell_start = len(self.parts)
                row.span = (values.get("colspan") or "1", values.get("rowspan") or "1")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in VOID_TAGS:
            return
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == t:
                _, was_hidden, _ = self.stack[i]
                del self.stack[i:]
                if not was_hidden and self.table_rows:
                    row = self.table_rows[-1]
                    if t == "table":
                        self.table_rows.pop()
                    elif t in {"td", "th"} and row and row.span:
                        cell = "".join(self.parts[row.cell_start:])
                        row.cells.append((*row.span, cell))
                        row.span = None
                    elif t == "tr" and row and not row.span:
                        cells = [(cols, rows, normalized(cell)) for cols, rows, cell in row.cells]
                        if any(NUMERIC.search(cell) for _, _, cell in cells):
                            # Keep numeric units and signs on their side of each
                            # flow boundary, then compare labeled, ordered cells.
                            key = tuple((cols, rows, _cell_key(cell)) for cols, rows, cell in cells)
                            self.numeric_rows[key] += 1
                        self.table_rows[-1] = None
                if not was_hidden and t in BLOCK_TAGS:
                    self.parts.append("\n")
                break

    def handle_data(self, data: str) -> None:
        if self.stack and self.stack[-1][1]:
            return
        if self.stack and self.stack[-1][2]:
            data = transcribe_wingdings_2_checkbox(data)
        if any(t == "pre" for t, _, _ in self.stack):
            self.parts.append(data)
        elif not self.markdown or self.html_soft_wrap and self.table_rows:
            self._append_flow(HTML_SPACE.sub(" ", data))
        elif self.html_soft_wrap:
            # The HTML renderer carries soft whitespace through within a text
            # flow. Explicit tags, paragraph gaps, and hard breaks stay boundaries.
            pieces = MD_FLOW_BREAK.split(data)
            for i, piece in enumerate(pieces):
                if i % 2:
                    self.parts.append("\n\n")
                else:
                    self._append_flow(HTML_SPACE.sub(" ", piece))
        else:
            self.parts.append(data)

    def _append_flow(self, text: str) -> None:
        if self.parts and self.parts[-1].endswith(" "):
            text = text.removeprefix(" ")
        if text:
            self.parts.append(text)

    def handle_comment(self, data: str) -> None:
        return


def _read_visible_html(raw_html: str) -> VisibleHTMLParser:
    parser = VisibleHTMLParser()
    parser.feed(remove_sec_spacing_spans(raw_html))
    parser.close()
    return parser


def extract_visible_html(raw_html: str) -> str:
    return "".join(_read_visible_html(raw_html).parts)


GFM_TABLE = re.compile(r"(?m)^\|[^\n]+\|\r?\n\|(?:[ \t]*:?-+:?[ \t]*\|)+[ \t]*(?:\r?\n|$)(?:^\|[^\n]+\|[ \t]*(?:\r?\n|$))*")


def _gfm_table_as_html(match: re.Match[str]) -> str:
    rows = match[0].splitlines()
    del rows[1]  # The GFM header separator is syntax.
    html_rows = []
    for row in rows:
        # The native renderer escapes literal pipes within cells.
        cells = re.split(r"(?<!\\)\|", row.strip()[1:-1])
        html_rows.append("<tr>" + "".join("<td>" + cell.replace(r"\|", "|") + "</td>" for cell in cells) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>\n"


def _read_markdown(md_text: str, *, html_soft_wrap: bool) -> VisibleHTMLParser:
    cleaned = MD_COMMENT.sub("", md_text)
    cleaned = MD_NOTE_REF.sub("", cleaned)
    parser = VisibleHTMLParser(markdown=True, html_soft_wrap=html_soft_wrap)
    end = 0
    if html_soft_wrap:
        for match in GFM_TABLE.finditer(cleaned):
            parser.feed(cleaned[end:match.start()])
            in_literal_html = any(tag in {"pre", "table"} for tag, _, _ in parser.stack)
            parser.feed(match[0] if in_literal_html else _gfm_table_as_html(match))
            end = match.end()
    parser.feed(cleaned[end:])
    parser.close()
    return parser


def extract_markdown_text(md_text: str, *, html_soft_wrap: bool = False) -> str:
    return "".join(_read_markdown(md_text, html_soft_wrap=html_soft_wrap).parts)


def _extract_docx_paragraphs(root: ET.Element, *, skip_ref_markers: bool = False) -> list[str]:
    paragraphs: list[str] = []
    skip_tags = {f"{W_NS}rPr", f"{W_NS}pPr", f"{W_NS}del", f"{W_NS}delText", f"{W_NS}instrText"}
    if skip_ref_markers:
        skip_tags.update({f"{W_NS}footnoteRef", f"{W_NS}endnoteRef"})

    def walk(elem: ET.Element, buf: list[str] | None) -> None:
        if elem.tag == f"{W_NS}p":
            p_buf: list[str] = []
            for child in elem:
                walk(child, p_buf)
            line = "".join(p_buf).strip()
            if line:
                paragraphs.append(line)
            return
        if elem.tag in skip_tags:
            return
        if buf is not None:
            if elem.tag == f"{W_NS}t" and elem.text:
                buf.append(elem.text)
            elif elem.tag == f"{W_NS}tab":
                buf.append(" ")
            elif elem.tag in {f"{W_NS}br", f"{W_NS}cr"}:
                buf.append("\n")
        for child in elem:
            walk(child, buf)

    walk(root, None)
    return paragraphs


def extract_docx_text(raw_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("DOCX missing word/document.xml")
        doc_root = ET.fromstring(zf.read("word/document.xml"))
        paragraphs = _extract_docx_paragraphs(doc_root)
        fn_ids = {
            el.attrib.get(f"{W_NS}id")
            for el in doc_root.iter(f"{W_NS}footnoteReference")
            if el.attrib.get(f"{W_NS}id") is not None
        }
        en_ids = {
            el.attrib.get(f"{W_NS}id")
            for el in doc_root.iter(f"{W_NS}endnoteReference")
            if el.attrib.get(f"{W_NS}id") is not None
        }
        for part_name, tag_name, ref_ids in (
            ("word/footnotes.xml", f"{W_NS}footnote", fn_ids),
            ("word/endnotes.xml", f"{W_NS}endnote", en_ids),
        ):
            if ref_ids and part_name in zf.namelist():
                note_root = ET.fromstring(zf.read(part_name))
                for note_el in note_root.iter(tag_name):
                    nid = note_el.attrib.get(f"{W_NS}id")
                    ntype = note_el.attrib.get(f"{W_NS}type", "")
                    if nid in ref_ids and ntype not in {"separator", "continuationSeparator"}:
                        paragraphs.extend(_extract_docx_paragraphs(note_el, skip_ref_markers=True))
    return "\n".join(paragraphs)


def extract_sec_primary(raw_text: str) -> tuple[str, str | None]:
    if re.search(r"<DOCUMENT\s*>", raw_text, re.I):
        blocks = SEC_DOC.findall(raw_text)
        primary: list[str] = []
        for block in blocks:
            header = re.split(r"<TEXT\s*>", block, maxsplit=1, flags=re.I)[0]
            if SEC_SEQ1.search(header):
                primary.append(block)
        if not primary:
            return "", "SEC primary document (<SEQUENCE>1) missing"
        if len(primary) > 1:
            return "", "ambiguous SEC primary document (multiple <SEQUENCE>1 blocks)"
        m = SEC_TEXT.search(primary[0])
        if not m:
            return "", "SEC primary document missing <TEXT> body"
        return m.group(1), None
    if re.search(r"<SEC-HEADER>", raw_text, re.I):
        return "", "SEC wrapper missing <DOCUMENT> block"
    return raw_text, None


def _looks_like_html(text: str, fmt: str) -> bool:
    if fmt in HTML_FORMATS:
        return True
    return bool(re.search(r"<(?:!doctype|html|head|body|div|p|table|tr|td|th|span|ix:nonfraction)\b", text, re.I))


def _resolve_raw_path(declared: str, country: str, args: argparse.Namespace) -> Path:
    cand = Path(declared)
    if cand.is_absolute():
        return cand
    roots = [
        args.br_queue.parent if country == "BR" else args.us_queue.parent,
        args.br_edition if country == "BR" else args.us_manifest.parent,
        args.step2_root,
        Path.cwd(),
    ]
    return next((r / cand for r in roots if (r / cand).is_file()), roots[0] / cand)


def _load_verified_raw_reference(
    declared: str, country: str, fmt: str, source_sha: str, args: argparse.Namespace
) -> tuple[str | VisibleHTMLParser, str | None]:
    raw_path = _resolve_raw_path(declared, country, args)
    if not raw_path.is_file():
        return "", "declared original missing or unreadable"
    try:
        raw_bytes = raw_path.read_bytes()
    except OSError:
        return "", "declared original missing or unreadable"
    if sha(raw_bytes) != source_sha:
        return "", "declared original SHA mismatch"
    if fmt == "docx" or raw_bytes.startswith(b"PK\x03\x04"):
        try:
            ref = extract_docx_text(raw_bytes)
        except (zipfile.BadZipFile, ET.ParseError, ValueError, OSError):
            return "", "unusable verified raw DOCX source"
        return (ref, None) if ref.strip() else ("", "unusable verified raw DOCX source")
    raw_text = decode_text(raw_bytes)
    if country == "US":
        body, err = extract_sec_primary(raw_text)
        if err:
            return "", err
    else:
        body = raw_text
    if _looks_like_html(body, fmt):
        ref = _read_visible_html(body)
        return (ref, None) if any(part.strip() for part in ref.parts) else ("", "unusable verified raw source")
    return (body, None) if body.strip() else ("", "unusable verified raw source")


def short_locator(text: str, token: str | None = None) -> str:
    if token:
        m = NUMERIC.search(text)
        if m:
            return f"text offset {m.start()}"
    return "document text"


def audit(args: argparse.Namespace, *, source_keys: set[str] | None = None) -> dict[str, Any]:
    summary = read_json(args.out_dir / "status.json")
    brman = read_json(getattr(args, "br_manifest", None) or args.br_edition / "manifest.json")
    brpending = read_json(getattr(args, "br_pending", None) or args.br_edition / "pending-pages.json")
    usman, brq, usq = read_json(args.us_manifest), read_json(args.br_queue), read_json(args.us_queue)
    queues = {"BR": {x.get("source_sha256"): x for x in brpending.get("documents", [])},
              "US": {x.get("source_sha256"): x for x in usq.get("documents", [])}}
    queues["BR"].update({x.get("source_sha256"): x for x in brq.get("documents", []) if x.get("source_sha256") not in queues["BR"]})
    rows = {"BR": {str(d.get("sha256", "")).lower(): d for d in brman.get("documents", [])},
            "US": {str(d.get("sha256", "")).lower(): d for d in usman.get("documents", [])}}
    pending_pages = {"BR": brpending.get("pending_pdf_pages", []), "US": usq.get("pending_pdf_pages", [])}
    out, waiting, read_errors = [], 0, 0
    # build_markdown's aggregate rows carry a BR:sha/US:sha key and a status_file
    # pointer; ready details (including the Markdown path/hash) live in that file.
    for aggregate in summary.get("filings", []):
        key = str(aggregate.get("key", ""))
        if source_keys is not None and key not in source_keys:
            continue
        if ":" in key:
            country, source_sha = key.split(":", 1)
        else:  # retain support for older flat status summaries
            country, source_sha = aggregate.get("country", ""), str(aggregate.get("source_sha256", ""))
        country, source_sha = str(country).upper(), str(source_sha).lower()
        if aggregate.get("status") != "ready":
            waiting += 1
            continue
        status = aggregate
        status_file = aggregate.get("status_file")
        if status_file:
            try:
                status = read_json(args.out_dir / str(status_file))
            except (OSError, ValueError, TypeError):
                read_errors += 1
                out.append({"country": country, "strategy": "unspecified", "format": "unknown",
                            "table_rich": False, "multi_page": False, "source_id": "", "source_sha256": source_sha,
                            "status": "read_error", "reasons": ["ready status artifact missing or unreadable"]})
                continue
        source = rows.get(country, {}).get(source_sha, {})
        q = queues.get(country, {}).get(source_sha, {})
        ident = status.get("source_id", "")
        reasons = []
        mdpath = args.out_dir / str(status.get("markdown", ""))
        text = ""
        if not SHA.fullmatch(source_sha) or source_sha != str(source.get("sha256", "")).lower() or source_sha != str(q.get("source_sha256", "")).lower():
            reasons.append("source SHA identity mismatch")
        declared = {str(source[k]) for k in ("document_id", "filing_id") if source.get(k)}
        if not ident or (declared and ident not in declared) or ident != q.get("source_id"):
            reasons.append("source ID identity mismatch")
        try:
            raw = mdpath.read_bytes()
            text = raw.decode("utf-8")
            if sha(raw) != status.get("markdown_sha256"):
                reasons.append("Markdown file SHA mismatch")
            if f"<!-- {country} | {ident} | {source_sha} -->" not in text:
                reasons.append("Markdown source header mismatch")
        except (OSError, UnicodeError):
            reasons.append("Markdown file missing or unreadable")
            read_errors += 1
        # Compare against the exact local text cache consumed by the builder.
        fmt = str(q.get("format") or q.get("kind") or source.get("format", "")).lower()
        if fmt == "pdf":
            expected_pages = int(q.get("page_count") or source.get("physical_pages") or 0)
            page_rows = status.get("pages", [])
            seen = [int(p.get("page") or 0) for p in page_rows if p.get("page") is not None]
            if expected_pages < 1 or seen != list(range(1, expected_pages + 1)) or any(p.get("status") != "ready" for p in page_rows):
                reasons.append("physical page anchors incomplete or unexpected")
        ref_parts = []
        reference = ""
        source_html = None
        raw_error = False
        if fmt == "pdf":
            expected_pages = int(q.get("page_count") or source.get("physical_pages") or 0)
            pages = range(1, expected_pages + 1) if expected_pages > 0 else [
                int(p.get("page") or 0) for p in pending_pages.get(country, []) if p.get("source_sha256") == source_sha]
            for page in pages:
                key = q.get("cache_key")
                candidates = [args.br_queue.parent if country == "BR" else args.us_queue.parent]
                paths = [root / "pages" / str(key) / f"p{page:04d}.txt" for root in candidates]
                linked = Path(str(source.get("text_link", ""))) if country == "BR" and source.get("text_link") else None
                if linked:
                    linked = linked if linked.is_absolute() else args.br_edition / linked
                    paths.insert(0, linked.parent / f"p{page:04d}.txt")
                paths += [args.br_edition / "processed-native" / "pages" / str(key) / f"p{page:04d}.txt",
                          args.br_edition / "processed-reserve" / "pages" / str(key) / f"p{page:04d}.txt"]
                path = next((p for p in paths if p.is_file()), None)
                if path:
                    ref_parts.append(path.read_text(encoding="utf-8", errors="replace"))
            reference = "\n".join(ref_parts)
        elif q.get("resolved_path"):
            verified, err = _load_verified_raw_reference(str(q["resolved_path"]), country, fmt, source_sha, args)
            if isinstance(verified, VisibleHTMLParser):
                source_html = verified
                reference = "".join(source_html.parts)
            else:
                reference = verified
            if err:
                reasons.append(err)
                read_errors += 1
                raw_error = True
        else:
            rel = q.get("text_path")
            roots = [args.br_queue.parent if country == "BR" else args.us_queue.parent, args.step2_root, Path.cwd()]
            if country == "BR" and source.get("text_link"):
                linked = Path(str(source["text_link"]))
                linked = linked if linked.is_absolute() else args.br_edition / linked
                if linked.is_file():
                    ref_parts.append(linked.read_text(encoding="utf-8", errors="replace"))
            for root in roots:
                if ref_parts:
                    break
                path = root / str(rel or "")
                if rel and path.is_file():
                    ref_parts.append(path.read_text(encoding="utf-8", errors="replace")); break
            reference = "\n".join(ref_parts)
        output = _read_markdown(text, html_soft_wrap=fmt in HTML_FORMATS or source_html is not None)
        missing = tokens(reference) - tokens("".join(output.parts))
        if reference and missing:
            reasons.append("numeric token attrition: " + ", ".join(f"{x}×{n}" for x, n in list(sorted(missing.items()))[:4]))
        elif not reference and not raw_error:
            # An absent source cache prevents comparison; it is an audit read error,
            # not evidence that the generated Markdown lost content.
            read_errors += 1
        if source_html is not None and (missing_rows := source_html.numeric_rows - output.numeric_rows):
            reasons.append(f"numeric table row mismatch: {sum(missing_rows.values())} source row(s)")
        qformat = str(q.get("format") or q.get("kind") or source.get("format", "unknown")).lower()
        strategy = str(q.get("strategy") or source.get("strategy") or "unspecified")
        out.append({"country": country, "strategy": strategy, "format": qformat,
                    "table_rich": text.count("|") >= 12, "multi_page": len(status.get("pages", [])) > 1, "source_id": ident,
                    "source_sha256": source_sha, "status": "flagged" if reasons else "pass",
                    "reasons": reasons[:5], "locator": "document header" if reasons else "validated identity and hashes"})
    # Deterministic first-review sample: take pass and flag from each country/format stratum.
    rng = random.Random(args.seed)
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in out:
        groups.setdefault((row["country"], row["format"], row["status"]), []).append(row)
    sample = []
    for key in sorted(groups):
        chosen = sorted(groups[key], key=lambda x: (sha((str(args.seed)+x["source_sha256"]).encode()), x["source_id"]))[:args.per_stratum]
        sample.extend(chosen)
    # Add one representative complex ready output if present; only metadata is emitted.
    complex_rows = [x for x in out if x["status"] == "pass" and (x["table_rich"] or x["multi_page"])]
    if complex_rows:
        sample.append(min(complex_rows, key=lambda x: (sha((str(args.seed)+x["source_sha256"]).encode()), x["source_id"])))
    result = {"schema": "markdown-attrition-audit-v2", "triage_only": True, "seed": args.seed,
              "counts": {"pass": sum(x["status"] == "pass" for x in out), "flagged": sum(x["status"] == "flagged" for x in out),
                         "waiting": waiting, "read_errors": read_errors, "ready_audited": len(out)},
              "reason_counts": dict(Counter(reason.split(":", 1)[0] for row in out
                                            for reason in row.get("reasons", [])) .most_common(12)),
              "records": out, "first_review_sample": sample}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--br-edition", type=Path, required=True)
    p.add_argument("--br-manifest", type=Path)
    p.add_argument("--br-pending", type=Path)
    p.add_argument("--br-queue", type=Path, required=True)
    p.add_argument("--us-manifest", type=Path, required=True)
    p.add_argument("--us-queue", type=Path, required=True)
    p.add_argument("--step2-root", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--per-stratum", type=int, default=1)
    return p


if __name__ == "__main__":
    try:
        result = audit(parser().parse_args())
        print(json.dumps({"counts": result["counts"], "sample_size": len(result["first_review_sample"])}))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"audit_markdown.py: error: {exc}", file=sys.stderr)
        raise SystemExit(2)
