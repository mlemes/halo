"""Local, source-faithful Markdown rendering for native filing formats."""

from __future__ import annotations

import html
import html.parser
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from process_local_sources import (
    W_NS,
    clean_text,
    decode_text,
    docx_element_text,
    extract_local_text,
    remove_sec_spacing_spans,
)

RENDERER_REVISION = "markdown-native-v12"
HTML_BLOCK_TAGS = {
    "address", "article", "blockquote", "div", "footer", "header", "main", "nav",
    "p", "section", "table", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
}
IX_CONTENT_WRAPPERS = {"ix:continuation", "ix:exclude", "ix:nonnumeric"}
PARAGRAPH_END_START_TAGS = HTML_BLOCK_TAGS | {
    "aside", "center", "details", "dialog", "dir", "dl", "fieldset", "figcaption",
    "figure", "form", "hgroup", "hr", "menu", "pre", "search", "summary",
}
PARAGRAPH_SCOPE_BOUNDARIES = {
    "applet", "body", "button", "caption", "html", "marquee", "object",
    "table", "td", "template", "th",
}
WINGDINGS_2 = re.compile(
    r"""(?:^|;)\s*font-family\s*:\s*(?:"wingdings 2"|'wingdings 2'|wingdings 2)\s*(?:[;,]|$)""", re.I
)


def transcribe_wingdings_2_checkbox(text: str) -> str:
    """Transcribe the source's standalone empty checkbox glyph."""
    return text.replace("£", "☐") if text.strip() == "£" else text


@dataclass
class _Node:
    tag: str
    attrs: dict[str, str | None] = field(default_factory=dict)
    children: list["_Node | str"] = field(default_factory=list)


class _TreeParser(html.parser.HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("root")
        self.stack = [self.root]
        self.hidden = 0
        self.ix_header = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        values = dict(attrs)
        # SEC PAGE markers may occur inline, after real content. They are
        # separators in the source stream, so consume the tag without adding
        # a node or changing the current parent.
        if tag == "page":
            return
        if tag == "ix:header":
            self.ix_header += 1
            return
        if self.ix_header:
            return
        style = (values.get("style") or "").lower().replace(" ", "")
        is_hidden = (tag == "ix:hidden" or "hidden" in values or (values.get("aria-hidden") or "").lower() == "true"
                     or "display:none" in style or "visibility:hidden" in style
                     or "mso-hide:all" in style or "display:none" in (values.get("class") or "").lower())
        if is_hidden:
            if tag not in self.VOID:
                self.hidden += 1
            return
        if self.hidden:
            if tag not in self.VOID:
                self.hidden += 1
            return
        if tag in PARAGRAPH_END_START_TAGS:
            # EDGAR HTML can omit </p>. Implicitly close the paragraph before
            # attaching a block so later tables do not become inline prose.
            for index in range(len(self.stack) - 1, 0, -1):
                current = self.stack[index].tag
                if current == "p":
                    del self.stack[index:]
                    break
                if current in PARAGRAPH_SCOPE_BOUNDARIES:
                    break
        node = _Node(tag, values)
        self.stack[-1].children.append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "page":
            return
        if tag == "ix:header" and self.ix_header:
            self.ix_header -= 1
            return
        if self.ix_header:
            return
        if self.hidden:
            self.hidden -= 1
            return
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data: str) -> None:
        if not self.hidden and not self.ix_header:
            if WINGDINGS_2.search(self.stack[-1].attrs.get("style") or ""):
                data = transcribe_wingdings_2_checkbox(data)
            self.stack[-1].children.append(data)


def _inline(node: _Node) -> str:
    out = ""
    for child in node.children:
        if isinstance(child, str):
            out += child
        elif child.tag == "br":
            out += "<br>"
        elif child.tag in {"script", "style", "ix:hidden", "ix:header"}:
            continue
        else:
            out += _inline(child)
    return re.sub(r"[\t ]+", " ", out)


def _prose(value: str) -> str:
    # Formatting whitespace in HTML must not become a blank line or hard
    # break in Markdown. Explicit HTML breaks already have their own tag.
    value = clean_text(value)
    return re.sub(r"[ \t]*\n(?:[ \t]*\n)+[ \t]*|(?<=\\)\n[ \t]*", " ", value)


def _has_tag(node: _Node, tags: set[str]) -> bool:
    return any(isinstance(c, _Node) and (c.tag in tags or _has_tag(c, tags)) for c in node.children)


def _table(node: _Node) -> str:
    rows: list[list[str]] = []
    header_rows: set[int] = set()
    complex_span = False
    for child in node.children:
        if not isinstance(child, _Node):
            continue
        if child.tag == "tr":
            row_nodes = [child]
        elif child.tag in {"thead", "tbody", "tfoot"}:
            row_nodes = [x for x in child.children if isinstance(x, _Node) and x.tag == "tr"]
        else:
            continue
        for row in row_nodes:
            cells = [x for x in row.children if isinstance(x, _Node) and x.tag in {"td", "th"}]
            if cells:
                rows.append([re.sub(r"[ \t\r\n]+", " ", _inline(cell)).strip() for cell in cells])
                if child.tag == "thead" or any(cell.tag == "th" for cell in cells):
                    header_rows.add(len(rows) - 1)
                if any(cell.attrs.get(k) not in (None, "1") for cell in cells for k in ("rowspan", "colspan")):
                    complex_span = True
    if not rows:
        return ""
    # HTML retains irregular grids, spanning cells, and tables without an
    # explicit header; those structures cannot be represented faithfully as GFM.
    regular = len({len(row) for row in rows}) == 1
    if not regular or complex_span or header_rows != {0} or _has_tag(
        node, PARAGRAPH_END_START_TAGS | {"script", "style", "ix:hidden"}
    ):
        return _html_table(node)
    head = next(iter(header_rows))
    header = rows[head]
    body = [r for i, r in enumerate(rows) if i != head]
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"
    return "\n".join([line(header), line(["---"] * len(header)), *(line(row) for row in body)])


def _html_table(node: _Node) -> str:
    # Keep native markup as a compact fallback for spans and irregular grids.
    def emit(current: _Node) -> str:
        if current.tag in {"script", "style", "ix:hidden", "ix:header"}:
            return ""
        attrs = "".join(f' {k}="{html.escape(v or "", quote=True)}"' for k, v in current.attrs.items()
                        if k in {"rowspan", "colspan", "scope", "class"})
        if current.tag == "br":
            return "<br>"
        inner = "".join(html.escape(c) if isinstance(c, str) else emit(c) for c in current.children)
        return f"<{current.tag}{attrs}>{inner}</{current.tag}>"
    return emit(node)


def _is_block(node: _Node) -> bool:
    if node.tag in HTML_BLOCK_TAGS | {"td", "th", "tr", "pre"}:
        return True
    # Visible inline XBRL wrappers may carry entire HTML blocks.
    # Ordinary inline facts still belong to their surrounding prose or cell.
    return node.tag in IX_CONTENT_WRAPPERS and any(
        _is_block(child) for child in node.children if isinstance(child, _Node)
    )


def _render_blocks(node: _Node, depth: int = 0) -> list[str]:
    blocks: list[str] = []
    for child in node.children:
        if isinstance(child, str):
            text = _prose(child)
            if text:
                blocks.append(text)
            continue
        tag = child.tag
        if tag in {"script", "style", "ix:hidden", "ix:header"}:
            continue
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            blocks.append("#" * int(tag[1]) + " " + re.sub(r"[ \t\r\n]+", " ", _inline(child)).strip())
        elif tag == "table":
            rendered = _table(child)
            if rendered:
                blocks.append(rendered)
        elif tag == "li":
            blocks.append("  " * depth + "- " + _prose(_inline(child)))
        elif tag in {"p", "figcaption", "caption"}:
            text = _prose(_inline(child))
            if text:
                blocks.append(text)
        elif tag in {"ol", "ul"}:
            blocks.extend(_render_blocks(child, depth + 1))
        elif tag in {"xbrl", "html", "body", "document", "text"}:
            # EDGAR may wrap an HTML filing in an outer XBRL element.
            # Keep descendants as blocks and apply the usual hidden handling.
            blocks.extend(_render_blocks(child, depth))
        elif tag == "head":
            continue
        elif tag == "br":
            blocks.append("<br>")
        elif tag == "pre":
            blocks.append(_html_table(child))
        # In malformed legacy HTML, a td/th outside a table has no grid
        # position. Its visible contents still belong in the document flow.
        else:
            pending: list[str] = []
            def flush() -> None:
                text = _prose("".join(pending))
                if text:
                    blocks.append(text)
                pending.clear()
            for part in child.children:
                if isinstance(part, _Node) and _is_block(part):
                    flush()
                    blocks.extend(_render_blocks(_Node("root", children=[part]), depth))
                elif isinstance(part, _Node) and part.tag == "br":
                    pending.append("<br>")
                else:
                    pending.append(part if isinstance(part, str) else _inline(part))
            flush()
    return blocks


def _render_html(raw: bytes) -> str:
    if b"\x00" in raw[:1024]:
        raise ValueError("HTML source contains NUL bytes")
    parser = _TreeParser()
    value = decode_text(raw)
    # An EDGAR submission can contain multiple documents. Render only its
    # unique sequence 1 body, as the plain text extraction path does.
    if re.search(r"(?i)<DOCUMENT\s*>", value):
        docs = re.findall(r"(?is)<DOCUMENT\s*>([\s\S]*?)</DOCUMENT\s*>", value)
        primary = [doc for doc in docs if re.search(r"(?i)<SEQUENCE\s*>\s*1\b", doc)]
        if len(primary) != 1:
            raise ValueError("EDGAR submission has no unique sequence 1 document")
        match = re.search(r"(?is)<TEXT\s*>(.*?)</TEXT\s*>", primary[0])
        if not match:
            raise ValueError("EDGAR primary document has no TEXT body")
        value = match.group(1)
    parser.feed(remove_sec_spacing_spans(value))
    parser.close()
    blocks = [b.strip() for b in _render_blocks(parser.root) if b.strip()]
    return "\n\n".join(blocks)


def _sgml_tables(value: str) -> str | None:
    """Render clearly positioned SGML <S>/<C> tables as HTML grids."""
    matches = list(re.finditer(r"(?ims)^\s*<TABLE\s*>\s*([\s\S]*?)^\s*</TABLE\s*>\s*$", value))
    if not matches:
        return None
    out: list[str] = []
    cursor = 0
    for match in matches:
        out.append(value[cursor:match.start()].strip())
        body = match.group(1)
        marker_lines = [line for line in body.splitlines()
                        if len(re.findall(r"<(?:S|C)>", line, re.I)) >= 2]
        layouts = [[m.start() for m in re.finditer(r"<(?:S|C)>", line, re.I)]
                   for line in marker_lines]
        # A table can change its fixed-width geometry partway through. Since
        # this renderer does not reconstruct multiple layouts, retain the
        # complete source block instead of applying one layout to every row.
        if layouts and any(layout != layouts[0] for layout in layouts[1:]):
            out.append("```text\n" + value[match.start():match.end()] + "\n```")
            cursor = match.end()
            continue
        positions = layouts[0] if layouts else []
        # SEC S/C markers identify fixed-width cell starts. Infer the geometry
        # from the source marker line instead of assuming one filing layout.
        if (len(positions) < 2 or positions[0] > 2 or positions != sorted(set(positions))
                or any(right - left < 8 for left, right in zip(positions, positions[1:]))):
            return None
        rows = []
        for line in body.splitlines():
            if re.search(r"<(?:S|C|CAPTION)>", line, re.I):
                continue
            if not line.strip():
                continue
            starts = positions
            rows.append([line[a:(starts[i + 1] if i + 1 < len(starts) else None)].strip()
                         for i, a in enumerate(starts)])
        if not rows:
            return None
        html_rows = "".join("<tr>" + "".join("<td>" + html.escape(cell) + "</td>" for cell in row) + "</tr>" for row in rows)
        out.append("<table>" + html_rows + "</table>")
        cursor = match.end()
    out.append(value[cursor:].strip())
    return "\n\n".join(part for part in out if part)


def _docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if "word/document.xml" not in names:
                raise ValueError("DOCX lacks word/document.xml")
            root = ElementTree.fromstring(archive.read("word/document.xml"))
            styles = ElementTree.fromstring(archive.read("word/styles.xml")) if "word/styles.xml" in names else None
            footnotes = ElementTree.fromstring(archive.read("word/footnotes.xml")) if "word/footnotes.xml" in names else None
            endnotes = ElementTree.fromstring(archive.read("word/endnotes.xml")) if "word/endnotes.xml" in names else None
    except (zipfile.BadZipFile, ElementTree.ParseError) as exc:
        raise ValueError(f"invalid DOCX: {exc}") from exc
    style_map: dict[str, str] = {}
    if styles is not None:
        for style in styles.findall(".//" + W_NS + "style"):
            sid = style.get(W_NS + "styleId")
            name = style.find(W_NS + "name")
            if sid and name is not None:
                style_map[sid] = name.get(W_NS + "val", "")
    note_maps = {}
    for kind, notes in (("footnote", footnotes), ("endnote", endnotes)):
        note_maps[kind] = ({n.get(W_NS + "id", ""): clean_text(docx_element_text(n))
                            for n in notes.findall(W_NS + kind)} if notes is not None else {})
    body = root.find(W_NS + "body")
    if body is None:
        raise ValueError("DOCX document.xml lacks a body")
    blocks: list[str] = []
    def visible_children(element: ElementTree.Element) -> list[ElementTree.Element]:
        """Unwrap structured document tags while excluding their properties."""
        result: list[ElementTree.Element] = []
        for child in element:
            if child.tag == W_NS + "sdt":
                content = child.find(W_NS + "sdtContent")
                if content is not None:
                    result.extend(visible_children(content))
            elif child.tag != W_NS + "sdtPr":
                result.append(child)
        return result

    def paragraph_text(paragraph: ElementTree.Element) -> str:
        pieces: list[str] = []
        def collect(item: ElementTree.Element) -> None:
            if item.tag == W_NS + "sdt":
                content = item.find(W_NS + "sdtContent")
                if content is not None:
                    for nested in content:
                        collect(nested)
                return
            if item.tag == W_NS + "sdtPr":
                return
            if item.tag == W_NS + "t":
                pieces.append(item.text or "")
            elif item.tag == W_NS + "tab":
                pieces.append("\t")
            elif item.tag == W_NS + "br":
                pieces.append("\n")
            elif item.tag in {W_NS + "footnoteReference", W_NS + "endnoteReference"}:
                note_id = item.get(W_NS + "id", "")
                if note_id:
                    prefix = "docx" if item.tag == W_NS + "footnoteReference" else "docx-endnote"
                    pieces.append(f"[^{prefix}-{note_id}]")
                return
            for nested in item:
                collect(nested)
        for item in paragraph:
            collect(item)
        return "".join(pieces)
    def render_table(table: ElementTree.Element) -> str:
        grid = table.find(W_NS + "tblGrid")
        grid_width = len(grid.findall(W_NS + "gridCol")) if grid is not None else None
        rows = [row for row in visible_children(table) if row.tag == W_NS + "tr"]
        rendered_rows: list[list[dict[str, object]]] = []
        active: dict[int, dict[str, object]] = {}
        for row_index, row in enumerate(rows):
            trpr = row.find(W_NS + "trPr")
            before_el = trpr.find(W_NS + "gridBefore") if trpr is not None else None
            after_el = trpr.find(W_NS + "gridAfter") if trpr is not None else None
            cursor = int(before_el.get(W_NS + "val", "0")) if before_el is not None else 0
            after = int(after_el.get(W_NS + "val", "0")) if after_el is not None else 0
            if cursor < 0 or after < 0:
                raise ValueError("DOCX table has malformed grid geometry: negative row offset")
            current: dict[int, dict[str, object]] = {}
            output_cells: list[dict[str, object]] = []
            for cell in visible_children(row):
                if cell.tag != W_NS + "tc":
                    continue
                tcpr = cell.find(W_NS + "tcPr")
                span_el = tcpr.find(W_NS + "gridSpan") if tcpr is not None else None
                span = int(span_el.get(W_NS + "val", "1")) if span_el is not None else 1
                if span < 1:
                    raise ValueError("DOCX table has malformed grid geometry: invalid gridSpan")
                start, end = cursor, cursor + span
                if grid_width is not None and end > grid_width:
                    raise ValueError("DOCX table has malformed grid geometry: cell exceeds tblGrid")
                merge_el = tcpr.find(W_NS + "vMerge") if tcpr is not None else None
                merge_val = merge_el.get(W_NS + "val", "continue") if merge_el is not None else None
                content: list[str] = []
                for part in visible_children(cell):
                    if part.tag == W_NS + "p":
                        text = clean_text(paragraph_text(part))
                        if text:
                            content.append(html.escape(text))
                    elif part.tag == W_NS + "tbl":
                        content.append(render_table(part))
                record: dict[str, object] = {"start": start, "span": span,
                    "content": "<br>".join(content), "rowspan": 1}
                if merge_el is not None:
                    if merge_val == "restart":
                        output_cells.append(record)
                        for col in range(start, end):
                            current[col] = record
                    elif merge_val in {"continue", ""}:
                        matches = [active.get(col) for col in range(start, end)]
                        if (not matches or matches[0] is None or any(item is not matches[0] for item in matches)
                                or matches[0].get("start") != start or matches[0].get("span") != span):
                            raise ValueError("DOCX table has malformed grid geometry: vMerge continuation has no matching restart")
                        matches[0]["rowspan"] = int(matches[0]["rowspan"]) + 1
                        if record["content"]:
                            prior = str(matches[0]["content"])
                            matches[0]["content"] = prior + ("<br>" if prior else "") + str(record["content"])
                        for col in range(start, end):
                            current[col] = matches[0]
                    else:
                        raise ValueError("DOCX table has malformed grid geometry: invalid vMerge value")
                else:
                    output_cells.append(record)
                cursor = end
            if grid_width is not None and cursor + after != grid_width:
                raise ValueError(f"DOCX table has malformed grid geometry in row {row_index + 1}: expected {grid_width} grid columns, found {cursor + after}")
            rendered_rows.append(output_cells)
            active = current
        return "<table>" + "".join("<tr>" + "".join(
            "<td" + (f' colspan="{cell["span"]}"' if int(cell["span"]) > 1 else "") +
            (f' rowspan="{cell["rowspan"]}"' if int(cell["rowspan"]) > 1 else "") +
            ">" + str(cell["content"]) + "</td>" for cell in row) + "</tr>" for row in rendered_rows) + "</table>"

    for child in visible_children(body):
        if child.tag == W_NS + "p":
            text = clean_text(paragraph_text(child))
            ppr = child.find(W_NS + "pPr")
            style = ppr.find(W_NS + "pStyle") if ppr is not None else None
            label = style_map.get(style.get(W_NS + "val", ""), "") if style is not None else ""
            match = re.match(r"heading\s*([1-6])$", label, re.I)
            if text:
                blocks.append("#" * int(match.group(1)) + " " + text if match else text)
        elif child.tag == W_NS + "tbl":
            blocks.append(render_table(child))
    for kind, note_map in note_maps.items():
        referenced_notes = {node.get(W_NS + "id", "") for node in body.iter(W_NS + kind + "Reference")}
        prefix = "docx" if kind == "footnote" else "docx-endnote"
        for note_id, text in note_map.items():
            if note_id in referenced_notes and note_id not in {"-1", "0"} and text:
                blocks.append(f"[^{prefix}-{note_id}]: {text}")
    return "\n\n".join(b for b in blocks if b)


def render_native(raw_path: Path, fmt: str) -> str:
    """Render HTML, DOCX, or plain text/SEC-container bytes to Markdown."""
    path = Path(raw_path)
    format_name = fmt.lower().lstrip(".")
    if format_name in {"htm", "html"}:
        return _render_html(path.read_bytes())
    if format_name == "docx":
        return _docx(path)
    if format_name in {"text", "txt", "sec", "sgml"}:
        # Existing helper unwraps SEC submission containers and preserves the
        # fixed-width lines after removing content-free SGML markers.
        raw = decode_text(path.read_bytes())
        # SEC wrappers can contain plain SGML tables as well as HTML. Select
        # sequence 1 before applying either renderer so exhibit tables cannot leak.
        if re.search(r"(?is)<DOCUMENT\s*>", raw):
            docs = re.findall(r"(?is)<DOCUMENT\s*>([\s\S]*?)</DOCUMENT\s*>", raw)
            primary = [doc for doc in docs if re.search(r"(?i)<SEQUENCE\s*>\s*1\b", doc)]
            if len(primary) != 1:
                raise ValueError("EDGAR submission has no unique sequence 1 document")
            match = re.search(r"(?is)<TEXT\s*>([\s\S]*?)</TEXT\s*>", primary[0])
            if not match:
                raise ValueError("EDGAR primary document has no TEXT body")
            raw = match.group(1)
            if re.search(r"(?is)<(?:html|body)\b", raw):
                return _render_html(raw.encode("utf-8"))
            sgml = _sgml_tables(raw)
            if sgml is not None:
                return sgml
        if not re.search(r"(?is)<(?:html|body|DOCUMENT)\b", raw):
            sgml = _sgml_tables(raw)
            if sgml is not None:
                return sgml
            # Keep explicit SGML table boundaries and marker positions. These
            # are evidence of fixed-width columns, but not enough to invent
            # semantic headings; retain the table as source-faithful text.
            raw = re.sub(r"(?im)^\s*<TABLE\s*>\s*$", "\n```text\n", raw)
            raw = re.sub(r"(?im)^\s*</TABLE\s*>\s*$", "\n```\n", raw)
            raw = re.sub(r"(?im)^\s*<(?:DOCUMENT|PAGE)\s*>\s*$", "", raw)
            raw = re.sub(r"(?im)^\s*</(?:DOCUMENT|PAGE)\s*>\s*$", "", raw)
            # Preserve S/C tags in the fenced region: their literal locations
            # identify source columns, and blank cells remain represented.
            if "```text" in raw:
                raw = re.sub(r"\n{3,}", "\n\n", raw)
                return raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
        if re.search(r"(?is)<(?:html|body)\b", raw):
            return _render_html(raw.encode("utf-8"))
        if re.search(r"(?im)^\s*<(?:DOCUMENT|PAGE|TABLE|CAPTION|S|C)\s*>\s*$", raw):
            return extract_local_text(path)
        return raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    raise ValueError(f"unsupported native format: {fmt}")
