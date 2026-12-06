"""Certify single-column prose on an original, independently extracted PDF page."""
from __future__ import annotations

from collections import Counter
from hashlib import file_digest, sha256
from pathlib import Path
import re
import unicodedata
from typing import Any, Iterable

import recover_pdf_tables as layout

REVISION = "pdf-ordered-prose-v1"
WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)
LIST_MARKER = re.compile(r"(?:\(?[a-zivx\d]{1,5}[.)-]|[•·–])", re.IGNORECASE)
NON_PROSE_ROLES = {
    "Table", "TR", "TD", "TH", "THead", "TBody", "TFoot", "Figure", "Formula", "Form", "NonStruct",
}


def fingerprint() -> dict[str, str]:
    return {"revision": REVISION, "sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "layout_sha256": sha256(Path(layout.__file__).read_bytes()).hexdigest()}


def roles(nodes: Iterable[dict[str, Any]]) -> set[str]:
    output = set()
    for node in nodes:
        output.add(node["type"])
        output.update(roles(node.get("children", [])))
    return output


def ordered_characters(text: str) -> str:
    return "".join(unicodedata.normalize("NFC", text).split())


def persistent_gutter(lines: list[list[layout.Word]]) -> bool:
    gaps = [[(a["x1"], b["x0"]) for a, b in zip(line, line[1:]) if b["x0"] - a["x1"] >= 10]
            for line in lines]
    for i, (upper, lower) in enumerate(zip(lines, lines[2:])):
        if lower[0]["top"] - upper[0]["top"] <= 45 and any(
            min(a[1], b[1], c[1]) - max(a[0], b[0], c[0]) >= 7
            for a in gaps[i] for b in gaps[i + 1] for c in gaps[i + 2]
        ):
            return True
    return False


def margin_artifact(image: dict[str, Any], height: float) -> bool:
    return (image.get("tag") == "Artifact" and image["height"] <= 64 and image["width"] <= 220
            and (image["bottom"] <= 80 or image["top"] >= height - 65))


def certify(page: Any, local: str) -> tuple[str, dict[str, Any]]:
    chars = [c for c in page.chars if c["text"].strip()]
    if not chars or any(not c["upright"] for c in chars):
        raise layout.UncertainPage("unverified_prose_glyphs")
    words = page.extract_words(return_chars=True)
    if Counter(map(id, chars)) != Counter(id(c) for w in words for c in w["chars"] if c["text"].strip()):
        raise layout.UncertainPage("unowned_prose_glyphs")
    source_lines = layout._line_text(words)
    if ordered_characters("\n".join(source_lines)) != ordered_characters(local):
        raise layout.UncertainPage("prose_reading_order_mismatch")
    local_check = layout._verify_local(words, local)

    tagged = "StructTreeRoot" in page.pdf.doc.catalog
    tag_roles = roles(page.structure_tree) if tagged else set()
    if tag_roles & NON_PROSE_ROLES or tagged and not tag_roles.intersection({"P", "L"}):
        raise layout.UncertainPage("nonprose_source_roles")
    if page.find_tables(layout.RULED_SETTINGS):
        raise layout.UncertainPage("source_ruled_regions")
    if any(not margin_artifact(image, page.height) for image in page.images):
        raise layout.UncertainPage("unclassified_source_image")

    physical_lines = layout._lines(words)
    lines = [line for line in physical_lines if min(w["top"] for w in line) >= 42
             and max(w["bottom"] for w in line) <= page.height - 42]
    if len(lines) < 8:
        raise layout.UncertainPage("insufficient_body_lines")
    box = layout._bounds([word for line in lines for word in line])
    width = box[2] - box[0]
    if width < 240 or any(
        graphic["height"] > 1.5 and graphic["width"] > 1.5
        and layout._intersects(box, layout._box(graphic))
        for graphic in [*page.edges, *page.curves]
    ):
        raise layout.UncertainPage("uncertified_body_graphics")

    paragraphs = 0
    numeric_endings = []
    body_line_ids = {id(line) for line in lines}
    for line in physical_lines:
        for i, (a, b) in enumerate(zip(line, line[1:])):
            gap = b["x0"] - a["x1"]
            list_indent = i == 0 and LIST_MARKER.fullmatch(a["text"]) and len(line) >= 5
            if gap < -0.5 or gap >= 17 and not list_indent:
                raise layout.UncertainPage("nonprose_word_alignment")
        text = " ".join(word["text"] for word in line)
        if re.search(r"\.{4,}", text):
            raise layout.UncertainPage("nonprose_leaders")
        if (id(line) in body_line_ids and len(WORD.findall(text)) >= 8
                and line[-1]["x1"] - line[0]["x0"] >= 0.65 * width):
            paragraphs += 1
        numeric_endings.append(line[-1]["x1"] if layout.VALUE.fullmatch(line[-1]["text"]) else None)
    if persistent_gutter(physical_lines) or any(
        all(x is not None for x in three) and max(three) - min(three) <= 1.5
        for three in zip(numeric_endings, numeric_endings[1:], numeric_endings[2:])
    ):
        raise layout.UncertainPage("repeated_prose_columns")
    if paragraphs < 6 or paragraphs / len(lines) < (0.55 if tagged else 0.68):
        raise layout.UncertainPage("weak_paragraph_evidence")
    return f"<p>{layout._escaped_lines(words)}</p>\n", {
        "kind": "verified_prose", "method": "tagged_ordered_paragraphs" if tagged else "ordered_paragraph_geometry",
        "local_check": local_check, "body_bbox": box, "body_lines": len(lines),
        "paragraph_lines": paragraphs, "source_words": len(words), "source_roles": sorted(tag_roles),
        "margin_artifacts": [layout._box(image) for image in page.images],
    }


def recover(pdf_path: str | Path, page: int, text: str) -> dict[str, Any]:
    import pdfplumber
    from pdfminer.pdfexceptions import PDFException
    from pdfminer.psparser import PSException

    result: dict[str, Any] = {"status": "held", "markdown": None}
    try:
        with Path(pdf_path).open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            with pdfplumber.open(source, pages=[page]) as pdf:
                if not pdf.pages or pdf.pages[0].page_number != page:
                    raise layout.UncertainPage("physical_page_out_of_range")
                markdown, proof = certify(pdf.pages[0], text)
    except layout.UncertainPage as error:
        return {**result, "reason": str(error)}
    except (OSError, PDFException, PSException, TypeError, KeyError, StopIteration, IndexError, ValueError):
        return {**result, "reason": "unusable_prose_source"}
    return {"status": "ready", "reason": None, "markdown": markdown,
            "provenance": {**proof, "pdf_sha256": digest, "physical_page": page,
                           "local_text_sha256": sha256(text.encode("utf-8")).hexdigest()}}
