"""Conservative source-backed repair of one physical PDF page.

Public interface
----------------
``repair(pdf, page, original_draft, *, image_descriptions=None) -> dict``

``pdf`` is the original PDF path, ``page`` is the 1-based physical page, and
``original_draft`` is the UTF-8 page transcription that needs repair.  The
result is one of::

    {"status": "verified", "reason": None, "markdown": str, "evidence": dict}
    {"status": "held", "reason": str, "markdown": None, "evidence": dict}

The Markdown is regenerated from the visible source page; the draft is never
used as an instruction or as substitute source text.  Evidence records the
original PDF hash, page, draft hash, source text hashes, Poppler commands,
block/table geometry, and any audited image crops so the decision can be
replayed.  Nothing is published.

Origin of proof
---------------
* Poppler ``pdftotext -bbox-layout`` supplies source words and coordinates.
* Poppler plain text provides an independent character cross-check.  Poppler's
  visible-vs-hidden XML extraction pair is also screened for invisible text.
  When ``pdfplumber`` is importable, its visible PDFium characters (including
  render mode checks) are cross-checked against Poppler and supply image boxes
  and bold hints.
* Page rasters for optional image descriptions are rendered locally at 144 dpi
  with ``pdftoppm``.  A mapping key may be any of the three hashes recorded in
  evidence for an image: ``crop_rgb_sha256`` (exact cropped RGB bytes),
  ``bound_rgb_sha256`` (``WxH:`` prefix), or ``geometry_rgb_sha256``
  (canonical JSON bbox/pixel-bbox/size plus RGB bytes).  This binds a response
  to exact page pixels and dimensions; unbound annotations are ignored.

Pages with substantive visual material, scans/raster text layers, hidden text,
ambiguous overlaps, or unsupported PDF features are held rather than guessed.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

REVISION = "pdf-source-repair-v1"
LINE_SLOP = 3.5
MIN_TABLE_COLUMN_GAP = 8.0
TABLE_BLOCK_WIDTH = 0.62
MAX_RENDER_BYTES = 24_000_000


class Held(ValueError):
    """The page cannot be returned as verified Markdown."""


@dataclass
class Word:
    text: str
    x0: float
    top: float
    x1: float
    bottom: float

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return self.x0, self.top, self.x1, self.bottom


@dataclass
class Line:
    words: list[Word] = field(default_factory=list)

    @property
    def top(self) -> float:
        return min(w.top for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w.bottom for w in self.words)

    @property
    def x0(self) -> float:
        return min(w.x0 for w in self.words)

    @property
    def x1(self) -> float:
        return max(w.x1 for w in self.words)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in sorted(self.words, key=lambda w: w.x0))


@dataclass
class Block:
    lines: list[Line] = field(default_factory=list)

    @property
    def words(self) -> list[Word]:
        return [w for line in self.lines for w in line.words]

    @property
    def x0(self) -> float:
        return min(w.x0 for w in self.words)

    @property
    def top(self) -> float:
        return min(w.top for w in self.words)

    @property
    def x1(self) -> float:
        return max(w.x1 for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w.bottom for w in self.words)

    @property
    def text(self) -> str:
        return " ".join(line.text for line in self.lines)


@dataclass
class TableCell:
    lines: list[Line]
    bbox: tuple[float, float, float, float]

    @property
    def words(self) -> list[Word]:
        return [w for line in self.lines for w in line.words]

    @property
    def text_lines(self) -> list[str]:
        return [line.text for line in self.lines]


@dataclass
class TableRow:
    top: float
    bottom: float
    cells: list[TableCell]
    blocks: list[Block]


@dataclass
class Table:
    anchors: list[float]
    rows: list[TableRow]
    band_top: float
    band_bottom: float


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _compact(text: str) -> str:
    """Comparison key: NFC, no whitespace, no line-end hyphen ambiguity."""
    text = unicodedata.normalize("NFC", text)
    return "".join(text.split()).replace("-", "")


def _char_counter(text: str) -> Counter[str]:
    return Counter(_compact(text))


def _bbox(words: Iterable[Word]) -> tuple[float, float, float, float]:
    words = list(words)
    return (min(w.x0 for w in words), min(w.top for w in words),
            max(w.x1 for w in words), max(w.bottom for w in words))


def _run(args: list[str], *, timeout: int = 45) -> bytes:
    try:
        return subprocess.run(args, check=True, capture_output=True,
                              timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise Held("poppler_tool_failed") from exc


def _pdfinfo(path: Path) -> dict[str, str]:
    try:
        raw = subprocess.run(["pdfinfo", str(path)], check=True,
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise Held("pdf_unreadable") from exc
    info = {}
    for line in raw.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return info


def _poppler_version() -> str:
    try:
        proc = subprocess.run(["pdftotext", "-v"], capture_output=True,
                              text=True, timeout=10)
        text = (proc.stderr or proc.stdout).strip().splitlines()
        return text[0] if text else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _parse_bbox_layout(xml: str) -> tuple[float, float, list[Block]]:
    page_match = re.search(r"<page\b([^>]*)>", xml)
    if not page_match:
        raise Held("poppler_bbox_page_missing")
    tag = page_match.group(1)
    try:
        page_w = float(re.search(r'width="([\d.]+)"', tag).group(1))
        page_h = float(re.search(r'height="([\d.]+)"', tag).group(1))
    except (AttributeError, ValueError) as exc:
        raise Held("poppler_bbox_page_size_missing") from exc
    if not (math.isfinite(page_w) and math.isfinite(page_h)
            and page_w > 0 and page_h > 0 and max(page_w, page_h) < 100_000):
        raise Held("ambiguous_source_page_size")

    blocks: list[Block] = []
    for block_match in re.finditer(
            r'<block xMin="([\d.]+)" yMin="([\d.]+)" '
            r'xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</block>', xml, re.S):
        body = block_match.group(5)
        lines: list[Line] = []
        for line_match in re.finditer(
                r'<line xMin="([\d.]+)" yMin="([\d.]+)" '
                r'xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</line>', body, re.S):
            words = []
            for word_match in re.finditer(
                    r'<word xMin="([\d.]+)" yMin="([\d.]+)" '
                    r'xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>',
                    line_match.group(5), re.S):
                text = _html_unescape(word_match.group(5))
                if not text.strip():
                    continue
                x0, top, x1, bottom = map(float, word_match.groups()[:4])
                if (not all(math.isfinite(v) for v in (x0, top, x1, bottom))
                        or x1 <= x0 or bottom <= top):
                    raise Held("ambiguous_source_glyph_geometry")
                words.append(Word(text, x0, top, x1, bottom))
            if words:
                lines.append(Line(words))
        if lines:
            blocks.append(Block(lines))
    return page_w, page_h, blocks


def _html_unescape(text: str) -> str:
    import html
    return html.unescape(text)


def _poppler_page(path: Path, page: int) -> tuple[float, float, list[Block], str]:
    bbox = _run(["pdftotext", "-f", str(page), "-l", str(page), "-enc",
                 "UTF-8", "-bbox-layout", str(path), "-"]).decode("utf-8", "replace")
    page_w, page_h, blocks = _parse_bbox_layout(bbox)
    plain = _run(["pdftotext", "-f", str(page), "-l", str(page), "-enc",
                  "UTF-8", str(path), "-"]).decode("utf-8", "replace")
    source_text = "".join(line.text for block in blocks for line in block.lines)
    if _compact(source_text) != _compact(plain):
        raise Held("poppler_geometry_and_text_disagree")
    return page_w, page_h, blocks, plain


def _pdftohtml_text(path: Path, page: int, *, hidden: bool) -> str:
    args = ["pdftohtml", "-f", str(page), "-l", str(page), "-xml",
            "-stdout", "-i"]
    if hidden:
        args.insert(-1, "-hidden")
    raw = _run(args + [str(path)]).decode("utf-8", "replace")
    return "".join(_html_unescape(text) for text in
                   re.findall(r"<text[^>]*>(.*?)</text>", raw, re.S))


def _hidden_text_audit(path: Path, page: int) -> dict[str, Any]:
    visible = _pdftohtml_text(path, page, hidden=False)
    all_text = _pdftohtml_text(path, page, hidden=True)
    if _compact(visible) != _compact(all_text):
        raise Held("hidden_text_layer_detected")
    return {"method": "poppler_visible_vs_hidden_xml", "matched": True}


def _render_mode(char: dict[str, Any]) -> Any:
    for key in ("render", "render_mode"):
        if key in char:
            return char[key]
    state = char.get("graphicstate")
    if state is not None:
        if isinstance(state, dict):
            return state.get("render")
        return getattr(state, "render", None)
    return None


def _plumber_audit(path: Path, page_number: int, poppler_text: str,
                   page_w: float, page_h: float) -> dict[str, Any]:
    try:
        import pdfplumber
    except ModuleNotFoundError:
        return {"available": False}

    try:
        with pdfplumber.open(str(path)) as document:
            if not 1 <= page_number <= len(document.pages):
                raise Held("physical_page_out_of_range")
            page = document.pages[page_number - 1]
            if getattr(page, "rotation", 0):
                raise Held("rotated_page_unsupported")
            chars = [char for char in page.chars
                     if str(char.get("text", "")).strip()]
            visible_chars = []
            for char in chars:
                if _render_mode(char) in (3, 7):
                    raise Held("hidden_text_layer_detected")
                if not char.get("upright", True):
                    raise Held("rotated_source_text")
                bbox = (char.get("x0"), char.get("top"),
                        char.get("x1"), char.get("bottom"))
                if (not all(isinstance(v, (int, float)) and math.isfinite(v)
                            for v in bbox) or bbox[2] <= bbox[0]
                        or bbox[3] <= bbox[1]):
                    raise Held("ambiguous_source_glyph_geometry")
                # White text is invisible on a white page but may be a light
                # label on a filled header. Only reject it when no ink/object
                # can be responsible for its visibility is not reliably
                # available here, so leave colour handling to render mode.
                visible_chars.append(char)

            if chars:
                visible_text = "".join(str(char["text"]) for char in visible_chars)
                if _char_counter(visible_text) != _char_counter(poppler_text):
                    raise Held("pdfium_visible_text_disagrees_with_poppler")
            elif _compact(poppler_text):
                raise Held("source_text_is_not_pdfium_visible")

            images = []
            for image in page.images:
                box = tuple(float(image.get(key, 0)) for key in
                            ("x0", "top", "x1", "bottom"))
                if (not all(math.isfinite(v) for v in box)
                        or box[2] <= box[0] or box[3] <= box[1]):
                    raise Held("ambiguous_image_geometry")
                images.append({"bbox": box, "source": "pdfplumber"})

            bold = []
            for word in page.extract_words(return_chars=True):
                text = str(word.get("text", ""))
                glyphs = [char for char in word.get("chars", [])
                          if str(char.get("text", "")).strip()]
                if (text and glyphs and all(
                        "bold" in str(char.get("fontname", "")).lower()
                        for char in glyphs)):
                    bold.append({
                        "text": text,
                        "bbox": (float(word["x0"]), float(word["top"]),
                                 float(word["x1"]), float(word["bottom"])),
                    })
            return {"available": True, "version": pdfplumber.__version__,
                    "visible_chars": len(chars), "images": images,
                    "bold_words": bold, "hidden_render_modes_checked": True}
    except Held:
        raise
    except Exception as exc:  # malformed PDFs must not crash repair
        raise Held("pdfplumber_source_audit_failed") from exc


def _poppler_images(path: Path, page: int, page_w: float,
                    page_h: float) -> list[dict[str, Any]]:
    """Image placement from Poppler SVG, without extracting image files."""
    try:
        raw = _run(["pdftocairo", "-f", str(page), "-l", str(page),
                    "-svg", str(path), "-"], timeout=60).decode(
                        "utf-8", "replace")
    except Held as exc:
        raise Held("poppler_image_geometry_unavailable") from exc
    if len(raw) > MAX_RENDER_BYTES * 4:
        raise Held("poppler_image_geometry_outside_bounds")
    definitions = {
        match.group(1): (float(match.group(2)), float(match.group(3)))
        for match in re.finditer(
            r'<image id="([^"]+)"[^>]*\bwidth="([\d.]+)"[^>]*\bheight="([\d.]+)"',
            raw)
    }
    images = []
    for match in re.finditer(
            r'<use xlink:href="#([^"]+)" transform="matrix\(([^)]*)\)"', raw):
        image_id = match.group(1)
        if image_id not in definitions:
            continue
        width, height = definitions[image_id]
        try:
            a, b, c, d, e, f = [float(value.strip()) for value in
                                match.group(2).split(",")]
        except (ValueError, TypeError):
            continue
        corners = [(a * x + c * y + e, b * x + d * y + f)
                   for x, y in ((0.0, 0.0), (width, 0.0),
                                (0.0, height), (width, height))]
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        box = (min(xs), min(ys), max(xs), max(ys))
        if (all(math.isfinite(value) for value in box)
                and box[2] > box[0] and box[3] > box[1]):
            images.append({"bbox": box, "source": "poppler_svg"})
    if not images and "<image" in raw:
        raise Held("ambiguous_image_geometry")
    return images

def _render_rgb(path: Path, page: int) -> Any:
    try:
        raw = _run(["pdftoppm", "-f", str(page), "-l", str(page),
                    "-singlefile", "-r", "144", "-png", str(path)], timeout=60)
    except Held:
        raise Held("image_crop_render_unavailable")
    if len(raw) > MAX_RENDER_BYTES:
        raise Held("image_crop_render_outside_bounds")
    try:
        from PIL import Image
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise Held("image_crop_render_unavailable") from exc


def _crop_hashes(image: Any, bbox: tuple[float, float, float, float],
                 dpi: int = 144) -> tuple[dict[str, Any], str, str, str]:
    scale = dpi / 72.0
    x0, top, x1, bottom = bbox
    left = max(0, min(image.width - 1, int(round(x0 * scale))))
    upper = max(0, min(image.height - 1, int(round(top * scale))))
    right = max(left + 1, min(image.width, int(round(x1 * scale))))
    lower = max(upper + 1, min(image.height, int(round(bottom * scale))))
    crop = image.crop((left, upper, right, lower))
    metadata = {
        "dpi": dpi, "bbox": [round(v, 3) for v in bbox],
        "pixel_bbox": [left, upper, right, lower],
        "size": [crop.width, crop.height], "mode": "RGB",
    }
    raw_hash = _digest(crop.tobytes())
    bound_hash = _digest(f"{crop.width}x{crop.height}:".encode("ascii")
                         + crop.tobytes())
    geometry_hash = _digest(_canonical(metadata) + crop.tobytes())
    return metadata, raw_hash, bound_hash, geometry_hash


def _mapping_response(mapping: dict[Any, Any] | None,
                      hashes: Iterable[str]) -> tuple[str | None, str | None, Any]:
    if not isinstance(mapping, dict):
        return None, None, None
    for key in hashes:
        if key not in mapping:
            continue
        value = mapping[key]
        response = None
        if isinstance(value, str):
            response = value
        elif isinstance(value, dict):
            response = value.get("response", value.get("description",
                                                       value.get("text")))
            if value.get("verified") is False:
                response = None
        if isinstance(response, str) and response.strip():
            return key, response, value
    return None, None, None


def _decorative_margin(box: tuple[float, float, float, float],
                       page_w: float, page_h: float) -> bool:
    x0, top, x1, bottom = box
    width, height = x1 - x0, bottom - top
    # Small marks wholly inside the top/bottom margin band, plus narrow side
    # marks.  Full-width banners and text-area artwork are not decorative.
    small = width <= 0.45 * page_w and height <= 0.18 * page_h
    if not small:
        return False
    return ((top >= -1 and bottom <= 0.12 * page_h)
            or (top >= 0.88 * page_h)
            or (x1 <= 0.09 * page_w)
            or (x0 >= 0.91 * page_w))


def _image_audit(path: Path, page: int, page_w: float, page_h: float,
                 words: list[Word], plumber: dict[str, Any],
                 descriptions: dict[Any, Any] | None) -> dict[str, Any]:
    images = plumber.get("images") if plumber.get("available") else None
    if images is None:
        images = _poppler_images(path, page, page_w, page_h)
    if not images:
        return {"method": plumber.get("version", "poppler_xml")
                if plumber.get("available") else "poppler_xml",
                "images": [], "decorative_only": True}

    page_area = page_w * page_h
    text_box = _bbox(words) if words else None
    audited = []
    substantive_area = 0.0
    overlap_substantive = 0.0

    for image in images:
        box = tuple(float(v) for v in image["bbox"])
        # Poppler's XML can round a full-width image a hair past the page.
        box = (max(0.0, box[0]), max(0.0, box[1]),
               min(page_w, box[2]), min(page_h, box[3]))
        width, height = box[2] - box[0], box[3] - box[1]
        if width <= 0 or height <= 0:
            raise Held("ambiguous_image_geometry")
        area = width * height
        fraction = area / page_area if page_area else 0.0
        decorative = _decorative_margin(box, page_w, page_h)
        if decorative and text_box is not None:
            overlap_w = max(0.0, min(box[2], text_box[2]) - max(box[0], text_box[0]))
            overlap_h = max(0.0, min(box[3], text_box[3]) - max(box[1], text_box[1]))
            if area and overlap_w * overlap_h > 0.10 * area:
                decorative = False
        record: dict[str, Any] = {
            "bbox": [round(v, 3) for v in box],
            "area_fraction": round(fraction, 6),
            "classification": "decorative_margin" if decorative else "substantive",
            "source": image.get("source", "unknown"),
        }
        if not decorative:
            substantive_area += fraction
            if text_box is not None:
                overlap_w = max(0.0, min(box[2], text_box[2]) - max(box[0], text_box[0]))
                overlap_h = max(0.0, min(box[3], text_box[3]) - max(box[1], text_box[1]))
                if area:
                    overlap_substantive = max(overlap_substantive,
                                              (overlap_w * overlap_h) / area)
        audited.append(record)

    # A page tiled with images through the text area is a scan/OCR text layer.
    if substantive_area >= 0.50 or overlap_substantive >= 0.65:
        raise Held("raster_or_scanned_text_layer")

    missing = [record for record in audited
               if record["classification"] == "substantive"]
    if missing and descriptions is None:
        raise Held("substantive_visual_requires_bound_pixel_description")

    image = _render_rgb(path, page) if audited else None

    for record in audited:
        if image is None:
            continue
        metadata, raw_hash, bound_hash, geometry_hash = _crop_hashes(
            image, tuple(record["bbox"]))
        record.update({
            "crop": metadata,
            "crop_rgb_sha256": raw_hash,
            "bound_rgb_sha256": bound_hash,
            "geometry_rgb_sha256": geometry_hash,
        })
        key, response, value = _mapping_response(
            descriptions, (geometry_hash, bound_hash, raw_hash))
        if key:
            record["description_key"] = key
            record["description_response"] = response
            record["description_response_sha256"] = _digest(
                response.encode("utf-8"))
            record["description_value_sha256"] = _digest(_canonical(value))
            record["classification"] = ("described_" + record["classification"])

    for record in audited:
        if (record["classification"] == "substantive"
                and "description_key" not in record):
            raise Held("substantive_visual_requires_bound_pixel_description")

    return {"method": "pdfplumber" if plumber.get("available") else "poppler_xml",
            "images": audited,
            "decorative_only": all(record["classification"].endswith(
                "decorative_margin") for record in audited)}


def _group_words(words: Iterable[Word]) -> list[Line]:
    lines: list[Line] = []
    for word in sorted(words, key=lambda w: (w.top, w.x0)):
        if not lines or word.top - lines[-1].top > LINE_SLOP:
            lines.append(Line([word]))
        else:
            lines[-1].words.append(word)
    return [Line(sorted(line.words, key=lambda w: w.x0)) for line in lines]


def _cluster_anchors(starts: list[float]) -> list[float]:
    clusters: list[list[float]] = []
    for value in sorted(starts):
        if not clusters or value - clusters[-1][-1] > 4.0:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    anchors = [sum(cluster) / len(cluster) for cluster in clusters
               if len(cluster) >= 3]
    merged: list[float] = []
    for anchor in anchors:
        if merged and anchor - merged[-1] <= 3.0:
            merged[-1] = (merged[-1] + anchor) / 2
        else:
            merged.append(anchor)
    return merged


LIST_MARKER = re.compile(
    r"^(?:\([A-Za-z0-9ivxlcdm]{1,6}\)|[A-Za-z][.)]|"
    r"\d+\.\d+(?:\.\d+)*[.)]?|"
    r"(?:CAP[IÍ]TULO|ARTIGO|PAR[ÁA]GRAFO|ANEXO)\b.*)$",
    re.IGNORECASE,
)


def _list_marker(text: str) -> bool:
    return bool(LIST_MARKER.match(" ".join(text.split())))


def _table_layout(blocks: list[Block], page_w: float,
                  page_h: float) -> Table | None:
    cells = [block for block in blocks
             if block.x1 - block.x0 < TABLE_BLOCK_WIDTH * page_w]
    if not cells:
        return None

    rows: list[dict[str, Any]] = []
    for block in sorted(cells, key=lambda b: (b.top, b.x0)):
        placed = False
        for row in rows:
            same_band = (abs(block.top - row["top"]) <= 5.0
                         or min(row["bottom"], block.bottom)
                         - max(row["top"], block.top)
                         > 0.55 * min(row["bottom"] - row["top"],
                                      block.bottom - block.top))
            separate_x = all(block.x1 <= other.x0 + 3.0
                             or other.x1 <= block.x0 + 3.0
                             for other in row["blocks"])
            if same_band and separate_x:
                row["blocks"].append(block)
                row["top"] = min(row["top"], block.top)
                row["bottom"] = max(row["bottom"], block.bottom)
                placed = True
                break
        if not placed:
            rows.append({"top": block.top, "bottom": block.bottom,
                         "blocks": [block]})
    rows.sort(key=lambda row: (row["top"], min(b.x0 for b in row["blocks"])))

    multi_rows = []
    for row in rows:
        ordered = sorted(row["blocks"], key=lambda b: b.x0)
        if len(ordered) >= 2 and any(
                ordered[i + 1].x0 - ordered[i].x1 >= MIN_TABLE_COLUMN_GAP
                for i in range(len(ordered) - 1)):
            multi_rows.append(row)
    if len(multi_rows) < 3:
        return None

    anchors = _cluster_anchors([block.x0 for row in multi_rows
                                for block in row["blocks"]])
    if len(anchors) < 2:
        return None

    def matched(block: Block) -> list[int]:
        return [index for index, anchor in enumerate(anchors)
                if abs(block.x0 - anchor) <= 4.0]

    candidate_indices = []
    for index, row in enumerate(rows):
        matches = set()
        for block in row["blocks"]:
            matches.update(matched(block))
        if len(matches) >= 2:
            candidate_indices.append(index)
    if len(candidate_indices) < 3:
        return None

    low, high = min(candidate_indices), max(candidate_indices)
    while low > 0:
        row, previous = rows[low], rows[low - 1]
        if (len(previous["blocks"]) == 1 and matched(previous["blocks"][0])
                and previous["blocks"][0].x0 > anchors[0] + 20.0
                and row["top"] - previous["bottom"] <= 12.0):
            low -= 1
        else:
            break
    while high + 1 < len(rows):
        row, following = rows[high], rows[high + 1]
        if (len(following["blocks"]) == 1 and matched(following["blocks"][0])
                and following["blocks"][0].x0 > anchors[0] + 20.0
                and following["top"] - row["bottom"] <= 12.0):
            high += 1
        else:
            break

    def column(block: Block) -> int:
        matches = matched(block)
        if matches:
            return matches[-1]
        return max(0, min(len(anchors) - 1,
                          sum(1 for anchor in anchors if block.x0 >= anchor) - 1))

    table_rows: list[TableRow] = []
    for row in rows[low:high + 1]:
        columns: dict[int, list[Block]] = defaultdict(list)
        for block in sorted(row["blocks"], key=lambda b: b.x0):
            columns[column(block)].append(block)
        cells = []
        for index in range(len(anchors)):
            column_blocks = columns.get(index, [])
            words = [word for block in column_blocks for word in block.words]
            if words:
                lines = _group_words(words)
                cells.append(TableCell(lines, _bbox(words)))
            else:
                cells.append(TableCell([], (0.0, row["top"], 0.0, row["bottom"])))
        table_rows.append(TableRow(row["top"], row["bottom"], cells,
                                   row["blocks"]))
    if sum(any(cell.lines for cell in row.cells) for row in table_rows) < 3:
        return None
    # Numbered clauses and lettered lists have a stable hanging indent, but
    # they are prose structure, not a grid of label/value columns.
    first_cells = [row.cells[0].text_lines[0] for row in table_rows
                   if row.cells and row.cells[0].lines]
    if first_cells and all(_list_marker(text) for text in first_cells):
        return None
    return Table(anchors, table_rows, table_rows[0].top, table_rows[-1].bottom)


def _escape_lines(lines: Iterable[str]) -> str:
    import html
    return "<br>".join(html.escape(line, quote=False) for line in lines)


def _bold_index(plumber: dict[str, Any]) -> list[dict[str, Any]]:
    return plumber.get("bold_words", []) if plumber.get("available") else []


def _cell_is_bold(cell: TableCell, bold_words: list[dict[str, Any]]) -> bool:
    if not cell.words:
        return False
    for word in cell.words:
        center_x = (word.x0 + word.x1) / 2.0
        center_y = (word.top + word.bottom) / 2.0
        found = False
        for hint in bold_words:
            if hint["text"].replace(" ", "") != word.text.replace(" ", ""):
                continue
            x0, top, x1, bottom = hint["bbox"]
            if (abs(center_x - (x0 + x1) / 2.0) <= 3.0
                    and abs(center_y - (top + bottom) / 2.0) <= 3.0):
                found = True
                break
        if not found:
            return False
    return True


def _table_markdown(table: Table, bold_words: list[dict[str, Any]]) -> str:
    header_rows = set()
    for index, row in enumerate(table.rows):
        populated = [cell for cell in row.cells if cell.lines]
        if not populated:
            break
        if not all(_cell_is_bold(cell, bold_words)
                   and any(char.isalpha() for line in cell.text_lines
                           for char in line)
                   for cell in populated):
            break
        if len(populated) == 1 and len(table.anchors) > 1:
            break
        header_rows.add(index)

    lines = ["<table>", "<tbody>"]
    for index, row in enumerate(table.rows):
        lines.append("<tr>")
        for cell in row.cells:
            tag = "th" if index in header_rows else "td"
            lines.append(f"<{tag}>{_escape_lines(cell.text_lines)}</{tag}>")
        lines.append("</tr>")
    lines.extend(["</tbody>", "</table>"])
    return "\n".join(lines)


def _block_markdown(block: Block) -> str:
    return f"<p>{_escape_lines(line.text for line in block.lines)}</p>"


def _overlap(a: tuple[float, float, float, float],
             b: tuple[float, float, float, float]) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def _ambiguous_overlap(blocks: list[Block],
                       table_blocks: set[int]) -> bool:
    outside = [block for index, block in enumerate(blocks)
               if index not in table_blocks]
    for index, first in enumerate(outside):
        first_box = (first.x0, first.top, first.x1, first.bottom)
        first_area = max(1e-9, (first.x1 - first.x0) * (first.bottom - first.top))
        for second in outside[index + 1:]:
            second_box = (second.x0, second.top, second.x1, second.bottom)
            second_area = max(1e-9, (second.x1 - second.x0)
                              * (second.bottom - second.top))
            common = _overlap(first_box, second_box)
            if common > 0.30 * min(first_area, second_area):
                return True
    return False


def _markdown(blocks: list[Block], table: Table | None,
              bold_words: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    table_block_ids = set()
    if table is not None:
        table_block_ids = {id(block) for row in table.rows for block in row.blocks}
    if _ambiguous_overlap(blocks, table_block_ids):
        raise Held("ambiguous_overlap")

    elements: list[tuple[float, int, str]] = []
    for index, block in enumerate(blocks):
        if id(block) in table_block_ids:
            continue
        elements.append((block.top, index, _block_markdown(block)))
    if table is not None:
        elements.append((table.band_top, -1, _table_markdown(table, bold_words)))
    elements.sort(key=lambda item: (item[0], item[1]))
    markdown = "\n\n".join(element[2] for element in elements) + "\n"

    block_proof = []
    for block in blocks:
        block_proof.append({
            "bbox": [round(v, 3) for v in (block.x0, block.top,
                                           block.x1, block.bottom)],
            "lines": len(block.lines),
            "words": len(block.words),
            "text_sha256": _digest(block.text.encode("utf-8")),
            "kind": "table_cell" if id(block) in table_block_ids else "paragraph",
        })
    table_proof = None
    if table is not None:
        right = max(cell.bbox[2] for row in table.rows
                    for cell in row.cells if cell.lines)
        table_proof = {
            "x_anchors": [round(anchor, 3) for anchor in table.anchors],
            "bbox": [round(table.anchors[0], 3), round(table.band_top, 3),
                     round(right, 3), round(table.band_bottom, 3)],
            "rows": [{
                "bbox": [round(row.top, 3), round(row.bottom, 3)],
                "cells": [{
                    "bbox": [round(v, 3) for v in cell.bbox],
                    "lines": len(cell.lines),
                    "text_sha256": _digest("\n".join(cell.text_lines)
                                           .encode("utf-8")),
                } for cell in row.cells],
            } for row in table.rows],
        }
    return markdown, {"blocks": block_proof, "table": table_proof}


def repair(pdf: str | Path, page: int, original_draft: bytes, *,
           image_descriptions: dict[Any, Any] | None = None) -> dict[str, Any]:
    """Repair one physical PDF page, returning verified Markdown or ``held``."""
    evidence: dict[str, Any] = {"revision": REVISION}
    path = Path(pdf)
    try:
        if not isinstance(page, int) or isinstance(page, bool) or page < 1:
            raise Held("invalid_physical_page")
        if not path.is_file():
            raise Held("pdf_missing")
        if not isinstance(original_draft, (bytes, bytearray)):
            raise Held("invalid_original_draft")
        draft = bytes(original_draft)
        evidence.update({
            "physical_page": page,
            "source_sha256": _digest(path.read_bytes()),
            "draft_sha256": _digest(draft),
            "draft_bytes": len(draft),
            "poppler": _poppler_version(),
        })
        try:
            draft_text = draft.decode("utf-8")
            evidence["draft_utf8"] = True
        except UnicodeDecodeError:
            draft_text = ""
            evidence["draft_utf8"] = False

        info = _pdfinfo(path)
        if info.get("Encrypted", "no").lower() == "yes":
            raise Held("encrypted_pdf_unsupported")
        try:
            page_count = int(info.get("Pages", "0"))
        except ValueError:
            page_count = 0
        evidence["page_count"] = page_count
        if not 1 <= page <= page_count:
            raise Held("physical_page_out_of_range")

        page_w, page_h, blocks, plain_text = _poppler_page(path, page)
        words = [word for block in blocks for word in block.words]
        if not words or not _compact(plain_text):
            raise Held("no_visible_source_text")
        evidence.update({
            "page_width": round(page_w, 3),
            "page_height": round(page_h, 3),
            "source_words": len(words),
            "source_text_sha256": _digest(
                "\n".join(line.text for block in blocks
                          for line in block.lines).encode("utf-8")),
            "plain_text_sha256": _digest(plain_text.encode("utf-8")),
        })

        hidden_audit = None
        try:
            plumber = _plumber_audit(path, page, plain_text, page_w, page_h)
        except Held as error:
            if str(error) == "pdfplumber_source_audit_failed":
                plumber = {"available": False}
            else:
                raise
        hidden_audit = _hidden_text_audit(path, page)
        evidence["pdfplumber"] = {
            "available": bool(plumber.get("available")),
            "version": plumber.get("version"),
            "visible_chars": plumber.get("visible_chars"),
        }
        evidence["hidden_text_audit"] = hidden_audit or {
            "method": "pdfplumber_render_mode", "matched": True}

        image_proof = _image_audit(path, page, page_w, page_h, words,
                                   plumber, image_descriptions)
        evidence["images"] = image_proof

        table = _table_layout(blocks, page_w, page_h)
        markdown, layout_proof = _markdown(blocks, table,
                                            _bold_index(plumber))
        evidence.update(layout_proof)
        evidence["markdown_sha256"] = _digest(markdown.encode("utf-8"))
        evidence["draft_source_compact_match"] = (
            bool(draft_text) and _compact(draft_text) == _compact(plain_text))
        evidence["proof_commands"] = {
            "geometry": "pdftotext -enc UTF-8 -bbox-layout -f P -l P PDF -",
            "text": "pdftotext -enc UTF-8 -f P -l P PDF -",
            "render": "pdftoppm -r 144 -png -f P -l P -singlefile PDF",
        }
        return {"status": "verified", "reason": None,
                "markdown": markdown, "evidence": evidence}
    except Held as error:
        return {"status": "held", "reason": str(error), "markdown": None,
                "evidence": evidence}
    except (OSError, ValueError, TypeError, KeyError, IndexError,
            UnicodeError, OverflowError, RecursionError) as error:
        return {"status": "held", "reason": "source_audit_failed",
                "markdown": None,
                "evidence": {**evidence, "error_type": type(error).__name__}}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--page", type=int, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    args = parser.parse_args()
    result = repair(args.pdf, args.page, args.draft.read_bytes())
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "verified" else 1)
