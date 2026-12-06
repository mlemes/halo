"""Verify a white physical PDF page with independent renderers."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import io
from pathlib import Path
import subprocess
from typing import Any

REVISION = "pdf-source-blank-v1"


def white_raster(image: Any) -> str | None:
    rgb = image.convert("RGB")
    if rgb.getextrema() != ((255, 255), (255, 255), (255, 255)):
        return None
    return sha256(f"{rgb.width}x{rgb.height}\n".encode() + rgb.tobytes()).hexdigest()


def prove_blank(pdf_path: Path, physical_page: int) -> dict[str, Any] | None:
    """Return source evidence only when the printable page is genuinely empty."""
    try:
        import pdfplumber
        import pypdfium2
        from PIL import Image
        from pdfminer.pdfexceptions import PDFException
    except ImportError:
        return None

    try:
        with pdfplumber.open(pdf_path, pages=[physical_page]) as source:
            if not source.pages or source.pages[0].page_number != physical_page:
                return None
            page = source.pages[0]
            if page.annots or any(c["text"].strip() for c in page.chars):
                return None
            if page.curves or page.edges or page.images:
                return None
        with pypdfium2.PdfDocument(pdf_path) as source:
            with closing(source[physical_page - 1]) as page:
                with closing(page.get_textpage()) as text:
                    if text.get_text_bounded().strip():
                        return None
                with closing(page.render(scale=2)) as bitmap:
                    pdfium = white_raster(bitmap.to_pil())
                    if pdfium is None:
                        return None
        number = str(physical_page)
        command = ["pdftoppm", "-f", number, "-l", number, "-singlefile", "-r", "180", "-png", str(pdf_path)]
        finished = subprocess.run(command, check=True, timeout=30, capture_output=True)
        with Image.open(io.BytesIO(finished.stdout)) as image:
            poppler = white_raster(image)
        if poppler is None:
            return None
    except (OSError, ValueError, TypeError, KeyError, IndexError, PDFException,
            pypdfium2.PdfiumError, subprocess.SubprocessError):
        return None
    return {"revision": REVISION, "physical_page": physical_page,
            "pdfium_rgb_sha256": pdfium, "poppler_rgb_sha256": poppler}
