"""Agreement rule for scanned pages read by two independent readers (Tesseract OCR and a vision model)."""
from __future__ import annotations

import difflib
import html
import re
import unicodedata

REVISION = "scanned-dual-reader-v1"
ROUTE = "scanned_dual_reader"
MIN_SIMILARITY = 0.98
_TAG = re.compile(r"<[^>]+>")
_KEEP = re.compile(r"[^\w\s.,/%\-]", re.UNICODE)
_NUMBER = re.compile(r"\d+(?:[.,/\-]\d+)*%?")


def normalize(text: str) -> str:
    """Strip markup, case and whitespace differences; keep letters, digits and number punctuation."""
    text = unicodedata.normalize("NFKC", html.unescape(_TAG.sub(" ", text))).casefold()
    text = re.sub(r"[_*#|`]", " ", text)
    return re.sub(r"\s+", " ", _KEEP.sub(" ", text)).strip()


def numbers(text: str) -> list[str]:
    """Every number, percentage and date token, in reading order."""
    return _NUMBER.findall(normalize(text))


def agreement(ocr: str, vision: str) -> dict:
    a, b = normalize(ocr), normalize(vision)
    similarity = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0
    na, nb = numbers(ocr), numbers(vision)
    return {"similarity": round(similarity, 6), "numbers_ocr": len(na), "numbers_vision": len(nb),
            "numbers_identical_in_order": na == nb, "ok": bool(a) and similarity >= MIN_SIMILARITY and na == nb}
