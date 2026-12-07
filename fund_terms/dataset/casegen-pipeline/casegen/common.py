"""Shared helpers: paths, JSONL I/O, hashing, dates, rule-set identifiers.

Every module honours two environment variables so tests and alternative
workspaces can run without touching the repository layout:

    CASEGEN_INPUTS   default: <repo>/inputs
    CASEGEN_OUT      default: <repo>/out
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: Resolução CVM 175 annex used by each Brazilian category.
BR_ANNEX = {
    "Ações": "a1",
    "Renda Fixa": "a1",
    "Multimercado": "a1",
    "Cambial": "a1",
    "FIDC": "a2",
    "FII": "a3",
    "FIP": "a4",
    "ETF": "a5",
}
ANNEX_SLUG = {"a1": "fif", "a2": "fidc", "a3": "fii", "a4": "fip", "a5": "etf"}

US_RULESET = "sec-23c-3@2021-08-01"

#: Rule cutoff for train/validation (CASE_GENERATION_PROMPT.md).
RULE_CUTOFF = "2026-03-04"
TRAIN_MAX_REVIEW_DATE = RULE_CUTOFF

GENERATOR_MODEL = {
    "train": "openai/gpt-6-luna",
    "validation": "openai/gpt-6.1-terra",
    "test_oot": "openai/gpt-6.1-terra",
}

#: Prices in USD per million tokens (live, per CASE_GENERATION_PROMPT.md).
PRICES = {
    "openai/gpt-6-luna": {"input": 0.10, "cached": 0.01, "output": 0.50},
    "openai/gpt-6.1-terra": {"input": 1.00, "cached": 0.05, "output": 5.00},
}


def inputs_dir() -> Path:
    return Path(os.environ.get("CASEGEN_INPUTS", ROOT / "inputs"))


def out_dir() -> Path:
    path = Path(os.environ.get("CASEGEN_OUT", ROOT / "out"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def rules_dir() -> Path:
    path = out_dir() / "rules"
    path.mkdir(parents=True, exist_ok=True)
    return path


def dataset_dir() -> Path:
    path = out_dir() / "dataset"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_json(obj) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False))


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def estimate_tokens(chars: int, divisor: float = 3.6) -> int:
    """Rough token estimate for Portuguese/English legal text (chars/3.6)."""
    return int(round(chars / divisor))


def load_meta() -> dict:
    with open(inputs_dir() / "release" / "filing-meta.json", encoding="utf-8") as handle:
        return json.load(handle)


def iter_filings(with_markdown: bool = True):
    """Stream filings.jsonl, optionally dropping the markdown to save memory."""
    with open(inputs_dir() / "release" / "filings.jsonl", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not with_markdown:
                row.pop("markdown", None)
            yield row


def ruleset_id_for(country: str, category: str, review_date: str) -> str:
    """Fixed rules set identifier for a filing, given its review date."""
    if country == "US":
        return US_RULESET
    annex = BR_ANNEX[category]
    if annex == "a2":
        if review_date >= "2026-11-01":
            return "cvm175-fidc@2026-11-01"
        if review_date >= "2026-03-05":
            return "cvm175-fidc@2026-03-05"
        return "cvm175-fidc@2026-03-04"
    return f"cvm175-{ANNEX_SLUG[annex]}@{RULE_CUTOFF}"


def review_date_for(filed_on: str | None, split: str) -> str:
    """Review date used by the builder.

    train/validation never use wording after 2026-03-04; test uses the filing
    date (wording in force on that date).
    """
    if split in ("train", "validation"):
        return min(filed_on, RULE_CUTOFF) if filed_on else RULE_CUTOFF
    return filed_on or RULE_CUTOFF


def load_splits() -> dict[str, dict]:
    path = out_dir() / "splits.jsonl"
    if not path.exists():
        raise SystemExit(f"missing {path}; run `python3 -m casegen.splits` first")
    return {row["source_sha256"]: row for row in read_jsonl(path)}


def load_provisions() -> list[dict]:
    """All provision rows (one per ruleset and provision)."""
    path = rules_dir() / "provisions.jsonl"
    if not path.exists():
        raise SystemExit(f"missing {path}; run `python3 -m casegen.rules` first")
    return read_jsonl(path)


def load_ruleset_text(ruleset_id: str) -> str:
    path = rules_dir() / f"{ruleset_id}.md"
    if not path.exists():
        raise SystemExit(f"missing {path}; run `python3 -m casegen.rules` first")
    return path.read_text(encoding="utf-8")


def ruleset_provision_ids(ruleset_id: str, provisions: list[dict] | None = None) -> set[str]:
    provisions = provisions if provisions is not None else load_provisions()
    return {row["provision_id"] for row in provisions if row["ruleset_id"] == ruleset_id}


def all_provision_ids(provisions: list[dict] | None = None) -> set[str]:
    provisions = provisions if provisions is not None else load_provisions()
    return {row["provision_id"] for row in provisions}


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def fmt_usd(value: float) -> str:
    return f"${value:,.4f}"


_TAG_RE = re.compile(r"<[^>]{0,200}>")
_SKIP_CHARS = set("*_`#|>\\")


def _visible(text: str) -> tuple[str, list[int]]:
    """Collapse HTML tags, markdown markup and whitespace runs to single spaces.

    Returns the normalized text and, for each of its characters, the offset of
    the original character it came from.
    """
    out: list[str] = []
    offsets: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "<":
            match = _TAG_RE.match(text, i)
            if match:
                if out and out[-1] != " ":
                    out.append(" ")
                    offsets.append(i)
                i = match.end()
                continue
        if ch.isspace() or ch in _SKIP_CHARS:
            if ch.isspace() and out and out[-1] != " ":
                out.append(" ")
                offsets.append(i)
            i += 1
            continue
        out.append(ch)
        offsets.append(i)
        i += 1
    return "".join(out), offsets


def locate_span(document: str, span: str) -> list[tuple[int, int]]:
    """Find a span in the document, tolerating tags, markup and whitespace.

    Exact matches win. Otherwise the span is matched on visible text and mapped
    back to (start, end) offsets in the original document.
    """
    if not span:
        return []
    exact = []
    start = document.find(span)
    while start != -1:
        exact.append((start, start + len(span)))
        start = document.find(span, start + 1)
    if exact:
        return exact
    needle, _ = _visible(span)
    needle = needle.strip()
    if len(needle) < 3:
        return []
    hay, offsets = _visible(document)
    found = []
    pos = hay.find(needle)
    while pos != -1:
        end_char = pos + len(needle) - 1
        found.append((offsets[pos], offsets[end_char] + 1))
        pos = hay.find(needle, pos + 1)
    return found
