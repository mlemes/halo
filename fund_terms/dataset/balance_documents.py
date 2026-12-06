"""Build an equal-document release from the local Brazilian and U.S. archives.

The selector is deliberately small and dependency free.  It works on one
country at a time and treats a document as the pair (primary accession, digest):
a digest occurs at most once, a primary accession contributes at most one file,
and documents are rotated across funds before a fund contributes a second file.
Hashes or primary accessions that occur under more than one category are
ambiguous and are excluded.

Usage::

    python balance_documents.py --batch DIR --output DIR --target 120 \
        [--br-extra MANIFEST] [--us-extra MANIFEST]
    python balance_documents.py --batch DIR --output DIR \
        [--br-total N] [--us-total N] \
        [--br-extra MANIFEST] [--us-extra MANIFEST]

The first form keeps the legacy per-category ``--target`` edition.  The
second form builds an exact country total (or totals), distributing the
count evenly across that country's categories.  Extra manifests are
repeatable and are merged before exact totals are checked.

``--batch`` is the read-only source batch containing ``br-diverse``,
``us/filings`` and ``sources/us-funds.html``.  The archive manifests and source
bytes are never modified.  The release is assembled in a sibling staging
directory and renamed into place only after every selected digest has been
checked against the bytes on disk.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from collections import defaultdict
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

try:
    from .select_br_classes import normalise_cnpj
except ImportError:  # Allow ``python dataset/balance_documents.py`` and direct imports.
    try:
        from select_br_classes import normalise_cnpj
    except ImportError:
        def normalise_cnpj(value):
            digits = str(value or "").replace(".", "").replace("/", "").replace("-", "")
            return digits if len(digits) == 14 and digits.isdigit() else ""

__all__ = ["BR_CATEGORIES", "US_CATEGORIES", "EXPANDED_BR_CATEGORIES",
           "EXPANDED_US_CATEGORIES", "BR_CATEGORIES_EXPANDED",
           "US_CATEGORIES_EXPANDED", "ORDER_SALT", "select_balanced",
           "select_exact", "taxonomy_categories", "load_us_strategy_map",
           "validate_us_strategy_map", "apply_us_strategy_map"]

ORDER_SALT = "balanced-documents-2026-12-03-v1/"

# The legacy editions deliberately keep the historical names and seven
# Brazilian strata.  Expanded releases add CVM's ETF class and rename the U.S.
# fund-of-hedge-funds stratum without changing any legacy source.
BR_CATEGORIES = (
    "Renda Fixa", "Ações", "Multimercado", "Cambial", "FII", "FIDC", "FIP",
)
US_CATEGORIES = (
    "Credit", "Real Estate", "PE/Venture Capital", "Multistrategy", "Equity",
    "Derivatives/ Insurance linked securities", "Other", "Fund of Hedge Funds",
)
EXPANDED_BR_CATEGORIES = BR_CATEGORIES + ("ETF",)
EXPANDED_US_CATEGORIES = tuple(
    "Alternative Funds of Funds" if category == "Fund of Hedge Funds" else category
    for category in US_CATEGORIES)
BR_CATEGORIES_EXPANDED = EXPANDED_BR_CATEGORIES
US_CATEGORIES_EXPANDED = EXPANDED_US_CATEGORIES
US_CATEGORY_ALIASES = {"Fund of Hedge Funds": "Alternative Funds of Funds"}
TAXONOMY_EDITION_LEGACY = "balanced-documents-2026-12-03-legacy-v1"
TAXONOMY_EDITION_EXPANDED = "balanced-documents-2026-12-03-expanded-v1"
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def taxonomy_categories(country, expanded=False):
    """Return the category tuple for a country and taxonomy edition."""
    if expanded:
        return {"BR": EXPANDED_BR_CATEGORIES,
                "US": EXPANDED_US_CATEGORIES}.get(country, ())
    return {"BR": BR_CATEGORIES, "US": US_CATEGORIES}.get(country, ())


def _canonical_category(value, categories):
    if not isinstance(value, str):
        return None
    category = value.strip()
    if category in categories:
        return category
    alias = US_CATEGORY_ALIASES.get(category)
    return alias if alias in categories else None

def _text(value):
    if value is None:
        return ""
    return str(value).strip()


def _sha(value):
    return _text(value).lower()


def _stable(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def _row_key(row):
    body = "\x1f".join("%s=%s" % (key, _stable(row[key])) for key in sorted(row))
    return hashlib.sha256((ORDER_SALT + "row/" + body).encode("utf-8")).hexdigest()


def _order_key(value):
    return hashlib.sha256((ORDER_SALT + value).encode("utf-8")).hexdigest()


def _categories(values):
    if values is None:
        raise ValueError("categories are required")
    if isinstance(values, str):
        values = [values]
    try:
        values = list(values)
    except TypeError:
        raise ValueError("categories must be an iterable of names")
    result = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("category names must be non-empty strings")
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError("at least one category is required")
    return result


def _positive_target(value):
    if isinstance(value, bool):
        raise ValueError("target must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("target must be a positive integer")
    if number <= 0:
        raise ValueError("target must be positive")
    return number


def _filing_date(row):
    for key in ("filed_on", "filing_date", "filingDate", "filedOn", "date"):
        value = _text(row.get(key))
        if value:
            value = value[:10]
            if _DATE_RE.match(value):
                return value
    return ""


def _row_cik(row):
    value = _text(row.get("cik") or row.get("fund_id")).replace(",", "")
    return value.zfill(10) if value.isdigit() else ""


def _rule_date(value, field):
    if not isinstance(value, str) or not _DATE_RE.match(value):
        raise ValueError("U.S. strategy map %s must be YYYY-MM-DD" % field)
    try:
        date.fromisoformat(value)
    except ValueError:
        raise ValueError("U.S. strategy map %s is not a valid date: %r"
                         % (field, value))
    return value


def _overlap(left, right):
    left_end = left["through"]
    right_end = right["through"]
    if left_end is not None and right["from"] > left_end:
        return False
    if right_end is not None and left["from"] > right_end:
        return False
    return True


def validate_us_strategy_map(data, categories=None):
    """Validate and normalise a dated CIK-to-strategy overlay.

    ``through`` is inclusive and ``None`` means open-ended.  Overlapping
    evidence for the same CIK is allowed only for the same category.
    """
    categories = tuple(categories or EXPANDED_US_CATEGORIES)
    if not isinstance(data, dict):
        raise ValueError("U.S. strategy map must be a JSON object")
    version = data.get("version", 1)
    if type(version) is not int or version <= 0:
        raise ValueError("U.S. strategy map version must be a positive integer")
    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list):
        raise ValueError("U.S. strategy map needs a rules array")
    rules = []
    for index, rule in enumerate(raw_rules):
        if not isinstance(rule, dict):
            raise ValueError("U.S. strategy map rule %d must be an object" % index)
        cik = _text(rule.get("cik")).replace(",", "")
        if not (len(cik) == 10 and cik.isdigit()):
            raise ValueError("U.S. strategy map rule %d needs a 10-digit CIK" % index)
        category = _canonical_category(rule.get("category"), categories)
        if category is None:
            raise ValueError("U.S. strategy map rule %d has an unknown category: %r"
                             % (index, rule.get("category")))
        start = _rule_date(rule.get("from"), "from")
        through = rule.get("through")
        if through is not None:
            through = _rule_date(through, "through")
            if through < start:
                raise ValueError("U.S. strategy map rule %d ends before it starts" % index)
        proof = rule.get("proof_url")
        parsed = urlsplit(proof) if isinstance(proof, str) else None
        if (parsed is None or parsed.scheme != "https" or not parsed.hostname
                or parsed.username or parsed.password or any(ch.isspace() for ch in proof)):
            raise ValueError("U.S. strategy map rule %d needs an https proof_url" % index)
        normalized = {"cik": cik, "category": category, "from": start,
                      "through": through, "proof_url": proof}
        if normalized not in rules:
            rules.append(normalized)

    by_cik = defaultdict(list)
    for rule in rules:
        for other in by_cik[rule["cik"]]:
            if rule["category"] != other["category"] and _overlap(rule, other):
                raise ValueError(
                    "contradictory overlapping U.S. strategy rules for CIK %s"
                    % rule["cik"])
        by_cik[rule["cik"]].append(rule)
    result = dict(data)
    result["version"] = version
    result["rules"] = rules
    result["rule_count"] = len(rules)
    return result


def load_us_strategy_map(path, categories=None):
    """Read and validate a versioned U.S. strategy-map JSON file."""
    return validate_us_strategy_map(_read_json(Path(path)), categories)


def apply_us_strategy_map(records, strategy_map, categories=None):
    """Apply proven CIK/date reassignments before any deduplication."""
    if strategy_map is None:
        return list(records)
    categories = tuple(categories or EXPANDED_US_CATEGORIES)
    if isinstance(strategy_map, (str, Path)):
        mapping = load_us_strategy_map(strategy_map, categories)
    else:
        mapping = validate_us_strategy_map(strategy_map, categories)
    rules = mapping["rules"]
    result = []
    for row in records:
        if not isinstance(row, dict):
            result.append(row)
            continue
        current = _canonical_category(row.get("category"), categories)
        current = current or row.get("category")
        updated = current
        cik, filed_on = _row_cik(row), _filing_date(row)
        if cik and filed_on:
            for rule in rules:
                if rule["cik"] != cik or filed_on < rule["from"]:
                    continue
                if rule["through"] is not None and filed_on > rule["through"]:
                    continue
                updated = rule["category"]
        if updated != row.get("category"):
            row = dict(row)
            row["category"] = updated
        result.append(row)
    return result


def _prepare(records, categories, allow_empty=False):
    """Return usable rows per category and the excluded cross-category hashes."""
    wanted = set(categories)
    try:
        rows = list(records)
    except TypeError:
        raise ValueError("records must be an iterable of mappings")
    by_hash_categories = defaultdict(set)
    by_document_categories = defaultdict(set)
    aligned = []
    for raw in rows:
        if not isinstance(raw, dict):
            raise ValueError("every record must be a mapping")
        category = raw.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError("every record needs a non-empty category")
        canonical = _canonical_category(category, wanted)
        row = raw
        if canonical is not None and canonical != category:
            row = dict(raw)
            row["category"] = canonical
        category = row["category"]
        sha = _sha(row.get("sha256"))
        if not sha:
            raise ValueError("every record needs a non-empty sha256")
        by_hash_categories[sha].add(category)
        document = _text(row.get("document_id"))
        if document:
            by_document_categories[document].add(category)
        if category in wanted:
            if not _text(row.get("fund_id")):
                raise ValueError("record in %r is missing fund_id" % category)
            if not document:
                raise ValueError("record in %r is missing document_id" % category)
        aligned.append(row)
    rows = aligned

    ambiguous = {sha for sha, values in by_hash_categories.items() if len(values) > 1}
    ambiguous_documents = {document for document, values in by_document_categories.items()
                           if len(values) > 1}
    prepared = {}
    for category in categories:
        candidates = [row for row in rows
                      if row["category"] == category
                      and _sha(row["sha256"]) not in ambiguous
                      and _text(row.get("document_id")) not in ambiguous_documents]
        candidates.sort(key=_row_key)
        seen_hashes, seen_accessions, usable = set(), set(), []
        for row in candidates:
            sha = _sha(row["sha256"])
            accession = _text(row["document_id"])
            # Repeated rows and repeated primary accessions must not occupy a
            # second slot.  The salted row key chooses a stable representative.
            if sha in seen_hashes or accession in seen_accessions:
                continue
            seen_hashes.add(sha)
            seen_accessions.add(accession)
            usable.append(row)
        if not usable and not allow_empty:
            raise ValueError("category %r has no usable records" % category)
        prepared[category] = usable
    return prepared, ambiguous


def _rotate(rows, quota):
    """Take one file per fund per round, in stable salted order."""
    by_fund = defaultdict(list)
    for row in rows:
        by_fund[_text(row["fund_id"])].append(row)
    for queue in by_fund.values():
        queue.sort(key=lambda row: (_order_key(_sha(row["sha256"])), _row_key(row)))
    funds = sorted(by_fund, key=lambda fund: (_order_key("fund/" + fund), fund))
    positions = {fund: 0 for fund in funds}
    selected = []
    while len(selected) < quota:
        took = False
        for fund in funds:
            if len(selected) >= quota:
                break
            position = positions[fund]
            if position < len(by_fund[fund]):
                selected.append(by_fund[fund][position])
                positions[fund] = position + 1
                took = True
        if not took:
            break
    return selected


def select_balanced(records, categories, target):
    """Select an exact balanced sample from records for one country.

    The quota is ``min(target, smallest usable category count)`` and the same
    quota is returned for every required category.  The flat result contains
    the original rows, sorted by a stable salted SHA-256 key.
    """
    target = _positive_target(target)
    categories = _categories(categories)
    prepared, _ = _prepare(records, categories)
    quota = min([target] + [len(prepared[category]) for category in categories])

    selected = []
    for category in categories:
        selected.extend(_rotate(prepared[category], quota))
    selected.sort(key=lambda row: (
        _order_key(_sha(row["sha256"])),
        _stable(row["category"]),
        _stable(row["fund_id"]),
        _stable(row["document_id"]),
    ))
    return selected


def _exact_quotas(prepared, categories, total):
    """Split an exact country total across categories as evenly as possible.

    Every category receives the floor of ``total / len(categories)``.  The
    remainder is given, one each, to eligible categories in category order;
    eligibility means the category has more than the floor available.  This
    makes the distribution deterministic and keeps all category counts within
    one of each other.
    """
    total = _positive_target(total)
    categories = _categories(categories)
    available = {category: len(prepared[category]) for category in categories}
    pool = sum(available.values())
    if pool < total:
        raise ValueError(
            "requested exact total %d but only %d distinct usable filings are "
            "available (short by %d); add source manifests or lower the total"
            % (total, pool, total - pool))
    floor, remainder = divmod(total, len(categories))
    lacking = [category for category in categories
               if available[category] < floor]
    if lacking:
        details = ", ".join("%r has %d" % (category, available[category])
                             for category in lacking)
        raise ValueError(
            "requested exact total %d needs at least %d filings per category, "
            "but %s; add source manifests or lower the total"
            % (total, floor, details))
    quotas = {category: floor for category in categories}
    eligible = [category for category in categories
                if available[category] > floor]
    if remainder > len(eligible):
        raise ValueError(
            "requested exact total %d cannot be split evenly across %d "
            "categories without exceeding an available pool; add source "
            "manifests or lower the total" % (total, len(categories)))
    for category in eligible[:remainder]:
        quotas[category] += 1
    return quotas


def _exact_selection(records, categories, total, us_strategy_map=None):
    total = _positive_target(total)
    categories = _categories(categories)
    if us_strategy_map is not None:
        records = apply_us_strategy_map(records, us_strategy_map, categories)
    prepared, ambiguous = _prepare(records, categories, allow_empty=True)
    quotas = _exact_quotas(prepared, categories, total)
    selected = []
    for category in categories:
        selected.extend(_rotate(prepared[category], quotas[category]))
    selected.sort(key=lambda row: (
        _order_key(_sha(row["sha256"])),
        _stable(row["category"]),
        _stable(row["fund_id"]),
        _stable(row["document_id"]),
    ))
    if len(selected) != total:
        raise ValueError("exact selection produced %d of %d requested filings"
                         % (len(selected), total))
    if len({_sha(row["sha256"]) for row in selected}) != total:
        raise ValueError("exact selection did not produce distinct filing digests")
    if len({_text(row["document_id"]) for row in selected}) != total:
        raise ValueError("exact selection did not produce distinct filings")
    return selected, prepared, quotas, ambiguous


def select_exact(records, categories, total, us_strategy_map=None, **options):
    """Select exactly ``total`` distinct filings for one country.

    The country total is divided evenly across ``categories`` using
    :func:`_exact_quotas`; each category is then rotated across its funds by
    the same rules as :func:`select_balanced`.  A pool that cannot satisfy the
    requested total or the even split raises ``ValueError`` instead of
    silently producing a smaller release.  An optional U.S. strategy map is
    applied to every candidate before cross-category deduplication.
    """
    if us_strategy_map is None:
        us_strategy_map = options.pop("strategy_map", None)
    if options:
        raise TypeError("unexpected keyword argument: %s" % next(iter(options)))
    selected, _, _, _ = _exact_selection(records, categories, total,
                                         us_strategy_map=us_strategy_map)
    return selected


def _safe_component(value):
    text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
    return text or "_"


def _format_of(*values):
    for value in values:
        text = _text(value).lower().lstrip(".")
        match = re.search(r"[a-z0-9]+$", text)
        if match:
            return match.group(0)
    return "bin"


def _read_json(path):
    try:
        with path.open("rb") as stream:
            return json.load(stream)
    except (OSError, ValueError) as error:
        raise ValueError("cannot read %s: %s" % (path, error))


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable(path, batch):
    try:
        return Path(os.path.relpath(path, batch)).as_posix()
    except ValueError:
        return path.name


class _Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag == "td" and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            if self.row is not None:
                self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def _us_register(path, allowed_categories=US_CATEGORIES):
    parser = _Table()
    try:
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    except OSError as error:
        raise ValueError("cannot read %s: %s" % (path, error))
    categories = {}
    ambiguous = set()
    for row in parser.rows:
        if len(row) < 4 or row[2] != "Interval":
            continue
        cik = row[0].replace(",", "").strip()
        category = _canonical_category(row[3], allowed_categories)
        if not cik.isdigit() or category is None:
            continue
        cik = cik.zfill(10)
        old = categories.get(cik)
        if old is not None and old != category:
            ambiguous.add(cik)
        else:
            categories[cik] = category
    for cik in ambiguous:
        categories.pop(cik, None)
    if not categories:
        raise ValueError("no Interval funds found in %s" % path)
    return categories, ambiguous


def _load_br(batch, categories=BR_CATEGORIES):
    archive = batch / "br-diverse"
    path = archive / "manifest.json"
    data = _read_json(path)
    classes = data.get("selected_classes")
    documents = data.get("documents")
    if not isinstance(classes, list) or not isinstance(documents, list):
        raise ValueError("%s lacks selected_classes or documents" % path)
    manifest_sha = _file_digest(path)
    by_sha = defaultdict(list)
    downloaded = 0
    for document in documents:
        if not isinstance(document, dict) or document.get("status") not in (None, "downloaded"):
            continue
        sha = _sha(document.get("sha256"))
        if not sha:
            continue
        by_sha[sha].append(document)
        downloaded += 1
    records = []
    for item in classes:
        if not isinstance(item, dict):
            continue
        category = _canonical_category(item.get("stratum"), categories)
        if category is None:
            continue
        parent = (normalise_cnpj(item.get("parent_cnpj")) or normalise_cnpj(item.get("cnpj"))
                  or _text(item.get("parent_cnpj")) or _text(item.get("cnpj")))
        class_id = normalise_cnpj(item.get("cnpj")) or _text(item.get("cnpj"))
        if not parent:
            continue
        hashes = item.get("document_sha256") or []
        if isinstance(hashes, str):
            hashes = [hashes]
        for expected in hashes:
            sha = _sha(expected)
            for document in by_sha.get(sha, ()):
                urls = item.get("official_urls") or []
                if urls and document.get("official_url") not in urls:
                    continue
                local = _text(document.get("local_path")) or "objects/" + sha
                records.append({
                    "category": category,
                    "fund_id": parent,
                    "document_id": _text(document.get("filing_id")) or sha,
                    "sha256": sha,
                    "filed_on": document.get("filed_on") or item.get("filed_on"),
                    "format": _format_of(document.get("format"), document.get("filing_id"), local),
                    "official_url": document.get("official_url"),
                    "retrieved_from": document.get("retrieved_from"),
                    "index_url": document.get("index_url"),
                    "source": "br-diverse",
                    "source_root": "br-diverse",
                    "source_path": local,
                    "source_manifest": "br-diverse/manifest.json",
                    "source_manifest_sha256": manifest_sha,
                    "declared_bytes": document.get("bytes"),
                    "class_id": class_id,
                    "parent_cnpj": parent,
                    "manager": item.get("manager"),
                    "structure": item.get("structure"),
                    "annex": item.get("annex"),
                    "document_type": document.get("document_type"),
                    "role": document.get("role"),
                    "document_date": document.get("document_date"),
                    "reuse_terms": document.get("reuse_terms"),
                })
    source = {
        "archive": "br-diverse",
        "manifest": "br-diverse/manifest.json",
        "manifest_sha256": manifest_sha,
        "manifest_version": data.get("version"),
        "selected_classes": len(classes),
        "document_receipts": downloaded,
        "registry_sha256": (data.get("query") or {}).get("registry_sha256"),
        "annual_index_sha256": (data.get("query") or {}).get("annual_index_sha256"),
        "extras": [],
    }
    return records, source


def _load_us(batch, categories=US_CATEGORIES, strategy_map=None):
    archive = batch / "us" / "filings"
    path = archive / "manifest.json"
    data = _read_json(path)
    documents = data.get("documents")
    if not isinstance(documents, list):
        raise ValueError("%s lacks documents" % path)
    register_path = batch / "sources" / "us-funds.html"
    funds, ambiguous_funds = _us_register(register_path, categories)
    manifest_sha = _file_digest(path)
    register_sha = _file_digest(register_path)
    records = []
    downloaded = 0
    for document in documents:
        if not isinstance(document, dict) or document.get("status") not in (None, "downloaded"):
            continue
        downloaded += 1
        cik = _text(str(document.get("cik") or "")).replace(",", "")
        if not cik.isdigit():
            continue
        cik = cik.zfill(10)
        category = funds.get(cik)
        if category not in categories:
            continue
        sha = _sha(document.get("sha256"))
        local = _text(document.get("local_path")) or "objects/" + sha
        accession = _text(document.get("accessionNumber")) or _text(document.get("document_id"))
        if not sha or not accession:
            continue
        records.append({
            "category": category,
            "fund_id": cik,
            "document_id": accession,
            "sha256": sha,
            "filed_on": document.get("filingDate") or document.get("filed_on"),
            "format": _format_of(document.get("format"), document.get("primaryDocument"), local),
            "official_url": document.get("official_url"),
            "retrieved_from": document.get("retrieved_from"),
            "capture_url": document.get("capture_url"),
            "source_archive": document.get("source_archive"),
            "source": "us/filings",
            "source_root": "us/filings",
            "source_path": local,
            "source_manifest": "us/filings/manifest.json",
            "source_manifest_sha256": manifest_sha,
            "declared_bytes": document.get("bytes"),
            "form": document.get("form"),
            "primary_document": document.get("primaryDocument"),
            "fund_name": document.get("name"),
        })
    source = {
        "archive": "us/filings",
        "manifest": "us/filings/manifest.json",
        "manifest_sha256": manifest_sha,
        "document_receipts": downloaded,
        "register": "sources/us-funds.html",
        "register_sha256": register_sha,
        "register_funds": len(funds),
        "ambiguous_register_ciks": sorted(ambiguous_funds),
        "extras": [],
    }
    if strategy_map is not None:
        records = apply_us_strategy_map(records, strategy_map, categories)
    return records, source


def _load_extra(path, batch, categories, source, strategy_map=None):
    data = _read_json(path)
    rows = None
    for key in ("records", "documents"):
        if isinstance(data.get(key), list):
            rows = data[key]
            break
    if rows is None:
        raise ValueError("%s lacks a records or documents array" % path)
    manifest_sha = _file_digest(path)
    expanded = tuple(categories) in (EXPANDED_BR_CATEGORIES,
                                     EXPANDED_US_CATEGORIES)
    records, ignored, ignored_names = [], 0, []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("extra records must be mappings")
        original_category = row.get("category")
        category = _canonical_category(original_category, categories)
        if category is None:
            ignored += 1
            ignored_names.append(_text(original_category))
            continue
        sha = _sha(row.get("sha256"))
        fund = _text(row.get("fund_id"))
        if not fund and expanded:
            fund = _text(row.get("parent_cnpj") or row.get("fund_cnpj"))
            if not fund:
                fund = normalise_cnpj(row.get("CNPJ_FUNDO") or row.get("CNPJ")
                                      or row.get("cnpj"))
        document = _text(row.get("document_id"))
        local = _text(row.get("local_path"))
        if not (sha and fund and document and local):
            raise ValueError("extra record needs category, fund_id, document_id, sha256 and local_path")
        if Path(local).is_absolute():
            raise ValueError("extra local_path must be relative to --batch: %r" % local)
        record = {
            "category": category,
            "fund_id": fund,
            "document_id": document,
            "sha256": sha,
            "filed_on": row.get("filed_on"),
            "format": _format_of(row.get("format"), local),
            "official_url": row.get("official_url") or row.get("source_url"),
            "retrieved_from": row.get("retrieved_from"),
            "index_url": row.get("index_url"),
            "source": "extra",
            "source_root": ".",
            "source_path": local,
            "source_manifest": _portable(path, batch),
            "source_manifest_sha256": manifest_sha,
            "declared_bytes": row.get("bytes"),
            "provenance": row.get("provenance"),
            "class_id": row.get("class_id"),
        }
        if expanded and not record["class_id"]:
            record["class_id"] = normalise_cnpj(
                row.get("cnpj") or row.get("CNPJ") or row.get("class_cnpj")) or None
        records.append(record)
    if strategy_map is not None:
        records = apply_us_strategy_map(records, strategy_map, categories)
    extra_source = {
        "manifest": _portable(path, batch),
        "sha256": manifest_sha,
        "records": len(rows),
        "used_records": len(records),
        "ignored_categories": ignored,
    }
    if expanded:
        extra_source["ignored_category_names"] = sorted(set(ignored_names))
    source["extras"].append(extra_source)
    return records


def _resolve_input(value, batch):
    path = Path(value)
    if path.is_absolute():
        return path
    current = (Path.cwd() / path).resolve()
    if current.is_file():
        return current
    candidate = (batch / path).resolve()
    return candidate if candidate.is_file() else current


def _source_root(batch, row):
    root_name = row.get("source_root") or "."
    if Path(root_name).is_absolute() or ".." in Path(root_name).parts:
        raise ValueError("unsafe source root %r" % root_name)
    root = (batch / root_name).resolve()
    try:
        root.relative_to(batch)
    except ValueError:
        raise ValueError("source root escapes --batch: %r" % root_name)
    return root


def _verify_source(batch, row):
    local = _text(row.get("source_path"))
    if not local or Path(local).is_absolute() or ".." in Path(local).parts:
        raise ValueError("unsafe local_path %r" % row.get("source_path"))
    root = _source_root(batch, row)
    path = (root / local).resolve()
    try:
        path.relative_to(root)
        path.relative_to(batch)
    except ValueError:
        raise ValueError("source path escapes its archive: %r" % local)
    if not path.is_file():
        raise ValueError("missing source file: %s" % path)
    expected = _sha(row.get("sha256"))
    actual = _file_digest(path)
    if actual != expected:
        raise ValueError("SHA-256 mismatch for %s: expected %s, got %s"
                         % (path, expected, actual))
    return path, actual, path.stat().st_size


def _output_path(country, category, sha, fmt):
    return "%s/%s/%s.%s" % (country, _safe_component(category), sha, fmt)


def _manifest_document(batch, row, size, output_path):
    country = row["_country"]
    sha = _sha(row["sha256"])
    fmt = _format_of(row.get("format"), row["source_path"])
    archive_local = _text(row.get("source_path"))
    portable = "%s/%s" % (row["source_root"], archive_local) if row["source_root"] != "." else archive_local
    result = {
        "country": country,
        "category": row["category"],
        "fund_id": row["fund_id"],
        "filing_id": row["document_id"],
        "document_id": row["document_id"],
        "sha256": sha,
        "format": fmt,
        "bytes": size,
        "filed_on": row.get("filed_on"),
        "official_url": row.get("official_url"),
        "source_url": row.get("official_url"),
        "retrieved_from": row.get("retrieved_from"),
        "index_url": row.get("index_url"),
        "capture_url": row.get("capture_url"),
        "source_archive": row.get("source_archive"),
        "source": row.get("source"),
        "source_manifest": row.get("source_manifest"),
        "source_manifest_sha256": row.get("source_manifest_sha256"),
        "local_path": Path(portable).as_posix(),
        "source_path": Path(portable).as_posix(),
        "archive_local_path": archive_local,
        "output_path": output_path,
        "class_id": row.get("class_id"),
        "manager": row.get("manager"),
        "structure": row.get("structure"),
        "annex": row.get("annex"),
        "document_type": row.get("document_type"),
        "role": row.get("role"),
        "document_date": row.get("document_date"),
        "form": row.get("form"),
        "primary_document": row.get("primary_document"),
        "fund_name": row.get("fund_name"),
        "reuse_terms": row.get("reuse_terms"),
        "provenance": row.get("provenance"),
    }
    if "register_category" in row:
        result["register_category"] = row["register_category"]
    return result


def _scan_counts(stage, country, categories):
    counts = {}
    for category in categories:
        folder = stage / country / _safe_component(category)
        found = set()
        if folder.is_dir():
            for entry in folder.iterdir():
                if entry.is_symlink() or entry.is_file():
                    found.add(entry.name.rsplit(".", 1)[0])
        counts[category] = len(found)
    return counts


def _write_csv(path, documents):
    fields = ["country", "category", "fund_id", "filing_id", "document_id", "sha256",
              "format", "filed_on", "official_url", "retrieved_from", "source",
              "local_path", "output_path"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        for document in documents:
            writer.writerow(document)


def _same_release(stage, output):
    expected = {}
    for root, dirs, files in os.walk(stage):
        root_path = Path(root)
        for name in files + dirs:
            path = root_path / name
            key = path.relative_to(stage).as_posix()
            if path.is_symlink():
                expected[key] = ("link", os.readlink(path))
            elif path.is_file():
                expected[key] = ("file", _file_digest(path))
    actual = {}
    for root, dirs, files in os.walk(output):
        root_path = Path(root)
        for name in files + dirs:
            path = root_path / name
            key = path.relative_to(output).as_posix()
            if path.is_symlink():
                actual[key] = ("link", os.readlink(path))
            elif path.is_file():
                actual[key] = ("file", _file_digest(path))
    return expected == actual


def _commit(stage, output):
    if output.exists():
        if not output.is_dir():
            raise ValueError("output exists and is not a directory: %s" % output)
        entries = list(output.iterdir())
        if not entries:
            output.rmdir()
        else:
            manifest = output / "manifest.json"
            if not manifest.is_file() or not _same_release(stage, output):
                raise ValueError("output already contains a different or incomplete release: %s" % output)
            shutil.rmtree(stage)
            return "retained"
    os.replace(stage, output)
    return "created"


def _strategy_map_source(source, batch, categories):
    if isinstance(source, (str, Path)):
        path = _resolve_input(source, batch)
        return load_us_strategy_map(path, categories), path
    return validate_us_strategy_map(source, categories), None


def _strategy_map_provenance(mapping, path, batch):
    public = None
    if path is not None:
        try:
            public = Path(path).resolve().relative_to(batch).as_posix()
        except ValueError:
            public = Path(path).name
    provenance = {
        "schema": mapping.get("schema"),
        "version": mapping.get("version", mapping.get("schema_version")),
        "path": public,
        "sha256": _file_digest(Path(path)) if path is not None else None,
        "rule_count": len(mapping["rules"]),
        "rules": [dict(rule) for rule in mapping["rules"]],
    }
    return provenance


def _build_exact_release(batch, output, target, br_extras, us_extras,
                         br_total, us_total, expanded_categories=False,
                         us_strategy_map=None):
    batch = Path(batch).resolve()
    output = Path(output).resolve()
    for archive in (batch / "br-diverse", batch / "us" / "filings"):
        try:
            output.relative_to(archive.resolve())
        except ValueError:
            pass
        else:
            raise ValueError("output must not be inside the read-only archive %s" % archive)
    if not batch.is_dir():
        raise ValueError("--batch is not a directory: %s" % batch)

    br_categories = (EXPANDED_BR_CATEGORIES if expanded_categories
                     else BR_CATEGORIES)
    us_categories = (EXPANDED_US_CATEGORIES if expanded_categories
                     else US_CATEGORIES)
    mapping, map_path = (None, None)
    if us_strategy_map is not None:
        mapping, map_path = _strategy_map_source(us_strategy_map, batch,
                                                 us_categories)
    map_provenance = (_strategy_map_provenance(mapping, map_path, batch)
                      if mapping is not None else None)

    requests = []
    if br_total is not None:
        requests.append(("BR", _positive_target(br_total), br_categories, _load_br,
                         br_extras))
    if us_total is not None:
        requests.append(("US", _positive_target(us_total), us_categories, _load_us,
                         us_extras))
    if not requests:
        raise ValueError("exact mode requires --br-total and/or --us-total")

    plans = {}
    for country, total, categories, loader, extras in requests:
        overlay = mapping if country == "US" else None
        if country == "US":
            records, source = loader(batch, categories, strategy_map=overlay)
        else:
            records, source = loader(batch, categories)
        for extra in extras:
            records.extend(_load_extra(_resolve_input(extra, batch), batch,
                                       categories, source, strategy_map=overlay))
        if country == "US" and overlay is not None:
            register, register_ambiguous = _us_register(batch / "sources" / "us-funds.html",
                                                       US_CATEGORIES + ("Alternative Funds of Funds",))
            for row in records:
                cik, filed = _row_cik(row), _filing_date(row)
                if any(rule["cik"] == cik and filed and rule["from"] <= filed
                       and (rule["through"] is None or filed <= rule["through"])
                       for rule in overlay["rules"]):
                    row["register_category"] = ("Ambiguous in frozen register" if cik in register_ambiguous
                                                else register.get(cik, "Outside frozen register"))
        try:
            selected, prepared, quotas, ambiguous = _exact_selection(
                records, categories, total, us_strategy_map=overlay)
        except ValueError as error:
            raise ValueError("%s: %s" % (country, error)) from error
        plans[country] = {
            "total": total,
            "categories": categories,
            "selected": selected,
            "prepared": prepared,
            "quotas": quotas,
            "ambiguous": ambiguous,
            "source": source,
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".balance-documents-", dir=str(output.parent)))
    try:
        documents = []
        countries = {}
        source_index = {}
        for country, total, categories, loader, extras in requests:
            plan = plans[country]
            for row in plan["selected"]:
                row["_country"] = country
                source_path, actual, size = _verify_source(batch, row)
                fmt = _format_of(row.get("format"), row["source_path"])
                relative = _output_path(country, row["category"], actual, fmt)
                destination = stage / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.link(source_path, destination)
                documents.append(_manifest_document(batch, row, size, relative))

            counts = _scan_counts(stage, country, categories)
            expected = dict(plan["quotas"])
            if counts != expected:
                raise ValueError("exact %s counts differ from the quotas: %r != %r"
                                 % (country, counts, expected))
            materialized = sum(counts.values())
            if materialized != total:
                raise ValueError("exact %s produced %d of %d requested filings"
                                 % (country, materialized, total))
            bounds = {
                "lower": min(plan["quotas"].values()),
                "upper": max(plan["quotas"].values()),
            }
            info = {
                "mode": "exact",
                "categories": list(categories),
                "availability": {category: len(plan["prepared"][category])
                                 for category in categories},
                "counts": counts,
                "category_counts": dict(counts),
                "quota": total,
                "target": total,
                "exact_total": total,
                "category_quotas": dict(plan["quotas"]),
                "category_targets": dict(plan["quotas"]),
                "category_count_bounds": bounds,
                "distinct_originals": materialized,
                "total": materialized,
                "files": country,
                "sources": plan["source"],
                "excluded_multi_category_sha256": sorted(plan["ambiguous"]),
            }
            if expanded_categories or map_provenance is not None:
                info["taxonomy_edition"] = (
                    TAXONOMY_EDITION_EXPANDED if expanded_categories
                    else TAXONOMY_EDITION_LEGACY)
                info["taxonomy"] = {
                    "edition": info["taxonomy_edition"],
                    "expanded": bool(expanded_categories),
                    "categories": list(categories),
                }
            if country == "US" and map_provenance is not None:
                info["us_strategy_map"] = {key: map_provenance[key]
                                            for key in ("version", "path", "sha256",
                                                        "rule_count")}
            countries[country] = info
            source_index[country] = plan["source"]

        documents.sort(key=lambda item: (
            item["country"], item["category"], item["sha256"],
            item["fund_id"] or "", item["document_id"] or ""))
        exact_totals = {country: plans[country]["total"] for country in countries}
        distinct_totals = set(exact_totals.values())
        manifest_target = (next(iter(distinct_totals))
                           if len(distinct_totals) == 1 else target)
        manifest = {
            "schema": "balanced-document-release",
            "schema_version": 1,
            "mode": "exact",
            "target": manifest_target,
            "exact_totals": exact_totals,
            "categories": {country: list(info["categories"])
                           for country, info in countries.items()},
            "quotas": dict(exact_totals),
            "category_quotas": {country: dict(info["category_quotas"])
                                for country, info in countries.items()},
            "counts": {country: dict(info["counts"])
                       for country, info in countries.items()},
            "availability": {country: dict(info["availability"])
                             for country, info in countries.items()},
            "totals": {country: info["total"] for country, info in countries.items()},
            "countries": countries,
            "sources": source_index,
            "documents": documents,
        }
        if expanded_categories or map_provenance is not None:
            edition = (TAXONOMY_EDITION_EXPANDED if expanded_categories
                       else TAXONOMY_EDITION_LEGACY)
            manifest["taxonomy_edition"] = edition
            manifest["expanded_categories"] = bool(expanded_categories)
            manifest["taxonomy"] = {
                "edition": edition,
                "expanded": bool(expanded_categories),
                "categories": {country: list(info["categories"])
                               for country, info in countries.items()},
            }
        if map_provenance is not None:
            manifest["us_strategy_map"] = map_provenance
        for country, info in countries.items():
            manifest[country] = info
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2,
                                     sort_keys=True) + "\n").encode("utf-8")
        (stage / "manifest.json").write_bytes(manifest_bytes)
        _write_csv(stage / "documents.csv", documents)
        _commit(stage, output)
        return json.loads(manifest_bytes)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def build_release(batch, output, target=120, br_extras=(), us_extras=(),
                  br_total=None, us_total=None, expanded_categories=False,
                  us_strategy_map=None):
    """Build (or safely retain) one balanced release and return its manifest.

    Without ``br_total`` or ``us_total`` the legacy ``target`` per-category
    release is produced unchanged.  Supplying either total selects exact mode
    and builds only the requested country or countries.
    """
    if br_total is not None or us_total is not None:
        return _build_exact_release(batch, output, target, br_extras, us_extras,
                                    br_total, us_total, expanded_categories,
                                    us_strategy_map)
    target = _positive_target(target)
    batch = Path(batch).resolve()
    output = Path(output).resolve()
    for archive in (batch / "br-diverse", batch / "us" / "filings"):
        try:
            output.relative_to(archive.resolve())
        except ValueError:
            pass
        else:
            raise ValueError("output must not be inside the read-only archive %s" % archive)
    if not batch.is_dir():
        raise ValueError("--batch is not a directory: %s" % batch)

    br_records, br_source = _load_br(batch)
    us_records, us_source = _load_us(batch)
    for extra in br_extras:
        br_records.extend(_load_extra(_resolve_input(extra, batch), batch,
                                      BR_CATEGORIES, br_source))
    for extra in us_extras:
        us_records.extend(_load_extra(_resolve_input(extra, batch), batch,
                                      US_CATEGORIES, us_source))

    br_selected = select_balanced(br_records, BR_CATEGORIES, target)
    us_selected = select_balanced(us_records, US_CATEGORIES, target)
    br_prepared, br_ambiguous = _prepare(br_records, BR_CATEGORIES)
    us_prepared, us_ambiguous = _prepare(us_records, US_CATEGORIES)
    quotas = {
        "BR": min([target] + [len(br_prepared[c]) for c in BR_CATEGORIES]),
        "US": min([target] + [len(us_prepared[c]) for c in US_CATEGORIES]),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".balance-documents-", dir=str(output.parent)))
    try:
        documents = []
        for country, selected in (("BR", br_selected), ("US", us_selected)):
            for row in selected:
                row["_country"] = country
                source_path, actual, size = _verify_source(batch, row)
                fmt = _format_of(row.get("format"), row["source_path"])
                relative = _output_path(country, row["category"], actual, fmt)
                destination = stage / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.link(source_path, destination)
                documents.append(_manifest_document(batch, row, size, relative))

        countries = {}
        source_index = {"BR": br_source, "US": us_source}
        excluded = {"BR": br_ambiguous, "US": us_ambiguous}
        for country, selected in (("BR", br_selected), ("US", us_selected)):
            categories = BR_CATEGORIES if country == "BR" else US_CATEGORIES
            prepared = br_prepared if country == "BR" else us_prepared
            counts = _scan_counts(stage, country, categories)
            expected = {category: quotas[country] for category in categories}
            if counts != expected:
                raise ValueError("%s materialized counts differ from the quota: %r != %r"
                                 % (country, counts, expected))
            total = sum(counts.values())
            info = {
                "categories": list(categories),
                "availability": {c: len(prepared[c]) for c in categories},
                "counts": counts,
                "category_counts": dict(counts),
                "quota": quotas[country],
                "target": target,
                "distinct_originals": total,
                "total": total,
                "files": country,
                "sources": source_index[country],
                "excluded_multi_category_sha256": sorted(excluded[country]),
            }
            countries[country] = info

        documents.sort(key=lambda item: (
            item["country"], item["category"], item["sha256"],
            item["fund_id"] or "", item["document_id"] or ""))
        manifest = {
            "schema": "balanced-document-release",
            "schema_version": 1,
            "target": target,
            "categories": {"BR": list(BR_CATEGORIES), "US": list(US_CATEGORIES)},
            "quotas": dict(quotas),
            "counts": {country: dict(info["counts"]) for country, info in countries.items()},
            "availability": {country: dict(info["availability"])
                             for country, info in countries.items()},
            "totals": {country: info["total"] for country, info in countries.items()},
            "countries": countries,
            "BR": countries["BR"],
            "US": countries["US"],
            "sources": source_index,
            "documents": documents,
        }
        manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2,
                                     sort_keys=True) + "\n").encode("utf-8")
        (stage / "manifest.json").write_bytes(manifest_bytes)
        _write_csv(stage / "documents.csv", documents)
        _commit(stage, output)
        return json.loads(manifest_bytes)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def _positive_int(text):
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected an integer, got %r" % text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a balanced local source release for Brazil and the U.S.")
    parser.add_argument("--batch", required=True, type=Path,
                        help="read-only batch containing br-diverse, us/filings and sources")
    parser.add_argument("--output", required=True, type=Path,
                        help="release directory to create (or retain when identical)")
    parser.add_argument("--target", type=_positive_int, default=120,
                        help="maximum documents per category (default: 120)")
    parser.add_argument("--br-total", type=_positive_int, default=None,
                        metavar="N",
                        help="exact Brazilian filing total (builds BR only unless --us-total too)")
    parser.add_argument("--us-total", type=_positive_int, default=None,
                        metavar="N",
                        help="exact U.S. filing total (builds US only unless --br-total too)")
    parser.add_argument("--expanded-categories", action="store_true",
                        help="exact mode: use eight BR groups (add ETF) and "
                             "rename Fund of Hedge Funds to Alternative Funds of Funds")
    parser.add_argument("--us-strategy-map", type=Path, default=None,
                        metavar="JSON",
                        help="exact mode: dated proven CIK/strategy reassignment map")
    parser.add_argument("--br-extra", action="append", default=[], metavar="MANIFEST",
                        help="optional Brazilian extra manifest (repeatable)")
    parser.add_argument("--us-extra", action="append", default=[], metavar="MANIFEST",
                        help="optional U.S. extra manifest (repeatable)")
    args = parser.parse_args(argv)
    try:
        manifest = build_release(args.batch, args.output, args.target,
                                 args.br_extra, args.us_extra,
                                 br_total=args.br_total, us_total=args.us_total,
                                 expanded_categories=args.expanded_categories,
                                 us_strategy_map=args.us_strategy_map)
    except (OSError, ValueError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 1
    summary = {
        "output": str(args.output),
        "target": manifest["target"],
        "quotas": manifest["quotas"],
        "counts": manifest["totals"],
    }
    if manifest.get("mode") == "exact":
        summary["mode"] = "exact"
        summary["exact_totals"] = manifest["exact_totals"]
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
