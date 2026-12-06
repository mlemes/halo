#!/usr/bin/env python3
"""Top up the frozen U.S. interval-fund source cohort toward 125 originals per strategy.

This is an additive collector, not a release and not a replacement for the existing
source editions.  It reads the frozen 171-fund register, the stored EDGAR submission
metadata, the existing U.S. archive manifests and any verified un-attached raw records.
It writes only below ``--out`` and never changes ``us/filings`` or ``balanced/us-extra``.

Usage::

    PYTHONDONTWRITEBYTECODE=1 python3 dataset/collect_us_topup.py \
        --batch .cache/fund-terms-step1/batch \
        --out .cache/fund-terms-step1/batch/balanced/us-topup \
        --plan --expanded-categories \
        --us-strategy-map dataset/us_interval_strategy_evidence.json \
        --submissions-dir primary \
        --extra .cache/fund-terms-step1/batch/balanced/us-topup/manifest.json

The collector prefers canonical SEC EDGAR when ``SEC_USER_AGENT`` is configured, then
digest-verified Internet Archive, End of Term and Common Crawl captures.  The contact is
read only from ``SEC_USER_AGENT``, is used only for HTTPS SEC hosts, and is never logged,
saved in a manifest/state file, or sent to an archive.  Without that environment
variable the script is archive-only.  ``--plan`` performs no network requests and writes
no source edition.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from urllib.request import Request

try:  # Run as ``python dataset/collect_us_topup.py`` or import as a package module.
    from . import collect_us_strategy_filings as core
    from . import balance_documents as balance
except ImportError:  # pragma: no cover - exercised by the standalone CLI
    import collect_us_strategy_filings as core
    import balance_documents as balance

TOOL_VERSION = 2
LEGACY_ALT_FOF = "Fund of Hedge Funds"
ALT_FOF = "Alternative Funds of Funds"
US_CATEGORIES = (
    "Credit",
    "Real Estate",
    "PE/Venture Capital",
    "Multistrategy",
    "Equity",
    "Derivatives/ Insurance linked securities",
    "Other",
    ALT_FOF,
)
CATEGORY_ALIASES = {
    LEGACY_ALT_FOF.casefold(): ALT_FOF,
    "fund of hedge fund": ALT_FOF,
    "funds of hedge funds": ALT_FOF,
}
FOCUS_CATEGORIES = ("Equity", "Other", ALT_FOF)
STRATEGY_MAP_SCHEMA = "us-interval-strategy-evidence"
DEFAULT_STRATEGY_MAP = Path(__file__).resolve().with_name("us_interval_strategy_evidence.json")
DEFAULT_TARGET = 125
ROTATION_SALT = "fund-terms-us-topup-2026-12-04-v1/"
SEC_METADATA_HOSTS = {"data.sec.gov", "www.sec.gov", "sec.gov"}
TENDER_FORMS = {"SC TO-I", "SC TO-T", "SC 13E3", "SC 13E4", "SC 14D9", "SC 14D1"}
PROTECTED_OUTPUTS = (
    "us/filings", "us/archived", "us/eot", "us/commoncrawl",
    "balanced/us-extra", "balanced/active",
)


class TopupError(RuntimeError):
    pass


def _load_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_bytes())


def _safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)


def _is_true(value) -> bool:
    return value is True or str(value).strip().lower() in {"1", "yes", "true", "verified", "audited"}


def canonical_category(value):
    """Return one of the approved eight labels, mapping legacy FoHF wording."""
    text = " ".join(str(value or "").split())
    if text in US_CATEGORIES:
        return text
    return CATEGORY_ALIASES.get(text.casefold())


def _iso_day(value, field, index):
    text = str(value or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise TopupError("strategy map rule %d has an invalid %s date" % (index, field))
    try:
        date.fromisoformat(text)
    except ValueError:
        raise TopupError("strategy map rule %d has an invalid %s date" % (index, field)) from None
    return text


def load_us_strategy_map(path: Path):
    """Load and strictly validate the versioned date-specific category overlay.

    Overlaps for one CIK are allowed only when every overlapping rule names the same
    category.  There is deliberately no catch-all category: rows outside an explicit
    rule and outside the frozen register remain ineligible.
    """
    try:
        mapping = balance.validate_us_strategy_map(_load_json(path, None), US_CATEGORIES)
    except (ValueError, TypeError) as exc:
        raise TopupError(str(exc)) from None
    by_cik = collections.defaultdict(list)
    for rule in mapping["rules"]:
        by_cik[rule["cik"]].append(rule)
    return {"path": str(path), "version": mapping["version"],
            "schema": STRATEGY_MAP_SCHEMA, "rules": mapping["rules"],
            "by_cik": dict(by_cik)}


load_strategy_map = load_us_strategy_map


def _overlay_category(cik: str, filed_on: str, strategy_map):
    if not strategy_map or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(filed_on or "")):
        return None
    matches = {rule["category"] for rule in strategy_map["by_cik"].get(cik, [])
               if rule["from"] <= filed_on and (rule["through"] is None or filed_on <= rule["through"])}
    if len(matches) > 1:  # defensive; load_us_strategy_map rejects this earlier
        raise TopupError("contradictory strategy evidence for CIK %s on %s" % (cik, filed_on))
    return next(iter(matches)) if matches else None


def effective_category(cik: str, filed_on: str, funds: dict, strategy_map=None):
    """Apply the same inclusive overlay to acquisition and plan selection."""
    cik = str(cik or "").strip().zfill(10)
    overlay = _overlay_category(cik, filed_on, strategy_map)
    if overlay:
        return overlay
    fund = funds.get(cik)
    if not fund or fund.get("_overlay_only") or fund.get("_historical_only"):
        return None
    return canonical_category(fund.get("category"))


def _normalize_candidate(raw, funds, strategy_map=None):
    """Normalise a row, letting only an explicit dated map rule precede DATE_FROM."""
    cik = str(raw.get("cik") or "").strip().zfill(10)
    filed = str(raw.get("filingDate") or "").strip()
    overlay = _overlay_category(cik, filed, strategy_map)
    original_from = core.DATE_FROM
    try:
        if overlay and filed < original_from:
            core.DATE_FROM = filed
        return core.normalize_candidate(raw, funds)
    finally:
        core.DATE_FROM = original_from


def _sec_json_fetch(url: str, limit: int = 64 * 1024 * 1024):
    """Fetch official SEC JSON without ever placing the contact anywhere but the header."""
    if not core._SEC_READY or not core._SEC_CONTACT:
        raise TopupError("SEC_USER_AGENT is not configured")
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.hostname not in SEC_METADATA_HOSTS
            or parts.username or parts.password or parts.port not in (None, 443)):
        raise TopupError("metadata URL is not an official HTTPS SEC endpoint")
    if any(host in core._DENIED_HOSTS for host in SEC_METADATA_HOSTS):
        raise TopupError("SEC endpoint already denied in this run")
    headers = {
        "User-Agent": core._SEC_CONTACT,
        "Accept": "application/json,text/plain,*/*",
        "Accept-Encoding": "gzip",
    }
    for attempt in range(3):
        core.rate_gate()
        try:
            with core._OPENER.open(Request(url, headers=headers), timeout=45) as response:
                final = response.geturl()
                final_part = urlsplit(final)
                if (final_part.scheme != "https" or final_part.hostname not in SEC_METADATA_HOSTS
                        or final_part.hostname != parts.hostname):
                    raise TopupError("SEC metadata request changed host")
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise TopupError("SEC metadata response is too large")
                if response.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                if len(raw) > limit:
                    raise TopupError("decompressed SEC metadata response is too large")
                return raw, final
        except HTTPError as exc:
            status = exc.code
            exc.close()
            if status in (401, 403, 451, 429):
                core._DENIED_HOSTS.add(parts.hostname or "")
                raise TopupError("SEC metadata access denied") from None
            if status not in (500, 502, 503, 504) or attempt == 2:
                raise TopupError("SEC metadata endpoint returned HTTP %d" % status) from None
        except (URLError, OSError) as exc:
            if attempt == 2:
                raise TopupError("SEC metadata endpoint unavailable (%s)" % type(
                    getattr(exc, "reason", exc)).__name__) from None
        core.time.sleep(3 * (attempt + 1))
    raise TopupError("SEC metadata endpoint unavailable")


def _safe_provenance(value):
    if isinstance(value, dict):
        return {key: _safe_provenance(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_provenance(item) for item in value]
    if isinstance(value, str):
        if core._SEC_CONTACT:
            value = value.replace(core._SEC_CONTACT, "<contact>")
        parts = urlsplit(value)
        if parts.scheme in ("http", "https"):
            return urlunsplit((parts.scheme, parts.hostname or "", parts.path, "", ""))
        return value.split("?", 1)[0] if "?" in value else value
    return value


def _metadata_cache(out: Path):
    path = out / "metadata/index.json"
    data = _load_json(path, {"version": 1, "urls": {}})
    if not isinstance(data, dict) or not isinstance(data.get("urls"), dict):
        raise TopupError("metadata cache index is invalid")
    return data


def _fetch_cached_metadata(url: str, out: Path, cache: dict):
    entry = cache["urls"].get(url)
    if isinstance(entry, dict) and entry.get("sha256") and entry.get("local_path"):
        path = out / entry["local_path"]
        if path.is_file():
            data = path.read_bytes()
            if core.digest(data) == entry["sha256"]:
                return data, "cached"
    data, final = _sec_json_fetch(url)
    checksum = core.digest(data)
    path = out / "metadata/objects" / checksum
    if not path.is_file():
        core.atomic_write(path, data)
    cache["urls"][url] = {
        "sha256": checksum,
        "local_path": path.relative_to(out).as_posix(),
        "bytes": len(data),
        "retrieved_from": _safe_provenance(final),
        "retrieved_on": datetime.now(timezone.utc).date().isoformat(),
    }
    core.save_json(out / "metadata/index.json", cache)
    return data, "fetched"


def _metadata_columns(root: dict, cik: str):
    try:
        root_cik = str(root.get("cik", "")).strip().zfill(10)
    except AttributeError:
        root_cik = ""
    if not isinstance(root, dict) or root_cik != cik:
        raise TopupError("submission metadata belongs to a different CIK")
    filings = root.get("filings")
    if not isinstance(filings, dict) or not isinstance(filings.get("recent"), dict):
        raise TopupError("submission metadata lacks recent filings")
    columns = filings["recent"]
    if not all(isinstance(columns.get(key), list) for key in ("accessionNumber", "form", "filingDate", "primaryDocument")):
        raise TopupError("submission metadata columns are incomplete")
    length = len(columns["accessionNumber"])
    if any(len(columns[key]) != length for key in columns if isinstance(columns[key], list)):
        raise TopupError("submission metadata columns are misaligned")
    return filings


def _shard_overlaps(descriptor: dict, start: str, end: str) -> bool:
    try:
        before = descriptor.get("filingFrom")
        after = descriptor.get("filingTo")
        if before and date.fromisoformat(before) > date.fromisoformat(end):
            return False
        if after and date.fromisoformat(after) < date.fromisoformat(start):
            return False
    except (TypeError, ValueError):
        return True
    return True


def _rows_from_columns(columns: dict, cik: str, name: str):
    out = []
    length = len(columns["accessionNumber"])
    for i in range(length):
        try:
            raw = {
                "cik": cik,
                "accessionNumber": columns["accessionNumber"][i],
                "form": columns["form"][i],
                "filingDate": columns["filingDate"][i],
                "primaryDocument": columns["primaryDocument"][i],
                "name": name or cik,
            }
            file_numbers = columns.get("fileNumber")
            if isinstance(file_numbers, list) and i < len(file_numbers):
                raw["fileNumber"] = file_numbers[i]
            out.append(raw)
        except (IndexError, TypeError):
            continue
    return out


LOCAL_SUBMISSION_RE = re.compile(r"^(CIK(\d{10})(?:-submissions-(\d+))?)\.json$")


def _local_submission_url(name: str, cik: str):
    if name == "CIK%s.json" % cik:
        return "https://data.sec.gov/submissions/CIK%s.json" % cik
    match = re.fullmatch(r"CIK%s-submissions-[0-9]+\.json" % re.escape(cik), name)
    if match:
        return "https://data.sec.gov/submissions/" + name
    return None


def load_local_submissions(directory: Path, funds: dict):
    """Read archived official CIK JSON files and retain URL plus byte digest.

    The main ``CIK##########.json`` and any ``CIK##########-submissions-NNN.json``
    shard are accepted only when their filename, embedded CIK and table shape agree.
    No network request is made.  Rows stay subject to the same explicit map windows.
    """
    root = Path(directory).expanduser()
    if not root.is_dir():
        raise TopupError("--submissions-dir does not exist: %s" % root)
    rows, audit = [], []
    for path in sorted(root.rglob("CIK*.json")):
        if not path.is_file():
            continue
        name = path.name
        match = LOCAL_SUBMISSION_RE.fullmatch(name)
        if not match:
            continue
        cik = match.group(2)
        url = _local_submission_url(name, cik)
        if not url:
            continue
        try:
            body = path.read_bytes()
            root_object = json.loads(body)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            audit.append({"cik": cik, "url": url, "status": "invalid",
                          "reason": core.safe_reason(exc)})
            continue
        if cik not in funds:
            continue
        if match.group(3) is None:
            try:
                filings = _metadata_columns(root_object, cik)
            except (TopupError, ValueError, json.JSONDecodeError) as exc:
                audit.append({"cik": cik, "url": url, "status": "invalid",
                              "reason": core.safe_reason(exc)})
                continue
            columns = filings["recent"]
            kind = "current"
        else:
            columns = root_object
            if isinstance(columns, dict) and isinstance(columns.get("filings"), dict):
                columns = columns["filings"].get("recent", columns)
            if not isinstance(columns, dict) or not all(
                    isinstance(columns.get(key), list)
                    for key in ("accessionNumber", "form", "filingDate", "primaryDocument")):
                audit.append({"cik": cik, "url": url, "status": "invalid",
                              "reason": "history shard columns are incomplete"})
                continue
            length = len(columns["accessionNumber"])
            if any(len(columns[key]) != length for key in columns if isinstance(columns[key], list)):
                audit.append({"cik": cik, "url": url, "status": "invalid",
                              "reason": "history shard columns are misaligned"})
                continue
            kind = "history"
        checksum = core.digest(body)
        local_rows = _rows_from_columns(columns, cik, funds[cik]["name"])
        for row in local_rows:
            row.update(metadata_source=url, metadata_sha256=checksum,
                       metadata_local_path=str(path))
        rows.extend(local_rows)
        audit.append({"cik": cik, "url": url, "sha256": checksum,
                      "local_path": str(path), "kind": kind,
                      "bytes": len(body), "rows": len(local_rows), "status": "verified"})
    return rows, audit


def _add_overlay_only_funds(funds: dict, strategy_map, source_root: Path):
    """Admit only explicit map CIKs, taking names from existing discovery metadata."""
    if not strategy_map:
        return
    names = {}
    for name in ("us-discovery-expanded-cohorts.json", "us-discovery-extended-years.json",
                 "us-discovery-with-424b3.json"):
        data = _load_json(source_root / "sources" / name, {})
        if isinstance(data, dict) and isinstance(data.get("funds"), dict):
            for cik, fund_name in data["funds"].items():
                names.setdefault(str(cik).strip().zfill(10), str(fund_name))
        if isinstance(data, dict):
            for row in data.get("filings", []) if isinstance(data.get("filings"), list) else []:
                if isinstance(row, dict):
                    cik = str(row.get("cik") or "").strip().zfill(10)
                    if cik and row.get("name"):
                        names.setdefault(cik, str(row["name"]))
    for cik, rules in strategy_map["by_cik"].items():
        if cik in funds:
            continue
        funds[cik] = {
            "name": names.get(cik) or ("SEC CIK " + cik),
            "category": rules[-1]["category"],
            "_overlay_only": True,
        }


def load_extra_manifests(paths, funds: dict):
    """Read earlier verified U.S. top-up manifests as baseline supply, not new downloads."""
    result = []
    for raw_path in paths or []:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise TopupError("--extra manifest does not exist: %s" % path)
        data = _load_json(path, None)
        if not isinstance(data, dict) or not isinstance(data.get("documents"), list):
            raise TopupError("--extra is not a U.S. source manifest: %s" % path)
        for row in data["documents"]:
            if not isinstance(row, dict):
                continue
            raw_cik = str(row.get("cik") or row.get("fund_id") or "").strip()
            category = canonical_category(row.get("category"))
            if not raw_cik.isdigit() or not category:
                continue
            cik = raw_cik.zfill(10)
            if cik not in funds:
                funds[cik] = {
                    "name": str(row.get("name") or row.get("fund_name") or ("SEC CIK " + cik)),
                    "category": category,
                    "_extra_only": True,
                }
        result.append((path, data))
    return result


def refresh_metadata(source_root: Path, out: Path, funds: dict, category_counts, targets: dict,
                     category_for_fund=None, date_floor_for=None) -> dict:
    """Fetch current submissions JSON and every overlapping historical shard.

    Historical shards such as ``CIK##########-submissions-001.json`` are read from the
    SEC ``filings.files`` list; no shard name is guessed.  Only deficient strategies are
    refreshed, so the ordinary archive-only run performs no live requests.  The shard
    overlap window is widened only for CIKs with an explicit earlier map rule.
    """
    if not core._SEC_READY:
        return {"status": "skipped", "reason": "SEC_USER_AGENT is not configured", "rows": [], "shards": []}
    cache = _metadata_cache(out)
    wanted = []
    for cik in sorted(funds):
        categories = {canonical_category(funds[cik].get("category"))}
        if category_for_fund:
            categories |= set(category_for_fund(cik))
        if any(cat and category_counts.get(cat, 0) < targets.get(cat, 0) for cat in categories):
            wanted.append(cik)
    rows, shards, errors = [], [], {}
    for cik in wanted:
        main_url = "https://data.sec.gov/submissions/CIK%s.json" % cik
        try:
            body, mode = _fetch_cached_metadata(main_url, out, cache)
            root = json.loads(body)
            filings = _metadata_columns(root, cik)
            main_sha = core.digest(body)
            rows.extend({**row, "metadata_source": main_url, "metadata_sha256": main_sha}
                        for row in _rows_from_columns(filings["recent"], cik, funds[cik]["name"]))
            shards.append({"cik": cik, "url": main_url, "mode": mode, "kind": "current"})
            floor = date_floor_for(cik) if date_floor_for else core.DATE_FROM
            for descriptor in filings.get("files", []):
                if not isinstance(descriptor, dict):
                    continue
                name = str(descriptor.get("name", ""))
                if not re.fullmatch(r"CIK%s-submissions-[0-9]+\.json" % re.escape(cik), name):
                    errors.setdefault(cik, []).append("invalid history shard name")
                    continue
                if not _shard_overlaps(descriptor, floor, core.DATE_TO):
                    continue
                shard_url = "https://data.sec.gov/submissions/" + name
                try:
                    shard_body, shard_mode = _fetch_cached_metadata(shard_url, out, cache)
                    shard_root = json.loads(shard_body)
                    columns = shard_root
                    if isinstance(shard_root, dict) and isinstance(shard_root.get("filings"), dict):
                        columns = shard_root["filings"].get("recent", shard_root)
                    if not isinstance(columns, dict) or not all(
                            isinstance(columns.get(key), list)
                            for key in ("accessionNumber", "form", "filingDate", "primaryDocument")):
                        raise TopupError("history shard columns are incomplete")
                    length = len(columns["accessionNumber"])
                    if any(len(columns[key]) != length for key in columns if isinstance(columns[key], list)):
                        raise TopupError("history shard columns are misaligned")
                    shard_sha = core.digest(shard_body)
                    rows.extend({**row, "metadata_source": shard_url, "metadata_sha256": shard_sha}
                                for row in _rows_from_columns(columns, cik, funds[cik]["name"]))
                    shards.append({"cik": cik, "url": shard_url, "mode": shard_mode, "kind": "history"})
                except (TopupError, ValueError, json.JSONDecodeError, OSError) as exc:
                    shards.append({"cik": cik, "url": shard_url, "kind": "history", "mode": "failed"})
                    errors.setdefault(cik, []).append(core.safe_reason(exc))
        except (TopupError, ValueError, json.JSONDecodeError) as exc:
            errors.setdefault(cik, []).append(core.safe_reason(exc))
    core.save_json(out / "metadata/index.json", cache)
    return {
        "status": "complete" if not errors else "partial",
        "funds_checked": len(wanted),
        "rows": rows,
        "shards": shards,
        "errors": errors,
    }


def scan_cached_metadata(source_root: Path):
    names = []
    for pattern in ("CIK[0-9]*-submissions-[0-9]*.json", "CIK[0-9]*.json"):
        for path in source_root.rglob(pattern):
            try:
                path.relative_to(source_root)
            except ValueError:
                continue
            names.append(path)
    return sorted({path.as_posix() for path in names})


def historical_reference_urls(funds: dict, category_counts, targets: dict, category_for_fund=None) -> list:
    result = []
    for cik in sorted(funds):
        categories = {canonical_category(funds[cik].get("category"))}
        if category_for_fund:
            categories |= set(category_for_fund(cik))
        if any(cat and category_counts.get(cat, 0) < targets.get(cat, 0) for cat in categories):
            result.append({
                "cik": cik,
                "category": funds[cik]["category"],
                "url": "https://data.sec.gov/submissions/CIK%s-submissions-001.json" % cik,
                "note": "reference only; fetch the shard only if the current SEC filings.files list names it",
            })
    return result


def load_cached(source_root: Path, funds: dict, extra_manifests=(), strategy_map=None):
    """Read the two existing U.S. editions and any earlier verified top-ups.

    Strategy overlays are applied to the filing date before accession and digest
    de-duplication, so reclassified funds cannot be counted twice in the old group.
    """
    manifests = [
        (source_root / "us/filings/manifest.json", _load_json(source_root / "us/filings/manifest.json", {})),
        (source_root / "balanced/us-extra/manifest.json", _load_json(source_root / "balanced/us-extra/manifest.json", {})),
    ]
    manifests.extend(extra_manifests)
    cached_by_accession = {}
    duplicates = []
    conflicts = []
    seen = set()
    for manifest, data in manifests:
        for row in data.get("documents", []) if isinstance(data, dict) else []:
            accession = str(row.get("accessionNumber") or row.get("document_id") or "").strip()
            cik = str(row.get("cik") or row.get("fund_id") or "").strip().zfill(10)
            if not accession or cik not in funds:
                conflicts.append({"accession": accession, "cik": cik, "reason": "fund is outside the frozen register"})
                continue
            if row.get("status") not in (None, "", "downloaded", "complete", "verified"):
                conflicts.append({"accession": accession, "cik": cik, "reason": "record is not downloaded"})
                continue
            filed = str(row.get("filingDate") or row.get("filed_on") or "").strip()
            overlay = _overlay_category(cik, filed, strategy_map)
            category = overlay or effective_category(cik, filed, funds, strategy_map)
            if not category:
                conflicts.append({"accession": accession, "cik": cik,
                                  "reason": "filing date is outside explicit strategy evidence"})
                continue
            declared = canonical_category(row.get("category"))
            if declared and declared != category and overlay is None:
                conflicts.append({
                    "accession": accession, "cik": cik, "declared": row.get("category"),
                    "register": category, "reason": "category disagrees with the frozen register",
                })
                continue
            if accession in seen:
                duplicates.append(accession)
                continue
            seen.add(accession)
            record = dict(row)
            record.update(cik=cik, fund_id=cik, category=category)
            cached_by_accession[accession] = record

    # A digest may occur at most once; a digest in two categories is ambiguous and is
    # not silently assigned to either group.
    by_hash = collections.defaultdict(lambda: collections.defaultdict(list))
    for accession, row in cached_by_accession.items():
        checksum = str(row.get("sha256") or "").lower()
        if checksum:
            by_hash[checksum][row["category"]].append(accession)
    ambiguous = {checksum for checksum, cats in by_hash.items() if len(cats) > 1}
    primary = {}
    duplicate_hash = []
    for checksum, cats in by_hash.items():
        if checksum in ambiguous:
            continue
        for category, accessions in cats.items():
            ordered = sorted(accessions)
            primary[ordered[0]] = cached_by_accession[ordered[0]]
            duplicate_hash.extend(ordered[1:])
    return {
        "by_accession": cached_by_accession,
        "primary": primary,
        "ambiguous_hashes": sorted(ambiguous),
        "duplicate_accessions": sorted(set(duplicates)),
        "duplicate_hash_accessions": sorted(duplicate_hash),
        "conflicts": conflicts,
        "manifests": [str(path) for path, data in manifests if isinstance(data, dict) and data],
    }


def _row_from_record(record: dict, funds: dict, strategy_map=None):
    cik = str(record.get("cik") or record.get("fund_id") or "").strip().zfill(10)
    accession = str(record.get("accessionNumber") or record.get("document_id") or "").strip()
    form = str(record.get("form") or "").strip()
    filed = str(record.get("filingDate") or record.get("filed_on") or "").strip()
    primary = str(record.get("primaryDocument") or record.get("primary_document") or "").strip()
    name = str(record.get("name") or record.get("fund_name") or funds.get(cik, {}).get("name") or cik)
    if cik not in funds:
        return None
    category = effective_category(cik, filed, funds, strategy_map)
    if not category:
        return None
    raw = {
        "cik": cik, "accessionNumber": accession, "form": form,
        "filingDate": filed, "primaryDocument": primary, "name": name,
    }
    if record.get("fileNumber"):
        raw["fileNumber"] = record["fileNumber"]
    row = _normalize_candidate(raw, funds, strategy_map)
    if not row or row["form"].upper() in TENDER_FORMS:
        return None
    row = dict(row)
    row["category"] = category
    return row


def load_discovery(source_root: Path, funds: dict, cached_by_accession: dict, extra_rows=(),
                   strategy_map=None, expanded=False):
    sources = [source_root / "sources/us-discovery-with-424b3.json"]
    if expanded:
        sources.extend([
            source_root / "sources/us-discovery-expanded-cohorts.json",
            source_root / "sources/us-discovery-extended-years.json",
        ])
    filings = []
    for path in sources:
        data = _load_json(path, {})
        if not isinstance(data, dict) or not isinstance(data.get("filings"), list):
            if path == sources[0]:
                raise TopupError("missing stored SEC submission discovery: sources/us-discovery-with-424b3.json")
            continue
        filings.extend(data["filings"])
    groups = collections.defaultdict(list)
    raw_count = 0
    for raw in filings + list(extra_rows):
        row = _row_from_record(raw, funds, strategy_map)
        if not row:
            continue
        raw_count += 1
        for key in ("metadata_source", "metadata_sha256", "metadata_local_path"):
            if raw.get(key):
                row[key] = raw[key]
        groups[row["document_id"]].append(row)
    eligible = {}
    conflicts = 0
    for accession, rows in groups.items():
        if accession in cached_by_accession:
            old = cached_by_accession[accession]
            chosen = next((row for row in rows if row["cik"] == old["cik"]), None)
            if chosen is None:
                chosen = _row_from_record(old, funds, strategy_map)
            if chosen is None:
                continue
            chosen = dict(chosen)
            chosen["category"] = old["category"]
            chosen["cik"] = old["cik"]
            chosen["fund_id"] = old["cik"]
            chosen["owner"] = "cached"
        else:
            owners = {row["cik"] for row in rows}
            if len(owners) > 1:
                conflicts += 1
            chosen = min(rows, key=lambda row: (
                row["cik"] != core.FIRST_TRUST, row["cik"], row["form"], row["primary_document"]
            ))
            chosen = dict(chosen)
            chosen["owner"] = "discovery"
        eligible[accession] = chosen

    # Report, but do not admit, stored filers outside the frozen register unless an
    # explicit strategy-map rule or earlier top-up manifest named them.
    outside_filings = 0
    outside_ciks = set()
    expanded_data = _load_json(source_root / "sources/us-discovery-expanded-cohorts.json", {})
    for raw in expanded_data.get("filings", []) if isinstance(expanded_data, dict) else []:
        cik = str(raw.get("cik", "")).strip().zfill(10)
        if cik in funds:
            continue
        probe = {**funds, cik: {"name": raw.get("name", cik), "category": ALT_FOF}}
        row = _row_from_record(raw, probe, None)
        if not row:
            continue
        outside_filings += 1
        outside_ciks.add(cik)
    return {
        "eligible": eligible,
        "raw_count": raw_count,
        "duplicate_accessions": len(groups) - len(eligible),
        "shared_accession_conflicts": conflicts,
        "outside_register": {"funds": len(outside_ciks), "filings": outside_filings},
    }


def load_historical_evidence(path: Path | None, funds: dict, strategy_map=None):
    if not path:
        return [], []
    data = _load_json(path, [])
    if not isinstance(data, list):
        raise TopupError("historical evidence must be a JSON array")
    accepted, rejected = [], []
    for index, record in enumerate(data):
        if not isinstance(record, dict):
            rejected.append({"index": index, "reason": "record is not an object"})
            continue
        missing = [key for key in ("cik", "accessionNumber", "filingDate", "form", "primaryDocument",
                                   "category", "audited_by", "audit_date", "evidence_url", "evidence_note")
                   if not str(record.get(key) or "").strip()]
        if missing:
            rejected.append({"index": index, "reason": "missing " + ", ".join(missing)})
            continue
        category = canonical_category(record["category"])
        if not category:
            rejected.append({"index": index, "reason": "unknown category"})
            continue
        if not (_is_true(record.get("interval_fund")) or str(record.get("fund_type", "")).lower() == "interval"):
            rejected.append({"index": index, "reason": "no audited interval-fund evidence"})
            continue
        cik = str(record["cik"]).strip().zfill(10)
        filed = str(record["filingDate"]).strip()
        overlay = _overlay_category(cik, filed, strategy_map)
        if overlay and overlay != category:
            rejected.append({"index": index, "reason": "category contradicts strategy-map evidence"})
            continue
        existing = funds.get(cik)
        if existing and not existing.get("_historical_only") and not existing.get("_overlay_only"):
            expected = overlay or canonical_category(existing.get("category"))
            if expected and expected != category:
                rejected.append({"index": index, "reason": "category conflicts with frozen register"})
                continue
        if not existing or existing.get("_overlay_only"):
            name = (record.get("name") or record.get("fund_name")
                    or (existing or {}).get("name") or ("SEC CIK " + cik))
            funds[cik] = {
                "name": str(name),
                "category": category,
                "_historical_only": True,
            }
        try:
            row = _normalize_candidate(record, funds, strategy_map)
        except (TypeError, ValueError):
            row = None
        if not row or row["form"].upper() in TENDER_FORMS:
            rejected.append({"index": index, "reason": "filing does not satisfy the form/date filter"})
            continue
        row = dict(row)
        row.update(category=category, owner="historical-evidence",
                   audit={"audited_by": record["audited_by"], "audit_date": record["audit_date"],
                          "evidence_url": record["evidence_url"], "evidence_note": record["evidence_note"]})
        accepted.append(row)
    return accepted, rejected


def _valid_orphan_payload(row: dict, data: bytes):
    try:
        core.validate_primary(row, data, "local-cache")
    except (core.FetchFailure, ValueError):
        return False
    return True


def load_orphans(source_root: Path, funds: dict, eligible: dict, cached_by_accession: dict):
    """Find eligible raw SEC originals already on disk but absent from both manifests."""
    orphans = {}
    by_accession = {row["document_id"]: row for row in eligible.values()}
    for records in sorted(source_root.glob("us/*/records")):
        source_dir = records.parent
        for path in sorted(records.glob("*.json")):
            record = _load_json(path, {})
            if not isinstance(record, dict):
                continue
            accession = str(record.get("accessionNumber", "")).strip()
            if not accession or accession in cached_by_accession or accession not in by_accession:
                continue
            row = by_accession[accession]
            if str(record.get("cik", "")).strip().zfill(10) != row["cik"]:
                continue
            if str(record.get("form", "")).strip() != row["form"]:
                continue
            if str(record.get("primaryDocument", "")).strip() != row["primary_document"]:
                continue
            if "exhibit" in str(record.get("source_form", "")).lower():
                continue
            local = str(record.get("local_path", "")).strip()
            checksum = str(record.get("sha256", "")).lower()
            if not local or not re.fullmatch(r"[0-9a-f]{64}", checksum) or local.startswith("/") or ".." in Path(local).parts:
                continue
            raw_path = source_dir / local
            verified = False
            if raw_path.is_file():
                try:
                    data = raw_path.read_bytes()
                    verified = core.digest(data) == checksum and _valid_orphan_payload(row, data)
                except OSError:
                    verified = False
            orphans[accession] = {
                "row": row,
                "record": record,
                "source_root": source_dir,
                "raw_path": raw_path,
                "verified": verified,
            }
    return orphans


def _category_counts(records) -> collections.Counter:
    return collections.Counter(row["category"] for row in records.values())


def _capture_set(source_root: Path, rows):
    ia, eot, cc = core.read_capture_maps(source_root, rows)
    return set(ia) | set(eot) | set(cc)


def _fund_rank(cik: str) -> str:
    return hashlib.sha256((ROTATION_SALT + cik).encode()).hexdigest()


def _select_rows(rows, need: int, orphan_by_accession: dict):
    if need <= 0:
        return []

    def rotate(pool):
        by_fund = collections.defaultdict(list)
        for row in pool:
            by_fund[row["cik"]].append(row)
        for bucket in by_fund.values():
            bucket.sort(key=lambda row: (
                0 if row["document_id"] in orphan_by_accession else 1,
                0 if row.get("has_capture") else 1,
                row["filed_on"], row["document_id"], row["primary_document"],
            ))
        funds = sorted(by_fund, key=lambda cik: (_fund_rank(cik), cik))
        positions = {cik: 0 for cik in funds}
        while True:
            emitted = False
            for cik in funds:
                position = positions[cik]
                bucket = by_fund[cik]
                if position < len(bucket):
                    emitted = True
                    yield bucket[position]
                positions[cik] += 1
            if not emitted:
                break

    selected = []
    orphans = [row for row in rows if row["document_id"] in orphan_by_accession]
    rest = [row for row in rows if row["document_id"] not in orphan_by_accession]
    for pool in (orphans, rest):
        for row in rotate(pool):
            if len(selected) >= need:
                return selected
            selected.append(row)
    return selected


def build_plan(source_root: Path, funds: dict, cached: dict, eligible: dict,
               captures: set, orphans: dict, targets: dict):
    cached_counts = collections.Counter(row["category"] for row in cached["primary"].values())
    rows = []
    planned = {}
    for category in US_CATEGORIES:
        target = targets[category]
        cached_accessions = {a for a, row in cached["by_accession"].items() if row["category"] == category}
        eligible_accessions = {a for a, row in eligible.items() if row["category"] == category}
        remaining_accessions = eligible_accessions - cached_accessions
        remaining = [eligible[a] for a in sorted(remaining_accessions)]
        for row in remaining:
            row["has_capture"] = row["document_id"] in captures
        orphan_rows = [row for row in remaining if row["document_id"] in orphans]
        adoptable = [row for row in orphan_rows if orphans[row["document_id"]]["verified"]]
        deficit = max(0, target - cached_counts.get(category, 0))
        queue = _select_rows(remaining, len(remaining), orphans)
        chosen = queue[:deficit]
        planned[category] = queue
        planned_adopt = [row for row in chosen if row["document_id"] in {r["document_id"] for r in adoptable}]
        rows.append({
            "category": category,
            "cached": cached_counts.get(category, 0),
            "eligible": len(eligible_accessions),
            "remaining": len(remaining_accessions),
            "offline_captured": len({a for a in remaining_accessions if a in captures}),
            "unattached_raw": len(orphan_rows),
            "unattached_verified": len(adoptable),
            "deficit": deficit,
            "planned": len(chosen),
            "planned_adopt": len(planned_adopt),
            "planned_other": len(chosen) - len(planned_adopt),
            "max_after": cached_counts.get(category, 0) + len(chosen),
            "shortfall": max(0, target - cached_counts.get(category, 0) - len(chosen)),
        })
    return rows, planned, cached_counts


def per_cik_totals(funds, cached, eligible, planned=None):
    """Current fund-level totals for the constrained categories, before dedup loss."""
    counts = collections.defaultdict(lambda: {"cached": 0, "eligible": 0, "planned": 0})
    for row in cached["primary"].values():
        if row["category"] in FOCUS_CATEGORIES:
            counts[(row["category"], row["cik"])]["cached"] += 1
    seen = collections.defaultdict(set)
    for row in eligible.values():
        if row["category"] in FOCUS_CATEGORIES:
            seen[(row["category"], row["cik"])].add(row["document_id"])
    for key, accessions in seen.items():
        counts[key]["eligible"] = len(accessions)
    for category, rows in (planned or {}).items():
        if category in FOCUS_CATEGORIES:
            for row in rows:
                counts[(category, row["cik"])]["planned"] += 1
    result = []
    for (category, cik), values in counts.items():
        remaining = max(0, values["eligible"] - values["cached"])
        result.append({
            "category": category, "cik": cik,
            "name": funds.get(cik, {}).get("name") or cik,
            "cached": values["cached"], "eligible": values["eligible"],
            "remaining": remaining, "planned": values["planned"],
            "max_quota": values["cached"] + remaining,
        })
    return sorted(result, key=lambda row: (FOCUS_CATEGORIES.index(row["category"]), row["cik"]))


def print_plan(rows, funds, cached, eligible, captures, orphans, metadata, outside, target_total,
               planned=None):
    print("PLAN ONLY: 0 source files downloaded, 0 files written to an edition")
    print("Frozen register: %d interval funds; %d distinct eligible accessions; %d manifest originals" % (
        len(funds), len(eligible), len(cached["primary"])))
    header = ["category", "cached", "eligible", "remaining", "offline", "raw_orphan", "deficit125",
              "planned", "adopt", "max_after", "shortfall"]
    print("\t".join(header))
    for row in rows:
        print("\t".join(str(row[key]) for key in (
            "category", "cached", "eligible", "remaining", "offline_captured",
            "unattached_raw", "deficit", "planned", "planned_adopt", "max_after", "shortfall")))
    print("\t".join(str(value) for value in (
        "TOTAL", sum(r["cached"] for r in rows), sum(r["eligible"] for r in rows),
        sum(r["remaining"] for r in rows), sum(r["offline_captured"] for r in rows),
        sum(r["unattached_raw"] for r in rows), sum(r["deficit"] for r in rows),
        sum(r["planned"] for r in rows), sum(r["planned_adopt"] for r in rows),
        sum(r["max_after"] for r in rows), sum(r["shortfall"] for r in rows))))
    print("Arithmetic target if every category reached 125: %d; planned additions: %d; irreducible shortfall: %d." % (
        target_total, sum(r["planned"] for r in rows), sum(r["shortfall"] for r in rows)))
    print("Archive-captured remaining eligible: %d; verified un-attached raw originals: %d." % (
        sum(r["offline_captured"] for r in rows), sum(1 for item in orphans.values() if item["verified"])))
    print("SEC contact: %s (used only through SEC_USER_AGENT; never printed or saved)." % (
        "configured" if core._SEC_READY else "not configured; archive-only"))
    print("Stored SEC metadata shards: %d; historical shard references for deficient categories: %d." % (
        len(metadata.get("cached_shards", [])), len(metadata.get("references", []))))
    print("Broader scope, not counted: %d outside-register filers and %d accepted-form filings; audited category/interval evidence is required." % (
        outside.get("funds", 0), outside.get("filings", 0)))
    print("Per-CIK totals (Equity, Other, Alternative Funds of Funds):")
    print("\t".join(["category", "cik", "name", "cached", "eligible", "remaining", "planned", "max_quota"]))
    for item in per_cik_totals(funds, cached, eligible, planned):
        print("\t".join(str(item[key]) for key in (
            "category", "cik", "name", "cached", "eligible", "remaining", "planned", "max_quota")))


def _verify_out_document(base: Path, out: Path, row: dict):
    try:
        local = (base / row["local_path"]).resolve()
        local.relative_to(out.resolve())
        if not local.is_file() or core.digest(local.read_bytes()) != row["sha256"]:
            return False
    except (KeyError, OSError, ValueError):
        return False
    return True


def load_existing_out(batch_root: Path, out: Path):
    manifest = _load_json(out / "manifest.json", {})
    if not manifest:
        return {}, {}
    if manifest.get("tool") != "collect_us_topup.py":
        raise TopupError("output directory already contains a different edition")
    base = batch_root if manifest.get("path_base", "batch") == "batch" else out
    docs = {}
    for row in manifest.get("documents", []):
        if not _verify_out_document(base, out, row):
            continue
        docs[row["document_id"]] = row
    return docs, manifest


def _check_out_path(batch_root: Path, out: Path):
    try:
        out.resolve().relative_to(batch_root.resolve())
    except ValueError:
        pass
    protected = [batch_root / name for name in PROTECTED_OUTPUTS]
    for path in protected:
        try:
            out.resolve().relative_to(path.resolve())
            raise TopupError("refusing to write into protected edition %s" % path.name)
        except ValueError:
            continue
    if out.exists() and any(out.iterdir()) and not (out / "manifest.json").is_file():
        marker = _load_json(out / "metadata/topup-owner.json", {})
        if marker != {"tool": "collect_us_topup.py", "batch_root": str(batch_root)} or any(p.name != "metadata" for p in out.iterdir()):
            raise TopupError("output directory is not empty and is not a resumable top-up edition")


def _copy_or_link(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name("." + destination.name + ".tmp")
    try:
        try:
            os.link(source, tmp)
        except OSError:
            shutil.copyfile(source, tmp)
        os.replace(tmp, destination)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _adopt(out: Path, orphan: dict):
    row = orphan["row"]
    source = orphan["raw_path"]
    if not source.is_file():
        raise TopupError("un-attached raw file is missing")
    data = source.read_bytes()
    digest = core.digest(data)
    if digest != orphan["record"]["sha256"]:
        raise TopupError("un-attached raw file digest mismatch")
    if not _valid_orphan_payload(row, data):
        raise TopupError("un-attached raw file is not a complete primary filing")
    destination = out / "objects" / digest
    if not destination.is_file():
        _copy_or_link(source, destination)
    evidence = {
        "source": orphan["record"].get("source_archive", "cached raw"),
        "source_archive": orphan["record"].get("source_archive", "cached raw"),
        "source_form": orphan["record"].get("source_form", "primary document"),
        "retrieved_from": orphan["record"].get("retrieved_from", row["official_url"]),
        "adopted_from": orphan["record"].get("local_path"),
        "adopted_sha256": digest,
    }
    return data, evidence, None


def _acquire(source_root: Path, row: dict, captures: dict):
    reasons = []
    result, reason, denied = core.try_sec(row)
    if result:
        return result, None, denied
    if reason:
        reasons.append(reason)
    accession = row["document_id"]
    result, reason, denied2 = core.try_internet_archive(row, captures.get("ia", {}).get(accession, {}))
    if result:
        return result, None, denied2
    if reason:
        reasons.append(reason)
    for source_name, options, origin, prefix in (
        ("End of Term Web Archive", captures.get("eot", {}).get(accession, []), "https://eotarchive.s3.amazonaws.com/", "crawl-data/EOT-"),
        ("Common Crawl", captures.get("cc", {}).get(accession, []), "https://data.commoncrawl.org/", "crawl-data/CC-MAIN-"),
    ):
        result, reason, *extra = core.try_warc_source(row, options, source_name, origin, prefix)
        if result:
            return result, None, (extra[0] if extra and isinstance(extra[0], core.Denied) else None)
        if reason:
            reasons.append(reason)
    return None, "; ".join(dict.fromkeys(reasons)) or "no verified public capture", denied2


def _record_for(row, body, evidence, submission, out: Path, path_base: Path):
    checksum = core.digest(body)
    destination = out / "objects" / checksum
    if not destination.is_file():
        core.atomic_write(destination, body)
    fields = {}
    if submission is not None:
        submission_sha, submission_path = core.store_submission(out, submission)
        fields = {
            "submission_sha256": submission_sha,
            "submission_local_path": submission_path.relative_to(path_base).as_posix(),
            "submission_bytes": len(submission),
        }
    provenance = _safe_provenance(dict(evidence))
    for key in ("metadata_source", "metadata_sha256", "metadata_local_path"):
        if row.get(key):
            provenance[key] = row[key]
    provenance["retrieved_on"] = datetime.now(timezone.utc).date().isoformat()
    record = {
        "category": row["category"], "fund_id": row["cik"], "document_id": row["document_id"],
        "sha256": checksum, "local_path": destination.relative_to(path_base).as_posix(),
        "official_url": row["official_url"], "filed_on": row["filed_on"],
        "format": core.extension(row), "source_provenance": provenance,
        "source_archive": provenance.get("source_archive", "SEC EDGAR"),
        "source_form": provenance.get("source_form", "primary document"),
        "cik": row["cik"], "accessionNumber": row["document_id"], "filingDate": row["filed_on"],
        "form": row["form"], "primaryDocument": row["primary_document"], "name": row["fund_name"],
        "bytes": len(body), **fields,
    }
    return record


def checkpoint(out: Path, batch_root: Path, docs: dict, cached_counts, targets, plan_rows,
               state: dict, status: str, adopted: int, downloaded: int, path_base_name: str = "batch"):
    ordered = sorted(docs.values(), key=lambda row: (row["category"], row["fund_id"], row["filed_on"], row["document_id"]))
    additions = collections.Counter(row["category"] for row in ordered)
    by_source = collections.Counter(row.get("source_archive", "Unknown") for row in ordered)
    by_format = collections.Counter(row.get("format", "bin") for row in ordered)
    projected = {cat: cached_counts.get(cat, 0) + additions.get(cat, 0) for cat in US_CATEGORIES}
    coverage = []
    for row in plan_rows:
        cat = row["category"]
        coverage.append({
            "category": cat, "cached": row["cached"], "eligible": row["eligible"],
            "deficit_to_target": row["deficit"], "planned": row["planned"],
            "actual_additions": additions.get(cat, 0), "projected": projected[cat],
            "shortfall": max(0, targets[cat] - projected[cat]),
            "eligible_remaining": row["remaining"],
            "failed_or_duplicate_attempts": sum(1 for accession in state.get("errors", {}) if accession in state.get("category_attempts", {}).get(cat, [])),
        })
    manifest = {
        "tool": "collect_us_topup.py", "version": TOOL_VERSION, "status": status,
        "batch_date": datetime.now(timezone.utc).date().isoformat(),
        "source_note": "Additive verified U.S. SEC originals for the frozen interval-fund register; not a release.",
        "batch_root": str(batch_root), "path_base": path_base_name, "target": targets, "counts": {
            "baseline_originals": sum(cached_counts.values()),
            "addition_documents": len(ordered),
            "addition_unique_accessions": len({row["document_id"] for row in ordered}),
            "addition_unique_sha256": len({row["sha256"] for row in ordered}),
            "by_category": dict(sorted(additions.items())),
            "by_source": dict(sorted(by_source.items())),
            "by_format": dict(sorted(by_format.items())),
            "adopted_from_cache": adopted, "downloaded_this_run": downloaded,
            "projected_total": sum(projected.values()),
        },
        "coverage": coverage, "shortfall": {row["category"]: row["shortfall"] for row in coverage},
        "documents": ordered,
    }
    core.save_json(out / "manifest.json", manifest)
    core.save_json(out / "coverage.json", {"target": targets, "coverage": coverage,
                                           "counts": manifest["counts"], "shortfall": manifest["shortfall"]})
    state.update(status=status, updated_on=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 counts=manifest["counts"], shortfall=manifest["shortfall"],
                 endpoints={host: dict(values) for host, values in sorted(core._ENDPOINTS.items())},
                 denied_hosts=sorted(core._DENIED_HOSTS))
    core.save_json(out / "state.json", state)
    return manifest


def execute(source_root: Path, batch_root: Path, out: Path, funds: dict, cached: dict,
            eligible: dict, orphan_map: dict, captures: dict, planned: dict, plan_rows,
            targets: dict, cached_counts, state: dict):
    _check_out_path(batch_root, out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        out.relative_to(batch_root)
        path_base_name, path_base = "batch", batch_root
    except ValueError:
        path_base_name, path_base = "out", out
    existing, old_manifest = load_existing_out(batch_root, out)
    docs = dict(existing)
    baseline_hashes = {str(row.get("sha256", "")).lower() for row in cached["by_accession"].values() if row.get("sha256")}
    seen_hashes = baseline_hashes | {row["sha256"] for row in docs.values()}
    adopted = int(old_manifest.get("counts", {}).get("adopted_from_cache", 0)) if old_manifest else 0
    downloaded = int(old_manifest.get("counts", {}).get("downloaded_this_run", 0)) if old_manifest else 0
    queue = []
    max_len = max((len(value) for value in planned.values()), default=0)
    for index in range(max_len):
        for category in US_CATEGORIES:
            if index < len(planned[category]):
                queue.append(planned[category][index])
    additions = collections.Counter(row["category"] for row in docs.values())
    for row in queue:
        if cached_counts.get(row["category"], 0) + additions[row["category"]] >= targets[row["category"]]:
            continue
        accession = row["document_id"]
        if accession in cached["by_accession"] or accession in docs:
            continue
        category_attempts = state.setdefault("category_attempts", {}).setdefault(row["category"], [])
        if accession not in category_attempts:
            category_attempts.append(accession)
        state.setdefault("attempts", {})[accession] = int(state.setdefault("attempts", {}).get(accession, 0)) + 1
        try:
            was_adopt = accession in orphan_map and orphan_map[accession]["verified"]
            if was_adopt:
                checksum = orphan_map[accession]["record"]["sha256"]
                if checksum in seen_hashes:
                    state.setdefault("duplicates", {})[accession] = "identical bytes already archived"
                    state.setdefault("errors", {})[accession] = "identical bytes already archived"
                    checkpoint(out, batch_root, docs, cached_counts, targets, plan_rows, state, "running", adopted, downloaded, path_base_name)
                    print("DUPLICATE %s" % accession, flush=True)
                    continue
                body, evidence, submission = _adopt(out, orphan_map[accession])
                action = "ADOPTED"
            else:
                result, reason, denied = _acquire(source_root, row, captures)
                if denied is not None and getattr(denied, "body", b""):
                    core.quarantine_page(out, batch_root, state, row, denied)
                if not result:
                    state.setdefault("errors", {})[accession] = reason or "no verified source"
                    checkpoint(out, batch_root, docs, cached_counts, targets, plan_rows, state, "running", adopted, downloaded, path_base_name)
                    print("MISS %s %s" % (accession, row["form"]), flush=True)
                    continue
                body, evidence, submission = result
                action = "OK"
            checksum = core.digest(body)
            if checksum in seen_hashes:
                state.setdefault("duplicates", {})[accession] = "identical bytes already archived"
                state.setdefault("errors", {})[accession] = "identical bytes already archived"
                checkpoint(out, batch_root, docs, cached_counts, targets, plan_rows, state, "running", adopted, downloaded, path_base_name)
                print("DUPLICATE %s" % accession, flush=True)
                continue
            record = _record_for(row, body, evidence, submission, out, path_base)
            docs[accession] = record
            additions[row["category"]] += 1
            seen_hashes.add(checksum)
            if was_adopt:
                adopted += 1
            else:
                downloaded += 1
            state.setdefault("errors", {}).pop(accession, None)
            checkpoint(out, batch_root, docs, cached_counts, targets, plan_rows, state, "running", adopted, downloaded, path_base_name)
            print("%s %s %s %s" % (action, accession, row["form"], record["source_archive"]), flush=True)
        except (TopupError, core.FetchFailure, core.Denied, OSError, ValueError, KeyError) as exc:
            state.setdefault("errors", {})[accession] = core.safe_reason(exc)
            checkpoint(out, batch_root, docs, cached_counts, targets, plan_rows, state, "running", adopted, downloaded, path_base_name)
            print("ERROR %s %s" % (accession, type(exc).__name__), flush=True)
    additions = collections.Counter(row["category"] for row in docs.values())
    projected = {cat: cached_counts.get(cat, 0) + additions.get(cat, 0) for cat in US_CATEGORIES}
    status = "target met" if all(projected[cat] >= targets[cat] for cat in US_CATEGORIES) else "partial"
    final = checkpoint(out, batch_root, docs, cached_counts, targets, plan_rows, state, status, adopted, downloaded, path_base_name)
    shortfall = final["shortfall"]
    print("Additions: %d (adopted %d, downloaded %d); projected total %d" % (
        len(docs), adopted, downloaded, final["counts"]["projected_total"]))
    print("Shortfall: " + ", ".join("%s=%d" % item for item in shortfall.items() if item))
    return 0 if not any(shortfall.values()) else 1


def _parse_targets(args):
    targets = {category: args.target for category in US_CATEGORIES}
    for value in args.category_target or []:
        if "=" not in value:
            raise TopupError("--category-target must be CATEGORY=INTEGER")
        category, number = value.split("=", 1)
        category = canonical_category(category.strip())
        if not category:
            raise TopupError("unknown category %r" % category)
        try:
            count = int(number)
        except ValueError:
            raise TopupError("category target must be an integer") from None
        if count <= 0:
            raise TopupError("category target must be positive")
        targets[category] = count
    if args.target <= 0:
        raise TopupError("--target must be positive")
    return targets


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Add verified U.S. interval-fund originals toward per-strategy targets without changing existing editions."
    )
    parser.add_argument("--batch", required=True, type=Path,
                        help="existing source cache containing sources/, us/ and balanced/")
    parser.add_argument("--out", type=Path, help="new top-up edition directory; required unless --plan")
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET,
                        help="target originals per U.S. strategy (default: 125)")
    parser.add_argument("--category-target", action="append", default=[],
                        help="override one strategy target, e.g. 'Credit=140' (repeatable)")
    parser.add_argument("--plan", "--dry-run", dest="plan", action="store_true",
                        help="print the frozen coverage table; no network and no edition writes")
    parser.add_argument("--plan-json", type=Path, help="optional path for a machine-readable plan")
    parser.add_argument("--historical-evidence", type=Path,
                        help="optional JSON array of audited historical interval-fund filings")
    parser.add_argument("--expanded-categories", action="store_true",
                        help="use the broader Alternative Funds of Funds taxonomy and expanded discovery sources")
    parser.add_argument("--us-strategy-map", type=Path,
                        help="versioned date-specific CIK/category evidence overlay (JSON)")
    parser.add_argument("--extra", action="append", default=[], type=Path,
                        help="earlier verified U.S. top-up manifest to count as current supply (repeatable)")
    parser.add_argument("--refresh-metadata", action="store_true",
                        help="fetch current SEC submissions JSON and named historical shards for deficient strategies")
    parser.add_argument("--submissions-dir", type=Path,
                        help="optional directory of archived official CIK submissions JSON files")
    args = parser.parse_args(argv)

    contact = os.environ.get("SEC_USER_AGENT", "").strip()
    if contact and "\n" not in contact and "\r" not in contact and re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", contact):
        core._SEC_CONTACT = contact
        core._SEC_READY = True
    elif contact and not args.plan:
        print("SEC access skipped: SEC_USER_AGENT is not a valid organizational contact", file=sys.stderr)

    batch_root = args.batch.expanduser().resolve()
    source_root = core.find_source_root(batch_root)
    try:
        targets = _parse_targets(args)
        if args.plan and args.refresh_metadata:
            raise TopupError("--plan cannot be combined with --refresh-metadata")
        if not args.plan:
            if not args.out:
                raise TopupError("--out is required unless --plan is used")
            args.out = args.out.expanduser().resolve()
            _check_out_path(batch_root, args.out)
            if args.refresh_metadata and (not args.out.exists() or not any(args.out.iterdir())):
                core.save_json(args.out / "metadata/topup-owner.json", {"tool": "collect_us_topup.py", "batch_root": str(batch_root)})
        map_path = args.us_strategy_map
        if map_path is None and args.expanded_categories and DEFAULT_STRATEGY_MAP.is_file():
            map_path = DEFAULT_STRATEGY_MAP
        strategy_map = load_us_strategy_map(map_path.expanduser().resolve()) if map_path else None
        funds = core.read_tracker(source_root / "sources/us-funds.html")
        if len(funds) < 100:
            raise TopupError("frozen interval-fund register is unexpectedly small")
        register_funds = len(funds)
        for fund in funds.values():
            fund["category"] = canonical_category(fund.get("category")) or fund.get("category")
        _add_overlay_only_funds(funds, strategy_map, source_root)
        extras = load_extra_manifests(args.extra, funds)
        evidence, rejected_evidence = load_historical_evidence(
            args.historical_evidence, funds, strategy_map)
        local_rows, local_audit = ([], [])
        if args.submissions_dir:
            local_rows, local_audit = load_local_submissions(args.submissions_dir, funds)
        cached = load_cached(source_root, funds, extras, strategy_map)
        expanded_discovery = args.expanded_categories or strategy_map is not None
        discovery = load_discovery(source_root, funds, cached["by_accession"],
                                   evidence + local_rows, strategy_map, expanded_discovery)
        eligible = discovery["eligible"]
        for row in evidence:
            eligible.setdefault(row["document_id"], row)
        cached_counts = collections.Counter(row["category"] for row in cached["primary"].values())

        def category_for_fund(cik):
            categories = {canonical_category(funds[cik].get("category"))}
            if strategy_map:
                categories.update(rule["category"] for rule in strategy_map["by_cik"].get(cik, []))
            return {category for category in categories if category}

        def date_floor_for(cik):
            if not strategy_map:
                return core.DATE_FROM
            starts = [rule["from"] for rule in strategy_map["by_cik"].get(cik, [])]
            return min(starts) if starts else core.DATE_FROM

        metadata = {"cached_shards": scan_cached_metadata(source_root),
                    "references": historical_reference_urls(funds, cached_counts, targets, category_for_fund),
                    "local_submissions": local_audit}
        if args.refresh_metadata:
            live = refresh_metadata(source_root, args.out, funds, cached_counts, targets,
                                    category_for_fund, date_floor_for)
            metadata["refresh"] = {key: value for key, value in live.items() if key != "rows"}
            if live.get("status") != "skipped":
                discovery = load_discovery(source_root, funds, cached["by_accession"],
                                           evidence + local_rows + live.get("rows", []), strategy_map,
                                           expanded_discovery)
                eligible = discovery["eligible"]
                for row in evidence:
                    eligible.setdefault(row["document_id"], row)
                metadata["cached_shards"] = scan_cached_metadata(source_root)

        orphans = load_orphans(source_root, funds, eligible, cached["by_accession"])
        ia, eot, cc = core.read_capture_maps(source_root, list(eligible.values()))
        captures_map = {"ia": ia, "eot": eot, "cc": cc}
        captures = set(ia) | set(eot) | set(cc)
        plan_rows, planned, cached_counts = build_plan(
            source_root, funds, cached, eligible, captures, orphans, targets)
        outside = discovery["outside_register"]
        if args.plan:
            print_plan(plan_rows, funds, cached, eligible, captures, orphans, metadata, outside,
                       sum(targets.values()), planned)
            if rejected_evidence:
                print("Historical evidence rejected: %d (strict audit fields required)." % len(rejected_evidence))
            if args.plan_json:
                core.save_json(args.plan_json, {
                    "target": targets, "register_funds": register_funds,
                    "categories": list(US_CATEGORIES),
                    "strategy_map": ({"path": strategy_map["path"],
                                      "version": strategy_map["version"],
                                      "rules": len(strategy_map["rules"])}
                                     if strategy_map else None),
                    "expanded_categories": args.expanded_categories,
                    "extras_read": [str(path) for path, data in extras],
                    "cached_manifests": cached["manifests"],
                    "counts": {row["category"]: row for row in plan_rows},
                    "per_cik": per_cik_totals(funds, cached, eligible, planned),
                    "metadata": {"cached_shards": len(metadata["cached_shards"]),
                                 "historical_references": metadata["references"],
                                 "local_submissions": metadata["local_submissions"]},
                    "outside_register": outside, "rejected_evidence": rejected_evidence,
                    "cache_anomalies": {
                        "ambiguous_hashes": cached["ambiguous_hashes"],
                        "duplicate_accessions": cached["duplicate_accessions"],
                        "conflicts": cached["conflicts"],
                        "discovery_shared_accessions": discovery["shared_accession_conflicts"],
                    },
                })
            return 0

        if not args.out:
            raise TopupError("--out is required unless --plan is used")
        out = args.out.expanduser().resolve()
        state = _load_json(out / "state.json", {}) if out.is_dir() else {}
        if not isinstance(state, dict):
            state = {}
        if "refresh" in metadata:
            state.setdefault("metadata_audits", []).append(metadata["refresh"])
        else:
            state.setdefault("metadata_audits", [])
        state.setdefault("version", TOOL_VERSION)
        state.setdefault("quarantine", [])
        state.setdefault("attempts", {})
        state.setdefault("errors", {})
        state.setdefault("damaged_resume_records", [])
        # Rebuild the queue against already admitted out records.
        existing_docs, _ = load_existing_out(batch_root, out) if out.is_dir() else ({}, {})
        existing_accessions = set(existing_docs)
        for category in US_CATEGORIES:
            needed = max(0, targets[category] - cached_counts.get(category, 0) - sum(
                1 for row in existing_docs.values() if row["category"] == category))
            if needed == 0:
                planned[category] = []
                continue
            pool = [row for row in planned[category] if row["document_id"] not in existing_accessions]
            planned[category] = pool
        plan_rows, _, cached_counts = build_plan(
            source_root, funds, cached, eligible, captures, orphans, targets)
        return execute(source_root, batch_root, out, funds, cached, eligible, orphans,
                       captures_map, planned, plan_rows, targets, cached_counts, state)
    except (TopupError, ValueError, OSError, KeyError, json.JSONDecodeError) as exc:
        print("ERROR: %s" % core.safe_reason(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
