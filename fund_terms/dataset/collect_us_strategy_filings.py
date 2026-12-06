#!/usr/bin/env python3
"""Acquire additional verified SEC filings for the active U.S. interval-fund cohort.

The batch is an additive source inventory, not a release.  It starts from the existing
us/filings manifest, prioritises every eligible First Trust Hedged Strategies accession,
then uses a deterministic Other/Equity fund rotation only to fill the requested target.
Access-denied pages are quarantined; only verified originals enter the manifest.
"""
from __future__ import annotations

import argparse
import base64
import collections
import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

SOURCE_ROOT = Path(__file__).resolve().parent
FALLBACK_SOURCE_ROOT = Path.cwd()
DATE_FROM = "2019-01-01"
DATE_TO = "2026-11-27"
FIRST_TRUST = "0001970466"
FILL_CATEGORIES = ("Other", "Equity")
ROTATION_SALT = "fund-terms-2026-12-03-v1/"
ACCEPTED_FORMS = {
    "N-23C3A", "N-23C3A/A", "N-2", "N-2/A", "486APOS", "486BPOS",
    "486BXT", "POS AMI", "497", "497/A", "424B3",
}
SEC_HOSTS = {"www.sec.gov", "sec.gov"}
ARCHIVE_HOSTS = {"web.archive.org", "eotarchive.s3.amazonaws.com", "data.commoncrawl.org"}
MAX_PRIMARY = 64 * 1024 * 1024
MAX_SUBMISSION = 160 * 1024 * 1024
MAX_QUARANTINE = 2 * 1024 * 1024
SECONDS_PER_REQUEST = 0.34
ARCHIVE_UA = "FundTermsReview/1.0 (lawful public-source acquisition)"
DENIAL_MARKERS = (
    b"undeclared automated tool",
    b"request rate threshold exceeded",
    b"<title>access denied",
    b"access denied</title>",
    b"your request has been blocked",
    b"you have been blocked",
    b"security check",
)

_SEC_CONTACT = None
_SEC_READY = False
_RATE_LOCK = threading.Lock()
_NEXT_REQUEST = 0.0
_ENDPOINTS = collections.defaultdict(lambda: {
    "requests": 0, "ok": 0, "denied": 0, "retry": 0,
    "errors": 0, "last_status": None, "last_retry_after": None,
})
_DENIED_HOSTS = set()
_CONSECUTIVE_403 = collections.defaultdict(int)


class FetchFailure(Exception):
    def __init__(self, reason, *, status=None, body=b"", host=None):
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.body = body
        self.host = host


class Denied(FetchFailure):
    pass


class EndpointDenied(Denied):
    pass


class SecRedirect(HTTPRedirectHandler):
    """Never let the authorized SEC User-Agent follow a redirect off SEC domains."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        old = urlsplit(req.full_url).hostname
        new = urlsplit(newurl).hostname
        parts = urlsplit(newurl)
        if new != old or parts.scheme != "https" or parts.port not in (None, 443) or parts.username or parts.password:
            raise HTTPError(newurl, code, "redirect left official SEC domain", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = build_opener(SecRedirect())


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        try:
            dfd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def save_json(path: Path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha1_base32(data: bytes) -> str:
    return base64.b32encode(hashlib.sha1(data).digest()).decode()


def safe_reason(exc) -> str:
    text = str(exc)
    if _SEC_CONTACT:
        text = text.replace(_SEC_CONTACT, "<contact>")
    text = re.sub(r"https?://\S+", "<url>", text)
    text = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "<contact>", text)
    return text[:320]


def load_json(path: Path):
    return json.loads(path.read_bytes())


def find_source_root(batch_root: Path) -> Path:
    for root in (batch_root, SOURCE_ROOT, FALLBACK_SOURCE_ROOT):
        if (root / "us/filings/manifest.json").is_file():
            return root
    raise SystemExit("missing us/filings/manifest.json in the batch, beside the script, or in the current directory")


class FundTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag == "td" and self.row is not None:
            self.cell = []

    def handle_data(self, text):
        if self.cell is not None:
            self.cell.append(text)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            if self.row is not None:
                self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def read_tracker(path: Path):
    parser = FundTable()
    parser.feed(path.read_text())
    funds = {}
    for row in parser.rows:
        if len(row) < 5 or row[2] != "Interval" or not re.fullmatch(r"[0-9,]+", row[0]):
            continue
        cik = row[0].replace(",", "").zfill(10)
        funds[cik] = {"name": row[1], "category": row[3]}
    if len(funds) < 100:
        raise ValueError("active interval-fund table is unexpectedly small")
    return funds


def normalize_candidate(raw, funds):
    if not isinstance(raw, dict):
        return None
    cik = str(raw.get("cik", "")).strip()
    accession = str(raw.get("accessionNumber", "")).strip()
    form = str(raw.get("form", "")).strip()
    filed = str(raw.get("filingDate", "")).strip()
    primary = str(raw.get("primaryDocument", "")).strip()
    if not cik.isdigit() or cik.zfill(10) not in funds:
        return None
    cik = cik.zfill(10)
    if form not in ACCEPTED_FORMS:
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", filed) or not DATE_FROM <= filed <= DATE_TO:
        return None
    if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
        return None
    if not primary or "/" in primary or "\\" in primary or primary in (".", ".."):
        return None
    if Path(primary).name != primary:
        return None
    try:
        date.fromisoformat(filed)
    except ValueError:
        return None
    data = dict(raw)
    data.update(
        cik=cik,
        fund_id=cik,
        document_id=accession,
        filed_on=filed,
        form=form,
        primary_document=primary,
        fund_name=funds[cik]["name"],
        category=funds[cik]["category"],
        official_url="https://www.sec.gov/Archives/edgar/data/{}/{}/{}".format(
            int(cik), accession.replace("-", ""), quote(primary, safe="")
        ),
        submission_url="https://www.sec.gov/Archives/edgar/data/{}/{}/{}.txt".format(
            int(cik), accession.replace("-", ""), accession
        ),
    )
    return data


def load_candidates(source_root: Path, funds):
    data = load_json(source_root / "sources/us-discovery-with-424b3.json")
    by_accession = {}
    conflicts = 0
    for raw in data.get("filings", []):
        row = normalize_candidate(raw, funds)
        if not row:
            continue
        previous = by_accession.get(row["document_id"])
        if previous and (previous["cik"], previous["form"]) != (row["cik"], row["form"]):
            # One filing can be shared by co-registrants.  Keep a stable single owner,
            # preferring First Trust when it is one of the co-registrants.
            conflicts += 1
            if previous["cik"] != FIRST_TRUST and (
                row["cik"] == FIRST_TRUST or (row["cik"], row["form"]) < (previous["cik"], previous["form"])
            ):
                by_accession[row["document_id"]] = row
            continue
        by_accession[row["document_id"]] = row
    return list(by_accession.values()), conflicts


def read_baseline(path: Path, funds):
    data = load_json(path)
    docs = data.get("documents", [])
    accessions = {d["accessionNumber"] for d in docs if d.get("accessionNumber")}
    hashes = {d["sha256"] for d in docs if d.get("sha256")}
    categories = collections.Counter(
        funds.get(str(d.get("cik", "")).zfill(10), {}).get("category", "Unknown") for d in docs
    )
    return data, accessions, hashes, categories


def read_capture_maps(source_root: Path, candidates):
    ia = load_json(source_root / "us/filings/captures.json")
    wanted = {}
    for row in candidates:
        for kind, key in (("primary", "official_url"), ("submission", "submission_url")):
            wanted[sec_path(row[key])] = (row["document_id"], kind)
    for path in sorted((source_root / "sources/wayback").glob("*.json")):
        for capture in load_json(path)[1:]:
            if not isinstance(capture, list) or len(capture) != 3:
                continue
            match = wanted.get(sec_path(capture[0]))
            if match:
                accession, kind = match
                ia.setdefault(accession, {}).setdefault(kind, capture)
    eot = load_json(source_root / "us/eot/captures.json") if (source_root / "us/eot/captures.json").is_file() else {}
    cc_path = source_root / "us/commoncrawl/captures.json"
    cc = load_json(cc_path) if cc_path.is_file() else {}
    return ia, eot, cc


def extension(row):
    suffix = Path(row["primary_document"]).suffix.lower().lstrip(".")
    return suffix or "bin"


def sec_path(url):
    parts = urlsplit(url)
    if parts.hostname not in SEC_HOSTS:
        return ""
    return unquote(parts.path) if parts.scheme == "https" and not parts.query and not parts.fragment and not parts.username and not parts.password and parts.port in (None, 443) else ""


def looks_denied(data: bytes):
    prefix = data[:20000].lower()
    return any(marker in prefix for marker in DENIAL_MARKERS)


def rate_gate():
    global _NEXT_REQUEST
    with _RATE_LOCK:
        now = time.monotonic()
        wait = max(0.0, _NEXT_REQUEST - now)
        _NEXT_REQUEST = max(now, _NEXT_REQUEST) + SECONDS_PER_REQUEST
    if wait:
        time.sleep(wait)


def retry_delay(headers, attempt, status):
    delay = float(3 * (attempt + 1))
    value = headers.get("Retry-After", "") if headers else ""
    if value:
        try:
            delay = max(delay, float(value))
        except (TypeError, ValueError):
            try:
                delay = max(delay, parsedate_to_datetime(value).timestamp() - time.time())
            except (TypeError, ValueError, OverflowError):
                pass
    if status == 429:
        delay = max(delay, float(60 * (attempt + 1)))
    return max(0.0, delay)


def request_bytes(url, limit, *, sec=False, extra_headers=None, timeout=45, expect_status=None):
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.scheme != "https" or host not in (SEC_HOSTS if sec else ARCHIVE_HOSTS) or parts.username or parts.password or parts.port not in (None, 443):
        raise FetchFailure("unsupported source URL", host=host)
    if host in _DENIED_HOSTS:
        raise EndpointDenied("endpoint denied after sustained HTTP 403", host=host)
    if sec and not _SEC_READY:
        raise FetchFailure("SEC contact is not configured", host=host)
    headers = {
        "User-Agent": _SEC_CONTACT if sec else ARCHIVE_UA,
        "Accept-Encoding": "gzip" if sec else "identity",
        "Accept": "text/html,text/plain,application/octet-stream,*/*",
    }
    for key, value in (extra_headers or {}).items():
        if key.lower() not in ("user-agent", "cookie", "authorization"):
            headers[key] = value
    last_failure = None
    for attempt in range(3):
        if host in _DENIED_HOSTS:
            raise EndpointDenied("endpoint denied after sustained HTTP 403", host=host)
        rate_gate()
        _ENDPOINTS[host]["requests"] += 1
        try:
            request = Request(url, headers=headers)
            with _OPENER.open(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                _ENDPOINTS[host]["last_status"] = status
                if expect_status is not None and status != expect_status:
                    raise FetchFailure("unexpected HTTP status", status=status, host=host)
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise FetchFailure("response larger than configured maximum", status=status, host=host)
                if response.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                if len(raw) > limit:
                    raise FetchFailure("decompressed response larger than configured maximum", host=host)
                final = response.geturl()
                if urlsplit(final).scheme != "https" or urlsplit(final).hostname != host:
                    raise FetchFailure("redirect left the allowed endpoint", host=host)
                _ENDPOINTS[host]["ok"] += 1
                _ENDPOINTS[host]["last_status"] = status
                _CONSECUTIVE_403[host] = 0
                return raw, final, dict(response.headers)
        except HTTPError as exc:
            status = exc.code
            _ENDPOINTS[host]["last_status"] = status
            body = b""
            try:
                body = exc.read(min(MAX_QUARANTINE, limit + 1))
            except Exception:
                pass
            finally:
                exc.close()
            if status == 403:
                _ENDPOINTS[host]["denied"] += 1
                _CONSECUTIVE_403[host] += 1
                if _CONSECUTIVE_403[host] >= 1:
                    _DENIED_HOSTS.add(host)
                raise Denied("HTTP 403 access denied", status=status, body=body, host=host)
            if status in (401, 451, 429):
                _DENIED_HOSTS.add(host)
                _ENDPOINTS[host]["denied"] += 1
                raise Denied(f"HTTP {status} access denied", status=status, body=body, host=host)
            if status in (429, 500, 502, 503, 504):
                _ENDPOINTS[host]["retry"] += 1
                delay = retry_delay(exc.headers, attempt, status)
                _ENDPOINTS[host]["last_retry_after"] = round(delay, 3)
                last_failure = FetchFailure(f"HTTP {status}", status=status, body=body, host=host)
                if attempt == 2:
                    raise last_failure
                time.sleep(delay)
                continue
            _ENDPOINTS[host]["errors"] += 1
            raise FetchFailure(f"HTTP {status}", status=status, body=body, host=host)
        except (URLError, OSError, EOFError) as exc:
            _ENDPOINTS[host]["errors"] += 1
            reason = type(getattr(exc, "reason", exc)).__name__
            last_failure = FetchFailure(f"network error ({reason})", host=host)
            if isinstance(getattr(exc, "reason", None), ConnectionRefusedError):
                raise last_failure
            if attempt == 2:
                raise last_failure
            time.sleep(3 * (attempt + 1))
    raise last_failure or FetchFailure("unreachable source", host=host)


def validate_primary(row, data, host):
    if not data:
        raise FetchFailure("empty document", host=host)
    if looks_denied(data):
        _DENIED_HOSTS.add(host)
        raise Denied("access-denied page", body=data, host=host)
    suffix = extension(row)
    if suffix in ("html", "htm"):
        prefix = data.lstrip()[:4096].lower()
        if not any(tag in prefix for tag in (b"<html", b"<!doctype html", b"<document", b"<head", b"<body")):
            raise FetchFailure("expected filing HTML", host=host)
        if b"</html>" not in data[-16000:].lower():
            raise FetchFailure("incomplete HTML document", host=host)
    elif suffix == "txt":
        head = data.lstrip()[:120].upper()
        if head.startswith(b"<SEC-DOCUMENT"):
            return unpack_submission(row, data, host)
        if len(data.strip()) < 80:
            raise FetchFailure("suspiciously short text document", host=host)
    elif len(data) < 80:
        raise FetchFailure("suspiciously short document", host=host)
    return data


def unpack_submission(row, data, host):
    if len(data) > MAX_SUBMISSION:
        raise FetchFailure("submission exceeds configured maximum", host=host)
    if looks_denied(data):
        _DENIED_HOSTS.add(host)
        raise Denied("access-denied page", body=data, host=host)
    if b"</SEC-DOCUMENT>" not in data[-2000:].upper():
        raise FetchFailure("incomplete SEC submission", host=host)
    if row["document_id"].lower().encode() not in data[:20000].lower():
        raise FetchFailure("submission accession mismatch", host=host)
    expected_name = row["primary_document"].lower().encode()
    expected_form = row["form"].upper().encode()
    for match in re.finditer(br"<DOCUMENT>(.*?)</DOCUMENT>", data, re.S | re.I):
        header, marker, body = match.group(1).partition(b"<TEXT>")
        if not marker:
            continue
        filename = re.search(br"(?im)^<FILENAME>\s*([^\r\n<]+)", header)
        form = re.search(br"(?im)^<TYPE>\s*([^\r\n<]+)", header)
        accession = re.search(br"(?im)^<ACCESSION-NUMBER>\s*([^\r\n<]+)", header)
        if not filename or not form:
            continue
        if filename.group(1).strip().lower() != expected_name:
            continue
        if form.group(1).strip().upper() != expected_form:
            continue
        if accession and accession.group(1).strip().lower() != row["document_id"].lower().encode():
            raise FetchFailure("submission document accession differs", host=host)
        body, closing, _ = body.rpartition(b"</TEXT>")
        if not closing:
            raise FetchFailure("primary document has no SGML end marker", host=host)
        return validate_primary(row, body, host)
    raise FetchFailure("primary filename and form not found in submission", host=host)


def store_blob(batch_root: Path, out: Path, data: bytes):
    checksum = digest(data)
    destination = out / "objects" / checksum
    if not destination.is_file():
        atomic_write(destination, data)
    return checksum, destination


def store_submission(out: Path, data: bytes):
    checksum = digest(data)
    destination = out / "submissions" / checksum
    if not destination.is_file():
        atomic_write(destination, data)
    return checksum, destination


def try_sec(row):
    if not _SEC_READY:
        return None, "SEC skipped: SEC_USER_AGENT is not configured", None
    if any(host in _DENIED_HOSTS for host in SEC_HOSTS):
        return None, "SEC skipped: endpoint denied", None
    reasons = []
    try:
        data, final, _ = request_bytes(row["official_url"], MAX_PRIMARY, sec=True)
        body = validate_primary(row, data, "www.sec.gov")
        evidence = {
            "source": "SEC EDGAR", "source_archive": "SEC EDGAR",
            "source_form": "primary document", "retrieved_from": final,
        }
        return (body, evidence, None), None, None
    except Denied as exc:
        reasons.append(safe_reason(exc))
        return None, "; ".join(reasons), exc
    except FetchFailure as exc:
        reasons.append(safe_reason(exc))
    try:
        data, final, _ = request_bytes(row["submission_url"], MAX_SUBMISSION, sec=True)
        body = unpack_submission(row, data, "www.sec.gov")
        evidence = {
            "source": "SEC EDGAR", "source_archive": "SEC EDGAR",
            "source_form": "primary document inside complete SEC submission",
            "retrieved_from": final,
        }
        return (body, evidence, data), None, None
    except Denied as exc:
        reasons.append(safe_reason(exc))
        return None, "; ".join(reasons), exc
    except FetchFailure as exc:
        reasons.append(safe_reason(exc))
    return None, "; ".join(reasons), None


def try_internet_archive(row, captures):
    reasons = []
    for kind in ("primary", "submission"):
        capture = captures.get(kind)
        if not capture:
            continue
        try:
            capture_url, timestamp, sha1 = capture
        except (TypeError, ValueError):
            reasons.append("invalid Internet Archive metadata")
            continue
        if not re.fullmatch(r"\d{14}", str(timestamp)) or not re.fullmatch(r"[A-Z2-7]{32}", str(sha1)):
            reasons.append("invalid Internet Archive metadata")
            continue
        expected = row["official_url"] if kind == "primary" else row["submission_url"]
        if not sec_path(capture_url) or sec_path(capture_url) != sec_path(expected):
            reasons.append("Internet Archive capture URL differs from canonical accession")
            continue
        replay = "https://web.archive.org/web/%sid_/%s" % (timestamp, capture_url)
        try:
            data, final, _ = request_bytes(replay, MAX_SUBMISSION if kind == "submission" else MAX_PRIMARY, timeout=75)
            if final != replay:
                raise FetchFailure("Internet Archive replay URL changed", host="web.archive.org")
            if sha1_base32(data) != sha1:
                raise FetchFailure("Internet Archive payload digest mismatch", host="web.archive.org")
            if kind == "primary":
                body = validate_primary(row, data, "web.archive.org")
                submission = None
            else:
                body = unpack_submission(row, data, "web.archive.org")
                submission = data
            evidence = {
                "source": "Internet Archive", "source_archive": "Internet Archive",
                "source_form": "primary document" if kind == "primary" else "primary document inside complete SEC submission",
                "retrieved_from": final, "capture_url": capture_url,
                "capture_timestamp": timestamp, "capture_sha1_base32": sha1,
            }
            return (body, evidence, submission), None, None
        except Denied as exc:
            reasons.append(safe_reason(exc))
            return None, "; ".join(reasons), exc
        except FetchFailure as exc:
            reasons.append(safe_reason(exc))
    return None, "; ".join(reasons), None


def try_warc_source(row, options, source_name, origin, prefix):
    reasons = []
    if not options:
        return None, ""
    def option_key(item):
        capture = item[1] if len(item) > 1 else {}
        return (item[0] != "primary", str(capture.get("timestamp", "")) if isinstance(capture, dict) else "")

    for kind, capture in sorted(options, key=option_key):
        if kind not in ("primary", "submission") or not isinstance(capture, dict):
            continue
        capture_url = str(capture.get("url", ""))
        expected = row["official_url"] if kind == "primary" else row["submission_url"]
        if not sec_path(capture_url) or sec_path(capture_url) != sec_path(expected):
            reasons.append(f"{source_name} capture URL differs from canonical accession")
            continue
        if str(capture.get("status")) != "200" or not re.fullmatch(r"[A-Z2-7]{32}", str(capture.get("digest", ""))):
            reasons.append(f"invalid {source_name} capture metadata")
            continue
        filename = str(capture.get("filename", "")).lstrip("/")
        if not filename.startswith(prefix) or ".." in filename.split("/"):
            reasons.append(f"invalid {source_name} WARC object path")
            continue
        try:
            offset = int(capture["offset"])
            length = int(capture["length"])
        except (KeyError, TypeError, ValueError):
            reasons.append(f"invalid {source_name} byte range")
            continue
        if not 0 < length < MAX_SUBMISSION:
            reasons.append(f"{source_name} WARC member is too large")
            continue
        try:
            member, final, response_headers = request_bytes(
                origin + filename, length,
                extra_headers={"Range": f"bytes={offset}-{offset + length - 1}"},
                timeout=65, expect_status=206,
            )
            if final != origin + filename:
                raise FetchFailure("WARC object URL changed", host=urlsplit(origin).hostname)
            if len(member) != length:
                raise FetchFailure(f"{source_name} WARC range byte count mismatch", host=urlsplit(origin).hostname)
            expected_range = f"bytes {offset}-{offset + length - 1}/"
            if not response_headers.get("Content-Range", "").startswith(expected_range):
                raise FetchFailure(f"{source_name} WARC Content-Range mismatch", host=urlsplit(origin).hostname)
            warc = gzip.decompress(member)
            head, separator, rest = warc.partition(b"\r\n\r\n")
            if not separator or b"warc-type: response" not in head.lower() or b"warc-truncated:" in head.lower():
                raise FetchFailure(f"incomplete or nonresponse {source_name} WARC member", host=urlsplit(origin).hostname)
            target = re.search(br"(?im)^WARC-Target-URI:\s*([^\r\n]+)", head)
            if not target or not sec_path(target.group(1).decode().strip()) or sec_path(target.group(1).decode().strip()) != sec_path(capture_url):
                raise FetchFailure(f"{source_name} WARC target differs", host=urlsplit(origin).hostname)
            length_field = re.search(br"(?im)^Content-Length:\s*(\d+)", head)
            if not length_field:
                raise FetchFailure(f"{source_name} WARC has no content length", host=urlsplit(origin).hostname)
            http_message = rest[:int(length_field.group(1))]
            response_head, separator, body = http_message.partition(b"\r\n\r\n")
            if not separator or b" 200 " not in response_head[:120]:
                raise FetchFailure(f"{source_name} WARC is not a 200 response", host=urlsplit(origin).hostname)
            if sha1_base32(body) != capture["digest"]:
                raise FetchFailure(f"{source_name} WARC payload digest mismatch", host=urlsplit(origin).hostname)
            if kind == "primary":
                body = validate_primary(row, body, urlsplit(origin).hostname)
                submission = None
            else:
                body = unpack_submission(row, body, urlsplit(origin).hostname)
                submission = http_message.partition(b"\r\n\r\n")[2]
            evidence = {
                "source": source_name, "source_archive": source_name,
                "source_form": "primary document" if kind == "primary" else "primary document inside complete SEC submission",
                "retrieved_from": final, "capture_url": capture_url,
                "capture_timestamp": str(capture.get("timestamp", "")),
                "capture_sha1_base32": capture["digest"],
                "warc": {"filename": filename, "offset": offset, "length": length},
            }
            return (body, evidence, submission), None
        except Denied as exc:
            return None, safe_reason(exc), exc
        except (FetchFailure, OSError, EOFError) as exc:
            reasons.append(safe_reason(exc))
    return None, "; ".join(reasons)


def fund_rank(cik):
    return hashlib.sha256((ROTATION_SALT + cik).encode()).hexdigest()


def fill_rotation(rows, funds):
    grouped = {category: collections.defaultdict(list) for category in FILL_CATEGORIES}
    for row in rows:
        category = funds[row["cik"]]["category"]
        if category in grouped:
            grouped[category][row["cik"]].append(row)
    for category in FILL_CATEGORIES:
        for bucket in grouped[category].values():
            bucket.sort(key=lambda row: (row["filed_on"], row["document_id"]), reverse=True)
    positions = {category: 0 for category in FILL_CATEGORIES}
    while True:
        emitted = False
        for category in FILL_CATEGORIES:
            funds_in_order = sorted(grouped[category], key=fund_rank)
            for cik in funds_in_order:
                position = positions[category]
                bucket = grouped[category][cik]
                if position < len(bucket):
                    emitted = True
                    yield bucket[position]
            positions[category] += 1
        if not emitted:
            break


def checkpoint(out: Path, batch_root: Path, docs, baseline, state, selection, target, status):
    ordered = sorted(docs.values(), key=lambda row: (row["category"], row["fund_id"], row["filed_on"], row["document_id"]))
    category_counts = collections.Counter(row["category"] for row in ordered)
    source_counts = collections.Counter(row.get("source_archive", row.get("source_provenance", {}).get("source", "Unknown")) for row in ordered)
    format_counts = collections.Counter(row["format"] for row in ordered)
    ft_additions = [row for row in ordered if row["fund_id"] == FIRST_TRUST]
    ft_pre_existing = selection["first_trust_pre_existing_baseline"]
    ft_verified_total = ft_pre_existing + len(ft_additions)
    ft_shortfall = max(0, selection["first_trust_eligible_accessions"] - ft_verified_total)
    fill_counts = collections.Counter(row["category"] for row in ordered if row["category"] in FILL_CATEGORIES)
    addition_accessions = {row["document_id"] for row in ordered}
    addition_hashes = {row["sha256"] for row in ordered}
    counts = {
        "baseline_documents": selection["baseline_documents"],
        "baseline_unique_accessions": selection["baseline_unique_accessions"],
        "baseline_categories": selection["baseline_categories"],
        "addition_documents": len(ordered),
        "addition_unique_accessions": len(addition_accessions),
        "addition_unique_sha256": len(addition_hashes),
        "baseline_plus_additions_unique_accessions": len(baseline["accessions"] | addition_accessions),
        "by_category": dict(sorted(category_counts.items())),
        "by_source": dict(sorted(source_counts.items())),
        "by_format": dict(sorted(format_counts.items())),
        "first_trust": {
            "eligible_accessions": selection["first_trust_eligible_accessions"],
            "pre_existing_baseline": ft_pre_existing,
            "additions": len(ft_additions),
            "verified_total": ft_verified_total,
            "shortfall": ft_shortfall,
        },
        "deficient_fill": {category: fill_counts.get(category, 0) for category in FILL_CATEGORIES},
    }
    manifest = {
        "version": 1,
        "status": status,
        "target": target,
        "batch_date": datetime.now(timezone.utc).date().isoformat(),
        "source_note": "Additional verified U.S. SEC originals for the active interval-fund cohort; not a release.",
        "selection": selection,
        "counts": counts,
        "shortfall": {c: max(0, min(target, baseline["categories"].get("Fund of Hedge Funds", 0) + category_counts.get("Fund of Hedge Funds", 0)) - baseline["categories"].get(c, 0) - category_counts.get(c, 0)) for c in FILL_CATEGORIES},
        "documents": ordered,
    }
    save_json(out / "manifest.json", manifest)
    state["status"] = status
    state["updated_on"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state["endpoints"] = {host: dict(values) for host, values in sorted(_ENDPOINTS.items())}
    state["denied_hosts"] = sorted(_DENIED_HOSTS)
    state["counts"] = counts
    state["target"] = target
    state["target_shortfall"] = manifest["shortfall"]
    state["first_trust_verified_accessions"] = sorted(
        set(selection.get("first_trust_pre_existing_accessions", []))
        | {row["document_id"] for row in ft_additions}
    )
    save_json(out / "state.json", state)


def quarantine_page(out: Path, batch_root: Path, state, row, exc):
    if not getattr(exc, "body", b""):
        return
    body = exc.body[:MAX_QUARANTINE]
    checksum = digest(body)
    key = (row["document_id"], exc.host or "unknown", checksum)
    for entry in state.get("quarantine", []):
        if (entry.get("document_id"), entry.get("source_host"), entry.get("sha256")) == key:
            return
    host = re.sub(r"[^A-Za-z0-9.-]", "_", exc.host or "unknown")
    path = out / "quarantine" / f"{row['document_id']}-{host}-{checksum[:16]}.denied"
    if not path.is_file():
        atomic_write(path, body)
    entry = {
        "document_id": row["document_id"],
        "source_host": exc.host or "unknown",
        "reason": safe_reason(exc),
        "sha256": checksum,
        "bytes": len(body),
        "local_path": path.relative_to(batch_root).as_posix(),
    }
    state.setdefault("quarantine", []).append(entry)


def verify_existing(out: Path, batch_root: Path, state):
    path = out / "manifest.json"
    if not path.is_file():
        return {}, set(), set()
    data = load_json(path)
    docs = {}
    for row in data.get("documents", []):
        try:
            local = (batch_root / row["local_path"]).resolve()
            local.relative_to(out.resolve())
            if not local.is_file():
                raise ValueError("missing")
            if digest(local.read_bytes()) != row["sha256"]:
                raise ValueError("hash mismatch")
            docs[row["document_id"]] = row
        except (KeyError, OSError, ValueError):
            state.setdefault("damaged_resume_records", []).append(row.get("document_id", "unknown"))
    return docs, {row["document_id"] for row in docs.values()}, {row["sha256"] for row in docs.values()}


def build_selection(source_root, funds, baseline, candidates, target):
    first_trust = sorted((row for row in candidates if row["cik"] == FIRST_TRUST),
                         key=lambda row: (row["filed_on"], row["document_id"]))
    ft_accessions = {row["document_id"] for row in first_trust}
    pre_existing = sorted(ft_accessions & baseline["accessions"])
    fill_pool = collections.Counter(
        row["category"] for row in candidates
        if row["cik"] != FIRST_TRUST
        and row["document_id"] not in baseline["accessions"] and row["category"] in FILL_CATEGORIES
    )
    selection = {
        "date_window": {"from": DATE_FROM, "to": DATE_TO},
        "accepted_forms": sorted(ACCEPTED_FORMS),
        "tracker_funds": len(funds),
        "baseline_manifest": "us/filings/manifest.json",
        "baseline_documents": len(baseline["documents"]),
        "baseline_unique_accessions": len(baseline["accessions"]),
        "baseline_categories": dict(sorted(baseline["categories"].items())),
        "first_trust_fund_id": FIRST_TRUST,
        "first_trust_name": funds[FIRST_TRUST]["name"],
        "first_trust_eligible_accessions": len(first_trust),
        "first_trust_pre_existing_baseline": len(pre_existing),
        "first_trust_pre_existing_accessions": pre_existing,
        "fill_categories": list(FILL_CATEGORIES),
        "fill_pool_accessions": dict(sorted(fill_pool.items())),
        "rotation": "SHA-256 of a fixed salt plus fund_id; one accession per fund per round; Other then Equity.",
        "target_cap": target,
    }
    return selection, first_trust, pre_existing


def main(argv=None):
    global _SEC_CONTACT, _SEC_READY
    parser = argparse.ArgumentParser(
        description="Add verified First Trust and deficient Other/Equity SEC filings to a batch."
    )
    parser.add_argument("--batch", required=True, type=Path,
                        help="batch directory; additions go under balanced/us-extra")
    parser.add_argument("--target", type=int, default=21,
                        help="maximum documents per strategy including baseline (default: 21)")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate local schemas and print the plan without writing or fetching")
    args = parser.parse_args(argv)
    if args.target < 0:
        parser.error("--target must be zero or greater")

    contact = os.environ.get("SEC_USER_AGENT", "").strip()
    if contact and "\n" not in contact and "\r" not in contact and re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", contact):
        _SEC_CONTACT = contact
        _SEC_READY = True
    elif contact:
        print("SEC access skipped: SEC_USER_AGENT is not a valid organizational contact", file=sys.stderr)

    batch_root = args.batch.expanduser().resolve()
    source_root = find_source_root(batch_root)
    funds = read_tracker(source_root / "sources/us-funds.html")
    candidates, discovery_conflicts = load_candidates(source_root, funds)
    baseline_data, baseline_accessions, baseline_hashes, baseline_categories = read_baseline(
        source_root / "us/filings/manifest.json", funds
    )
    baseline = {
        "documents": baseline_data.get("documents", []),
        "accessions": baseline_accessions,
        "hashes": baseline_hashes,
        "categories": baseline_categories,
    }
    ia_captures, eot_captures, cc_captures = read_capture_maps(source_root, candidates)
    selection, first_trust, pre_existing = build_selection(
        source_root, funds, baseline, candidates, args.target
    )

    out = batch_root / "balanced" / "us-extra"
    state_path = out / "state.json"

    existing_docs, existing_accessions, existing_hashes = ({}, set(), set())
    state = {"version": 1, "quarantine": [], "attempts": {}, "errors": {}, "damaged_resume_records": []}
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        if state_path.is_file():
            previous = load_json(state_path)
            state.update({key: previous.get(key, value) for key, value in state.items()})
            state["errors"] = previous.get("errors", {})
            state["attempts"] = previous.get("attempts", {})
        existing_docs, existing_accessions, existing_hashes = verify_existing(out, batch_root, state)
        candidate_index = {row["document_id"]: row for row in candidates}
        valid_docs, seen_hashes = {}, set(baseline["hashes"])
        for accession, record in existing_docs.items():
            candidate = candidate_index.get(accession)
            if (not candidate or accession in baseline["accessions"] or record.get("sha256") in seen_hashes
                    or any(record.get(k) != candidate.get(k) for k in ("category", "fund_id", "official_url", "form"))):
                state.setdefault("damaged_resume_records", []).append(accession)
                continue
            valid_docs[accession] = record
            seen_hashes.add(record["sha256"])
            state["errors"].pop(accession, None)
        existing_docs = valid_docs
        existing_accessions = set(valid_docs)
        existing_hashes = {row["sha256"] for row in valid_docs.values()}

    baseline_fill = collections.Counter(
        row["category"] for row in candidates
        if row["cik"] != FIRST_TRUST
        and row["document_id"] not in baseline["accessions"] and row["category"] in FILL_CATEGORIES
    )
    first_trust_todo = [
        row for row in first_trust
        if row["document_id"] not in baseline["accessions"] and row["document_id"] not in existing_accessions
    ]
    fill_rows = [
        row for row in candidates
        if row["cik"] != FIRST_TRUST and row["document_id"] not in baseline["accessions"]
        and row["document_id"] not in existing_accessions and row["category"] in FILL_CATEGORIES
    ]
    selection["first_trust_already_in_additions"] = len(
        [row for row in first_trust if row["document_id"] in existing_accessions]
    )
    selection["first_trust_pending"] = len(first_trust_todo)
    selection["discovery_duplicate_accessions"] = discovery_conflicts
    selection["fill_pool_accessions"] = dict(sorted(collections.Counter(
        row["category"] for row in fill_rows if row["category"] in FILL_CATEGORIES
    ).items()))

    if args.dry_run:
        print("PLAN target=%d baseline=%d tracker_funds=%d candidates=%d" % (
            args.target, len(baseline["documents"]), len(funds), len(candidates)))
        print("FIRST TRUST eligible=%d pre_existing_baseline=%d already_added=%d pending=%d" % (
            len(first_trust), len(pre_existing), selection["first_trust_already_in_additions"], len(first_trust_todo)))
        print("FILL Other=%d Equity=%d pool_remaining_after_additions=%d" % (
            baseline_fill.get("Other", 0), baseline_fill.get("Equity", 0), len(fill_rows)))
        print("SEC contact: %s" % ("configured" if _SEC_READY else "not configured"))
        return 0

    docs = dict(existing_docs)
    existing_hashes = set(existing_hashes) | baseline["hashes"]

    def record_denial(row, exc):
        if isinstance(exc, Denied):
            quarantine_page(out, batch_root, state, row, exc)

    def acquire(row):
        # Canonical SEC first when the operator supplied an authorized contact.
        result, reason, denied = try_sec(row)
        if denied:
            record_denial(row, denied)
        if result:
            return result, None
        reasons = [reason] if reason else []
        result, reason, denied = try_internet_archive(row, ia_captures.get(row["document_id"], {}))
        if denied:
            record_denial(row, denied)
        if result:
            return result, None
        if reason:
            reasons.append(reason)
        for source_name, options, origin, prefix in (
            ("End of Term Web Archive", eot_captures.get(row["document_id"], []),
             "https://eotarchive.s3.amazonaws.com/", "crawl-data/EOT-"),
            ("Common Crawl", cc_captures.get(row["document_id"], []),
             "https://data.commoncrawl.org/", "crawl-data/CC-MAIN-"),
        ):
            result, reason, *extra = try_warc_source(row, options, source_name, origin, prefix)
            if result:
                return result, None
            if reason:
                reasons.append(reason)
            if extra and isinstance(extra[0], Denied):
                record_denial(row, extra[0])
        return None, "; ".join(dict.fromkeys(reasons)) or "no verified public capture"

    attempts_limit = args.target + len(first_trust_todo) + len(fill_rows) + 4
    attempted = 0
    try:
        queue = list(first_trust_todo) + list(fill_rotation(fill_rows, funds))
        for row in queue:
            if row["cik"] != FIRST_TRUST:
                counts_now = collections.Counter(d["category"] for d in docs.values())
                quota = min(args.target, baseline["categories"].get("Fund of Hedge Funds", 0) + counts_now["Fund of Hedge Funds"])
                if baseline["categories"].get(row["category"], 0) + counts_now[row["category"]] >= quota:
                    continue
            if attempted >= attempts_limit:
                break
            attempted += 1
            attempts = state.setdefault("attempts", {}).setdefault(row["document_id"], {"count": 0})
            attempts["count"] = int(attempts.get("count", 0)) + 1
            try:
                result, reason = acquire(row)
                if not result:
                    state["errors"][row["document_id"]] = reason or "no verified source"
                    checkpoint(out, batch_root, docs, baseline, state, selection, args.target, "running")
                    print("MISS %s %s" % (row["document_id"], row["form"]), flush=True)
                    continue
                body, evidence, submission = result
                checksum, destination = store_blob(batch_root, out, body)
                if checksum in existing_hashes and row["document_id"] not in {d["document_id"] for d in docs.values()}:
                    state.setdefault("duplicates", {})[row["document_id"]] = "identical bytes already archived"
                    state["errors"][row["document_id"]] = "identical bytes already archived"
                    checkpoint(out, batch_root, docs, baseline, state, selection, args.target, "running")
                    print("DUPLICATE %s" % row["document_id"], flush=True)
                    continue
                submission_fields = {}
                if submission is not None:
                    submission_sha, submission_path = store_submission(out, submission)
                    submission_fields = {
                        "submission_sha256": submission_sha,
                        "submission_local_path": submission_path.relative_to(batch_root).as_posix(),
                        "submission_bytes": len(submission),
                    }
                provenance = dict(evidence)
                provenance["retrieved_on"] = datetime.now(timezone.utc).date().isoformat()
                record = {
                    "category": row["category"],
                    "fund_id": row["cik"],
                    "document_id": row["document_id"],
                    "sha256": checksum,
                    "local_path": destination.relative_to(batch_root).as_posix(),
                    "official_url": row["official_url"],
                    "filed_on": row["filed_on"],
                    "format": extension(row),
                    "source_provenance": provenance,
                    "source_archive": provenance.get("source_archive", "SEC EDGAR"),
                    "source_form": provenance.get("source_form", "primary document"),
                    "cik": row["cik"],
                    "accessionNumber": row["document_id"],
                    "filingDate": row["filed_on"],
                    "form": row["form"],
                    "primaryDocument": row["primary_document"],
                    "name": row["fund_name"],
                    "bytes": len(body),
                    **submission_fields,
                }
                if submission is not None:
                    record["source_provenance"]["submission_sha256"] = submission_fields["submission_sha256"]
                docs[row["document_id"]] = record
                existing_hashes.add(checksum)
                state["errors"].pop(row["document_id"], None)
                checkpoint(out, batch_root, docs, baseline, state, selection, args.target, "running")
                print("OK %s %s %s" % (row["document_id"], row["form"], record["source_archive"]), flush=True)
            except Denied as exc:
                record_denial(row, exc)
                state["errors"][row["document_id"]] = safe_reason(exc)
                checkpoint(out, batch_root, docs, baseline, state, selection, args.target, "running")
                print("DENIED %s" % row["document_id"], flush=True)
            except (FetchFailure, OSError, ValueError, KeyError) as exc:
                state["errors"][row["document_id"]] = safe_reason(exc)
                checkpoint(out, batch_root, docs, baseline, state, selection, args.target, "running")
                print("ERROR %s %s" % (row["document_id"], type(exc).__name__), flush=True)
    except KeyboardInterrupt:
        checkpoint(out, batch_root, docs, baseline, state, selection, args.target, "interrupted")
        print("Interrupted; verified additions checkpointed.", file=sys.stderr)
        return 130

    final_counts = collections.Counter(d["category"] for d in docs.values())
    quota = min(args.target, baseline["categories"].get("Fund of Hedge Funds", 0) + final_counts["Fund of Hedge Funds"])
    status = "target met" if quota == args.target and all(baseline["categories"].get(c, 0) + final_counts[c] >= quota for c in FILL_CATEGORIES) else "partial"
    checkpoint(out, batch_root, docs, baseline, state, selection, args.target, status)
    manifest = load_json(out / "manifest.json")
    counts = manifest["counts"]
    print("Confirmed additions: %d unique documents, %d unique sha256" % (
        counts["addition_documents"], counts["addition_unique_sha256"]))
    print("By category: " + ", ".join("%s=%d" % item for item in counts["by_category"].items()))
    print("First Trust: %d/%d eligible verified (%d pre-existing, %d additions, %d shortfall)" % (
        counts["first_trust"]["verified_total"], counts["first_trust"]["eligible_accessions"],
        counts["first_trust"]["pre_existing_baseline"], counts["first_trust"]["additions"],
        counts["first_trust"]["shortfall"]))
    print("Deficient fill: Other=%d Equity=%d; target=%d shortfall=%s" % (
        counts["deficient_fill"]["Other"], counts["deficient_fill"]["Equity"],
        args.target, manifest["shortfall"]))
    endpoint_text = []
    for host in ("www.sec.gov", "web.archive.org", "eotarchive.s3.amazonaws.com", "data.commoncrawl.org"):
        values = _ENDPOINTS.get(host, {"requests": 0, "ok": 0, "denied": 0})
        if host == "www.sec.gov" and not _SEC_READY:
            endpoint_text.append("%s=unconfigured" % host)
        else:
            endpoint_text.append("%s=req%d/ok%d/denied%d" % (
                host, values.get("requests", 0), values.get("ok", 0), values.get("denied", 0)))
    print("Endpoint status: " + " ".join(endpoint_text))
    print("Quarantined access-denied pages: %d" % len(state.get("quarantine", [])))
    print("Manifest: %s" % (out / "manifest.json").relative_to(batch_root).as_posix())
    return 0 if status == "target met" else 1


if __name__ == "__main__":
    raise SystemExit(main())
