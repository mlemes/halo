"""Retrieve regulator originals and checkpoint their versions in a local manifest."""

import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit

HOSTS = {
    "dados.cvm.gov.br", "web.cvm.gov.br", "cvmweb.cvm.gov.br", "conteudo.cvm.gov.br",
    "data.sec.gov", "www.sec.gov", "www.ecfr.gov", "edgar-mirror.sec-api.io",
}
MAX_BYTES = 256 * 1024 * 1024
HASH = re.compile(r"[0-9a-f]{64}")
ERRORS = (OSError, ValueError, HTTPException, EOFError, ET.ParseError)


def checked_url(url):
    parts = urlsplit(url or "")
    if (parts.scheme != "https" or parts.hostname not in HOSTS or parts.username is not None
            or parts.password is not None or parts.port not in (None, 443)):
        raise ValueError(f"unsupported source URL {url!r}")
    return parts


class RegulatorRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        before, after = checked_url(req.full_url).hostname, checked_url(newurl).hostname
        if before != after and not any(before.endswith(root) and after.endswith(root)
                                       for root in (".cvm.gov.br", ".sec.gov")):
            raise ValueError("redirect changed source provider")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate_body(url, data):
    path = urlsplit(url).path.lower()
    prefix = data.lstrip()[:4096].lower()
    if not data or any(s in prefix for s in (b"undeclared automated tool", b"<title>access denied",
                                              b"request rate threshold exceeded")):
        raise ValueError("empty response or access-denied page")
    if path.endswith(".pdf") and b"%PDF-" not in data[:1024]:
        raise ValueError("expected a PDF")
    if path.endswith((".htm", ".html")) and not any(
            tag in prefix for tag in (b"<html", b"<!doctype html", b"<document", b"<head", b"<body")):
        raise ValueError("expected filing HTML")
    if path.endswith(".xml"):
        ET.fromstring(data)
    if path.endswith(".json"):
        json.loads(data)
    if path.endswith(".csv") and b"DT_RECEB" not in data[:4096].partition(b"\n")[0]:
        raise ValueError("missing CVM receipt-date column")


class Downloader:
    def __init__(self, user_agent):
        self.user_agent = user_agent
        self.last_sec_request = 0.0

    def __call__(self, url):
        source = checked_url(url)
        headers = {"Accept-Encoding": "gzip", "User-Agent": "FundTermsReview/1.0"}
        if source.hostname in {"www.sec.gov", "data.sec.gov"}:
            if not self.user_agent or not re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", self.user_agent):
                raise ValueError("SEC access requires an organization and contact email in --user-agent or SEC_USER_AGENT")
            headers["User-Agent"] = self.user_agent
            time.sleep(max(0, 0.2 - (time.monotonic() - self.last_sec_request)))
            self.last_sec_request = time.monotonic()
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
            final = response.geturl()
            checked_url(final)
            data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("source exceeds the 256 MiB per-file limit")
            if response.headers.get("Content-Encoding", "").lower() == "gzip":
                with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                    data = stream.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("decompressed source exceeds 256 MiB")
        return data, final


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(row):
    return tuple(row.get(key) for key in ("jurisdiction", "fund_id", "filed_on", "filing_id",
                                          "document_type", "id_doc", "subclass_id", "attachment_id",
                                          "rule_id", "as_of", "official_url"))


class FilingStore:
    def __init__(self, output, query, downloader, refresh=False):
        self.output = output
        self.path = output / "manifest.json"
        self.query = query
        self.download = downloader
        self.refresh = refresh
        self.manifest = {}

    @contextmanager
    def locked(self):
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / ".collector.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.path.exists():
                self.manifest = json.loads(self.path.read_bytes())
                if self.manifest.get("query") != self.query or self.manifest.get("version") != 1:
                    raise ValueError("this output contains a different collection; use its original query or another --output")
            else:
                self.manifest = {"version": 1, "query": self.query, "documents": [], "indexes": [], "rules": []}
            self.manifest.update(status="running", errors=[])
            self.save()
            try:
                yield self
            except (KeyError, TypeError, ValueError, OSError, KeyboardInterrupt) as exc:
                self.manifest["status"] = "incomplete"
                self.errors(None, str(exc) or "interrupted")
                raise

    def save(self):
        atomic_write(self.path, (json.dumps(self.manifest, ensure_ascii=False, indent=2) + "\n").encode())

    def errors(self, url, reason):
        problem = {"source": url, "reason": str(reason)}
        if problem not in self.manifest["errors"]:
            self.manifest["errors"].append(problem)
        self.save()

    def verify_files(self):
        """An older version may be irreplaceable if a cached blob was damaged."""
        checked = {}
        for group in ("documents", "indexes", "rules"):
            for row in self.manifest[group]:
                sha = row.get("sha256")
                if not sha:
                    continue
                if sha not in checked:
                    path = self.output / "objects" / sha if HASH.fullmatch(sha) else None
                    checked[sha] = bool(path and path.is_file() and digest(path.read_bytes()) == sha)
                if checked[sha]:
                    row["status"] = "downloaded"
                else:
                    row["status"] = "damaged"
                    self.errors(row.get("official_url"), f"archived SHA-256 {sha} is missing or damaged")

    def acquire(self, group, meta, *, url=None, pin=None, validate=None):
        """Keep a record per identity and digest. A failed refresh leaves earlier bytes intact."""
        key = identity(meta)
        rows = self.manifest[group]
        previous = [row for row in rows if identity(row) == key]
        latest = previous[-1] if previous else {}
        origin = meta.get("official_url")
        url = url or origin
        try:
            if meta.get("discovery_issue"):
                raise ValueError(meta["discovery_issue"])
            checked_url(origin)
            checked_url(url)
            if pin is not None and not HASH.fullmatch(pin):
                raise ValueError("invalid pinned SHA-256")
            data = None
            old_hash = latest.get("sha256")
            if (not self.refresh and latest.get("status") == "downloaded" and old_hash
                    and HASH.fullmatch(old_hash) and (pin is None or pin == old_hash)):
                blob = self.output / "objects" / old_hash
                if blob.is_file():
                    cached = blob.read_bytes()
                    if digest(cached) == old_hash:
                        data = cached
            from_cache = data is not None
            if not from_cache:
                data, retrieved_from = self.download(url)
            else:
                retrieved_from = latest["retrieved_from"]
            checksum = digest(data)
            if pin is not None and checksum != pin:
                raise ValueError(f"SHA-256 mismatch: expected {pin}, received {checksum}")
            validate_body(origin, data)
            if validate:
                validate(data)
            relative = "objects/" + checksum
            target = self.output / relative
            if not from_cache and (not target.is_file() or digest(target.read_bytes()) != checksum):
                atomic_write(target, data)
            row = {**meta, "status": "downloaded", "sha256": checksum, "bytes": len(data),
                   "local_path": relative, "retrieved_from": retrieved_from,
                   "retrieved_on": latest.get("retrieved_on") if from_cache else None}
        except ERRORS as exc:
            row = {**meta, "status": "failed", "reason": str(exc), "retrieved_from": url,
                   "retrieved_on": None, "local_path": None, "sha256": None, "bytes": None}
            data = None
            self.errors(url, exc)
            if isinstance(exc, HTTPError):
                exc.close()
        else:
            if not row["retrieved_on"]:
                row["retrieved_on"] = datetime.now(timezone.utc).date().isoformat()
        rows[:] = [r for r in rows if identity(r) != key
                   or (r.get("sha256") and r.get("sha256") != row["sha256"])]
        rows.append(row)
        self.save()
        return row, data
