#!/usr/bin/env python3
"""Expand the Brazilian Cambial source set with verified CVM originals.

The batch is read-only: the registry, prior manifests and cached objects are
used as inputs.  New bytes and the resumable manifest are written beneath
``BATCH/balanced/br-extra``.  Only CVM's public filing service is contacted,
one request at a time with a 1.05 second interval.

Usage::

    python3 br_expand.py --batch DIR --module DIR --target 120

Use ``--help`` (no network access).
"""

import argparse
import fcntl
import hashlib
import io
import json
import re
import subprocess
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from xml.etree import ElementTree

CATEGORY = "Cambial"
START_2026 = date(2026, 1, 1)
END_2026 = date(2026, 11, 27)
FIF_TYPE = "Classes de Cotas de Fundos FIF"
PILOT_CNPJ = "00832435000100"
DOC_ROLES = ("REGUL FDO", "SGF ANEXO", "SGF APENDICE")
DOC_HOSTS = {"web.cvm.gov.br", "cvmweb.cvm.gov.br"}
ROLE_ORDER = {"REGUL FDO": 0, "SGF ANEXO": 1, "SGF APENDICE": 2}
REQUIRED_ROW_FIELDS = (
    "category", "fund_id", "class_id", "document_id", "sha256", "local_path",
    "official_url", "filed_on", "format", "index_url", "index_sha256",
)


@dataclass(frozen=True)
class Candidate:
    url: str
    class_id: str
    parent: str
    filed_on: str
    fmt: str
    role: str
    index_url: str
    index_sha256: str
    manager: str
    status: str
    current: bool = False

    @property
    def active(self):
        return "cancel" not in self.status.casefold()


@dataclass(frozen=True)
class ClassInfo:
    class_id: str
    parent: str
    registered: date
    status: str
    manager: str
    name: str


def clean(value):
    return (value or "").strip()


def normalise_cnpj(value):
    digits = re.sub(r"[./-]", "", str(value or "").strip())
    return digits if len(digits) == 14 and digits.isascii() and digits.isdigit() else ""


def parse_iso(value):
    try:
        return date.fromisoformat(clean(value)[:10])
    except ValueError:
        return None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_path(batch, path):
    return path.resolve().relative_to(batch.resolve()).as_posix()


def format_of(url, name=""):
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        suffix = PurePosixPath(urlsplit(url).path).suffix.lower()
    return {".pdf": "pdf", ".docx": "docx"}.get(suffix)


def official_doc_url(url):
    try:
        parts = urlsplit(url)
        return (
            parts.scheme == "https"
            and parts.hostname in DOC_HOSTS
            and parts.username is None
            and parts.password is None
            and parts.port in (None, 443)
        )
    except ValueError:
        return False


def load_module(module_dir):
    module_dir = str(Path(module_dir).resolve())
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)
    import filing_sources as sources
    import filing_store as store
    return store, sources


def read_table(archive, name, sources):
    data = archive.read(name)
    return list(sources.cvm_reader(data))


def build_classes(registry_path, sources):
    """Flatten the official registry and keep unambiguous Cambial FIF classes."""
    with zipfile.ZipFile(registry_path) as archive:
        classes = read_table(archive, "registro_classe.csv", sources)
        funds = read_table(archive, "registro_fundo.csv", sources)

    by_id = defaultdict(list)
    for fund in funds:
        by_id[fund.get("ID_Registro_Fundo", "")].append(fund)

    counts = Counter(normalise_cnpj(row.get("CNPJ_Classe")) for row in classes)
    ambiguous = {cnpj for cnpj, count in counts.items() if cnpj and count > 1}

    joined = []
    for row in classes:
        matches = by_id[row.get("ID_Registro_Fundo", "")]
        parents = {normalise_cnpj(fund.get("CNPJ_Fundo")) for fund in matches}
        parents.discard("")
        parent = next(iter(parents)) if len(parents) == 1 else ""
        managers = sorted({clean(fund.get("Gestor")) for fund in matches if clean(fund.get("Gestor"))})
        managers = managers or sorted({clean(fund.get("Administrador"))
                                       for fund in matches if clean(fund.get("Administrador"))})
        joined.append({
            "class_id": normalise_cnpj(row.get("CNPJ_Classe")),
            "parent": parent,
            "type": clean(row.get("Tipo_Classe")),
            "classification": clean(row.get("Classificacao")),
            "registered": parse_iso(row.get("Data_Registro")),
            "status": clean(row.get("Situacao")),
            "manager": managers[0] if managers else parent,
            "name": clean(row.get("Denominacao_Social")),
        })

    pilot_family = {PILOT_CNPJ}
    for row in joined:
        if row["class_id"] == PILOT_CNPJ or row["parent"] == PILOT_CNPJ:
            pilot_family.add(row["parent"])
            pilot_family.add(row["class_id"])
    pilot_family.discard("")

    result = {}
    for row in joined:
        if row["type"] != FIF_TYPE or row["classification"] != CATEGORY:
            continue
        cnpj, parent = row["class_id"], row["parent"]
        if not cnpj or not parent or cnpj in ambiguous:
            continue
        if cnpj in pilot_family or parent in pilot_family:
            continue
        if row["registered"] is None or "cancel" in row["status"].casefold():
            continue
        result[cnpj] = ClassInfo(
            cnpj, parent, row["registered"], row["status"], row["manager"], row["name"])
    return result


def manifest_paths(batch):
    seen = set()
    for pattern in ("manifest.json", "*/manifest.json", "*/*/manifest.json", "*/*/*/manifest.json"):
        for path in sorted(batch.glob(pattern)):
            if path.is_file() and path not in seen:
                seen.add(path)
                yield path


def object_dirs(batch, output):
    seen = set()
    for pattern in ("objects", "*/objects", "*/*/objects", "*/*/*/objects"):
        for path in sorted(batch.glob(pattern)):
            if path.is_dir() and path not in seen:
                seen.add(path)
                yield path
    path = output / "objects"
    if path.is_dir() and path not in seen:
        yield path


def scan_cache(batch, output, store):
    """Index prior manifests and hash-addressed object files without trusting them."""
    url_to_shas, sha_to_paths = defaultdict(set), defaultdict(list)
    for manifest in manifest_paths(batch):
        try:
            root = manifest.parent
            payload = json.loads(manifest.read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        for group in ("documents", "indexes", "rules"):
            rows = payload.get(group)
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                url = row.get("official_url")
                sha = row.get("sha256")
                if isinstance(url, str) and isinstance(sha, str) and store.HASH.fullmatch(sha):
                    url_to_shas[url].add(sha)
                rel = row.get("local_path")
                if isinstance(sha, str) and store.HASH.fullmatch(sha) and isinstance(rel, str):
                    path = root / rel
                    if path.is_file():
                        sha_to_paths[sha].append(path)
    for directory in object_dirs(batch, output):
        for path in directory.iterdir():
            if path.is_file() and store.HASH.fullmatch(path.name):
                sha_to_paths[path.name].append(path)
    return url_to_shas, sha_to_paths


def cached_bytes(sha, sha_to_paths, store):
    for path in sha_to_paths.get(sha, []):
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if digest(data) == sha and store.validate_body(str(path), data) is None:
            return data, path
    return None, None


def find_cached(known_shas, sha_to_paths, store):
    for sha in sorted(known_shas):
        data, path = cached_bytes(sha, sha_to_paths, store)
        if data is not None:
            return data, sha, path
    return None, None, None


class CvmClient:
    """Serial CVM access with a 1.05 s interval and Retry-After support."""

    RETRY = {408, 425, 429, 500, 502, 503, 504}

    def __init__(self, downloader, interval=1.05):
        self.downloader = downloader
        self.interval = interval
        self.next_at = 0.0

    def _wait(self):
        now = time.monotonic()
        if self.next_at > now:
            time.sleep(self.next_at - now)
        self.next_at = time.monotonic() + self.interval

    @staticmethod
    def _retry_delay(headers, attempt):
        value = (headers or {}).get("Retry-After", "")
        try:
            return max(float(value), 1.0)
        except (TypeError, ValueError):
            try:
                return max(parsedate_to_datetime(value).timestamp() - time.time(), 1.0)
            except (TypeError, ValueError, OverflowError):
                return 5.0 * (2 ** attempt)

    def get(self, url):
        for attempt in range(5):
            self._wait()
            try:
                return self.downloader(url)
            except HTTPError as error:
                code, headers = error.code, error.headers
                error.close()
                if code not in self.RETRY or attempt == 4:
                    raise
                delay = self._retry_delay(headers, attempt)
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 4:
                    raise
                delay = 5.0 * (2 ** attempt)
            self.next_at = max(self.next_at, time.monotonic() + delay)
            print("CVM retry after %.1f seconds" % delay, file=sys.stderr, flush=True)
        raise RuntimeError("CVM request retries exhausted")


def validate_document(data, fmt):
    if fmt == "pdf":
        if b"%PDF-" not in data[:1024]:
            raise ValueError("expected a PDF")
        try:
            proc = subprocess.run(
                ["pdfinfo", "-"], input=data, capture_output=True, timeout=60)
        except FileNotFoundError as exc:
            raise RuntimeError("Poppler pdfinfo is required for PDF validation") from exc
        if proc.returncode or not re.search(rb"^Pages:\s+[1-9]\d*$", proc.stdout, re.M):
            raise ValueError("unreadable PDF")
        return
    if fmt == "docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if "[Content_Types].xml" not in archive.namelist():
                    raise ValueError("DOCX lacks [Content_Types].xml")
                root = ElementTree.fromstring(archive.read("word/document.xml"))
        except (KeyError, zipfile.BadZipFile, ElementTree.ParseError) as exc:
            raise ValueError("unreadable DOCX") from exc
        if root.tag != "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}document":
            raise ValueError("unreadable DOCX document body")
        return
    raise ValueError("unsupported document format")


def safe_member(batch, rel):
    if not isinstance(rel, str) or rel.startswith("/") or ".." in Path(rel).parts:
        return None
    path = (batch / rel).resolve()
    try:
        path.relative_to(batch.resolve())
    except ValueError:
        return None
    return path


def materialise(data, sha, output, store):
    target = output / "objects" / sha
    if not target.is_file() or digest(target.read_bytes()) != sha:
        store.atomic_write(target, data)
    return target


def load_state(path, batch, output, sha_to_paths, store):
    if not path.is_file():
        return {"version": 1, "documents": [], "indexes": [], "errors": []}
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {"version": 1, "documents": [], "indexes": [], "errors": []}
    if not isinstance(payload, dict):
        return {"version": 1, "documents": [], "indexes": [], "errors": []}
    rows = []
    for row in payload.get("documents") or []:
        if not isinstance(row, dict) or any(field not in row for field in REQUIRED_ROW_FIELDS):
            continue
        sha = row.get("sha256")
        if not isinstance(sha, str) or not store.HASH.fullmatch(sha):
            continue
        member = safe_member(batch, row.get("local_path"))
        data = None
        if member and member.is_file():
            try:
                data = member.read_bytes()
            except OSError:
                data = None
        if data is None or digest(data) != sha:
            data, _ = cached_bytes(sha, sha_to_paths, store)
        if data is None:
            continue
        try:
            validate_document(data, row.get("format"))
        except (ValueError, RuntimeError):
            continue
        materialise(data, sha, output, store)
        row = {field: row[field] for field in REQUIRED_ROW_FIELDS}
        row["local_path"] = local_path(batch, output / "objects" / sha)
        rows.append(row)
    indexes = [row for row in payload.get("indexes") or [] if isinstance(row, dict)]
    errors = [row for row in payload.get("errors") or [] if isinstance(row, dict)]
    return {"version": 1, "documents": rows, "indexes": indexes, "errors": errors}


@contextmanager
def locked(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save_state(path, state, store, status="running"):
    state = dict(state)
    state["status"] = status
    state["verified_distinct"] = len(state.get("documents", []))
    store.atomic_write(path, (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode())


def record_error(state, url, reason):
    problem = {"source": url, "reason": str(reason)}
    if problem not in state["errors"]:
        state["errors"].append(problem)


def add_index(state, output, batch, url, sha, data, store, retrieved_from=None):
    target = output / "indexes" / sha
    if not target.is_file() or digest(target.read_bytes()) != sha:
        store.atomic_write(target, data)
    row = {
        "kind": "cvm_annual",
        "official_url": url,
        "sha256": sha,
        "bytes": len(data),
        "local_path": local_path(batch, target),
        "retrieved_from": retrieved_from or url,
        "retrieved_on": datetime.now(timezone.utc).date().isoformat(),
    }
    state["indexes"] = [r for r in state["indexes"]
                        if not (r.get("official_url") == url and r.get("sha256") == sha)]
    state["indexes"].append(row)
    return row


def resolve_index(year, expected_sha, batch, output, state, store, sources, client,
                  url_to_shas, sha_to_paths):
    url = "https://dados.cvm.gov.br/dados/FI/DOC/EVENTUAL/DADOS/eventual_fi_%d.csv" % year
    known = {expected_sha} if expected_sha else set(url_to_shas.get(url, ()))
    data, sha, _ = find_cached(known, sha_to_paths, store)
    if data is None:
        data, retrieved_from = client.get(url)
        sha = digest(data)
    else:
        retrieved_from = url
    if expected_sha and sha != expected_sha:
        raise ValueError("annual index SHA-256 does not match pinned revision")
    sources.check_cvm(data)
    row = add_index(state, output, batch, url, sha, data, store, retrieved_from)
    return row, data


def index_rows(data, sources):
    sources.check_cvm(data)
    return list(sources.cvm_reader(data))


def make_candidate(row, info, index_url, index_sha, year, current=False):
    cnpj = normalise_cnpj(row.get("CNPJ_FUNDO_CLASSE") or row.get("CNPJ_FUNDO"))
    if cnpj != info.class_id:
        return None
    role = clean(row.get("TP_DOC"))
    if role not in DOC_ROLES:
        return None
    url = clean(row.get("LINK_ARQ"))
    if not official_doc_url(url):
        return None
    fmt = format_of(url, clean(row.get("NM_ARQ")))
    if fmt is None:
        return None
    filed = parse_iso(row.get("DT_RECEB"))
    if filed is None:
        return None
    if year == 2026:
        if not START_2026 <= filed <= END_2026:
            return None
    elif filed.year != year:
        return None
    if filed < info.registered:
        return None
    return Candidate(url, info.class_id, info.parent, filed.isoformat(), fmt, role,
                     index_url, index_sha, info.manager, info.status, current)


def current_candidates(batch, classes, index_url, index_sha, rows):
    """Match each selected receipt to its exact official index entries."""
    try:
        payload = json.loads((batch / "br-diverse" / "manifest.json").read_bytes())
    except (OSError, ValueError):
        return []
    docs = {r.get("official_url"): r for r in payload.get("documents", [])
            if isinstance(r, dict)}
    by_url = defaultdict(list)
    for row in rows:
        by_url[clean(row.get("LINK_ARQ"))].append(row)
    grouped = defaultdict(list)
    for item in payload.get("selected_classes", []):
        if not isinstance(item, dict) or item.get("stratum") != CATEGORY:
            continue
        info = classes.get(normalise_cnpj(item.get("cnpj")))
        receipt = parse_iso(item.get("filed_on"))
        if info is None or receipt is None or receipt < info.registered:
            continue
        for url in item.get("official_urls") or []:
            doc = docs.get(url, {})
            for row in by_url.get(url, []):
                role = clean(row.get("TP_DOC"))
                cnpj = normalise_cnpj(row.get("CNPJ_FUNDO_CLASSE") or row.get("CNPJ_FUNDO"))
                filed = parse_iso(row.get("DT_RECEB"))
                fmt = format_of(url, clean(row.get("NM_ARQ")))
                if (role not in DOC_ROLES or not official_doc_url(url) or not fmt
                    or filed is None or not START_2026 <= filed <= END_2026
                    or (cnpj != info.class_id and not (role == "REGUL FDO" and cnpj == info.parent))
                    or (cnpj == info.parent and role == "REGUL FDO" and filed > receipt)
                    or (cnpj == info.class_id and filed < info.registered)
                    or (doc.get("document_type") and doc["document_type"] != role)
                    or (doc.get("filed_on") and parse_iso(doc["filed_on"]) != filed)
                    or (doc.get("index_url") and doc["index_url"] != index_url)
                    or (doc.get("index_sha256") and doc["index_sha256"] != index_sha)):
                    continue
                cand = Candidate(url, info.class_id, info.parent, filed.isoformat(), fmt,
                                 role, index_url, index_sha, info.manager, info.status, True)
                sha = clean(doc.get("sha256"))
                grouped[sha if re.fullmatch(r"[0-9a-f]{64}", sha) else "url:" + url].append(cand)
    return [sorted(group, key=lambda c: (ROLE_ORDER[c.role], c.url))[0]
            for group in grouped.values()]


def ordered_candidates(cands, family_counts):
    """Pick one candidate per family per round, least-represented family first."""
    groups = defaultdict(list)
    for cand in cands:
        groups[cand.parent].append(cand)
    for parent in groups:
        groups[parent].sort(key=lambda c: (not c.current, not c.active,
                                           -date.fromisoformat(c.filed_on).toordinal(), c.url))
    families = set(groups)
    while families:
        parent = min(
            families,
            key=lambda p: (family_counts.get(p, 0),
                           not groups[p][0].active,
                           groups[p][0].manager.casefold(), p))
        cand = groups[parent].pop(0)
        if not groups[parent]:
            families.remove(parent)
        yield cand


def acquire_candidate(cand, selected_shas, known_shas, sha_to_paths, output, batch,
                      store, client):
    hint = known_shas.get(cand.url)
    if hint and hint in selected_shas:
        return "duplicate", None
    data = None
    hint_shas = {hint} if hint else set()
    data, sha, _ = find_cached(hint_shas, sha_to_paths, store)
    if data is not None:
        try:
            validate_document(data, cand.fmt)
        except (ValueError, RuntimeError):
            data = None
    if data is None:
        data, retrieved_from = client.get(cand.url)
        sha = digest(data)
        if cand.current and hint and sha != hint:
            raise ValueError("existing document SHA-256 changed")
    else:
        retrieved_from = cand.url
    if sha in selected_shas:
        return "duplicate", None
    validate_document(data, cand.fmt)
    store.validate_body(cand.url, data)
    materialise(data, sha, output, store)
    row = {
        "category": CATEGORY,
        "fund_id": cand.parent,
        "class_id": cand.class_id,
        "document_id": cand.url,
        "sha256": sha,
        "local_path": local_path(batch, output / "objects" / sha),
        "official_url": cand.url,
        "filed_on": cand.filed_on,
        "format": cand.fmt,
        "index_url": cand.index_url,
        "index_sha256": cand.index_sha256,
    }
    return "added", row


def run(args):
    batch = Path(args.batch).resolve()
    output = batch / "balanced" / "br-extra"
    module = Path(args.module).resolve()
    if not batch.is_dir():
        raise SystemExit("--batch is not a directory: %s" % batch)
    if not module.is_dir():
        raise SystemExit("--module is not a directory: %s" % module)

    store, sources = load_module(module)
    urllib.request.install_opener(urllib.request.build_opener(store.RegulatorRedirect))
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"

    with locked(output):
        url_to_shas, sha_to_paths = scan_cache(batch, output, store)
        state = load_state(manifest_path, batch, output, sha_to_paths, store)

        registry_candidates = [
            batch / "sources" / "registro_fundo_classe.zip",
            output / "indexes" / "registry.zip",
        ]
        for manifest in manifest_paths(batch):
            try:
                payload = json.loads(manifest.read_bytes())
            except (OSError, ValueError):
                continue
            for row in payload.get("indexes") or []:
                if isinstance(row, dict) and row.get("kind") == "cvm_registration":
                    rel = row.get("local_path")
                    if isinstance(rel, str):
                        registry_candidates.append(manifest.parent / rel)
                    sha = row.get("sha256")
                    if isinstance(sha, str):
                        registry_candidates.extend(sha_to_paths.get(sha, []))
        registry = next((path for path in registry_candidates
                         if path.is_file() and digest(path.read_bytes()) ==
                         "f248b29c9e896fad5cd450f377ecc4ea5de94e2192c772be3f3d0b23e282418d"), None)
        if registry is None:
            raise SystemExit("the pinned official registry f248b29c... is not available in --batch")
        classes = build_classes(registry, sources)
        if not classes:
            raise SystemExit("no eligible Cambial FIF classes in the official registry")

        diverse = json.loads((batch / "br-diverse" / "manifest.json").read_bytes())
        required = {sha for item in diverse.get("selected_classes", [])
                    if item.get("stratum") == CATEGORY
                    for sha in item.get("document_sha256", [])}
        preserve = required if args.target >= len(required) else set()
        client = CvmClient(store.Downloader(None))
        known_shas = {url: next(iter(shas)) for url, shas in url_to_shas.items() if len(shas) == 1}
        pinned_2026 = "66bb31c0c891ea308c08f19da9e7a09894463c8670e3322a34fd127f6aa75dd1"
        index_2026, data_2026 = resolve_index(
            2026, pinned_2026, batch, output, state, store, sources, client,
            url_to_shas, sha_to_paths)
        rows_2026 = index_rows(data_2026, sources)
        ix_url, ix_sha = index_2026["official_url"], index_2026["sha256"]

        current = current_candidates(batch, classes, ix_url, ix_sha, rows_2026)
        current_urls = {cand.url for cand in current}
        candidates_2026 = []
        seen_urls = set()
        for row in rows_2026:
            cnpj = normalise_cnpj(row.get("CNPJ_FUNDO_CLASSE") or row.get("CNPJ_FUNDO"))
            info = classes.get(cnpj)
            if info is None:
                continue
            cand = make_candidate(row, info, ix_url, ix_sha, 2026,
                                  current=clean(row.get("LINK_ARQ")) in current_urls)
            if cand is not None and cand.url not in seen_urls:
                seen_urls.add(cand.url)
                candidates_2026.append(cand)
        for cand in current:
            if cand.url not in seen_urls:
                seen_urls.add(cand.url)
                candidates_2026.append(cand)

        # Saved rows are hints only: re-admit them against the resolved index revision.
        indexed = {(c.url, c.class_id, c.parent, c.filed_on, c.fmt,
                    c.index_url, c.index_sha256) for c in current + candidates_2026}
        saved_years = {parse_iso(r.get("filed_on")).year for r in state["documents"]
                       if parse_iso(r.get("filed_on")) and parse_iso(r.get("filed_on")).year in (2024, 2025)}
        for year in sorted(saved_years):
            try:
                ir, data = resolve_index(year, None, batch, output, state, store, sources,
                                         client, url_to_shas, sha_to_paths)
                for raw in index_rows(data, sources):
                    info = classes.get(normalise_cnpj(raw.get("CNPJ_FUNDO_CLASSE") or raw.get("CNPJ_FUNDO")))
                    cand = make_candidate(raw, info, ir["official_url"], ir["sha256"], year) if info else None
                    if cand:
                        indexed.add((cand.url, cand.class_id, cand.parent, cand.filed_on,
                                     cand.fmt, cand.index_url, cand.index_sha256))
            except Exception as exc:
                record_error(state, "eventual_fi_%d.csv" % year, exc)
        state["documents"] = [r for r in state["documents"]
            if r.get("category") == CATEGORY and r.get("document_id") == r.get("official_url")
            and (r.get("official_url"), r.get("class_id"), r.get("fund_id"),
                 r.get("filed_on"), r.get("format"), r.get("index_url"),
                 r.get("index_sha256")) in indexed]

        unique = {}
        for row in state["documents"]:
            unique.setdefault(row["sha256"], row)
        state["documents"] = list(unique.values())

        selected_shas = {row["sha256"] for row in state["documents"]}
        family_counts = Counter(row["fund_id"] for row in state["documents"])
        handled = set()
        attempted = set()
        state["category"] = CATEGORY
        state["query"] = {
            "category": CATEGORY,
            "target": args.target,
            "start_2026": START_2026.isoformat(),
            "end_2026": END_2026.isoformat(),
            "registry_sha256": "f248b29c9e896fad5cd450f377ecc4ea5de94e2192c772be3f3d0b23e282418d",
            "index_2026_sha256": ix_sha,
            "priority": "current Cambial classes, all 2026 versions, then 2025/2024 by fund family then date",
        }
        save_state(manifest_path, state, store)

        def process(cand):
            if (len(state["documents"]) >= args.target and not (preserve - selected_shas and cand.current)) or cand.url in attempted:
                return
            attempted.add(cand.url)
            try:
                outcome, row = acquire_candidate(
                    cand, selected_shas, known_shas, sha_to_paths, output, batch, store, client)
            except Exception as exc:  # a failed source is recorded and the next one is tried
                record_error(state, cand.url, exc)
                save_state(manifest_path, state, store, "incomplete")
                print("FAILED %s: %s" % (cand.url, exc), file=sys.stderr, flush=True)
                return
            if outcome == "added":
                state["errors"] = [e for e in state["errors"] if e.get("source") != cand.url]
                state["documents"].append(row)
                selected_shas.add(row["sha256"])
                family_counts[row["fund_id"]] += 1
                save_state(manifest_path, state, store)
                print("VERIFIED %d/%d %s" % (len(state["documents"]), args.target,
                                             row["official_url"]), flush=True)

        # 1. preserve the current 49 distinct Cambial originals
        for cand in ordered_candidates(current, family_counts):
            process(cand)
            handled.add(cand.url)

        # 2. all remaining 2026 versions, rotating through fund families
        remaining_2026 = [cand for cand in candidates_2026 if cand.url not in handled]
        for cand in ordered_candidates(remaining_2026, family_counts):
            process(cand)

        # 3. only if needed, 2025 then 2024, each index pinned in the output
        for year in (2025, 2024):
            if len(state["documents"]) >= args.target:
                break
            try:
                index_row, data = resolve_index(
                    year, None, batch, output, state, store, sources, client,
                    url_to_shas, sha_to_paths)
            except Exception as exc:
                record_error(state, "eventual_fi_%d.csv" % year, exc)
                save_state(manifest_path, state, store, "incomplete")
                continue
            older = []
            seen = set()
            for row in index_rows(data, sources):
                cnpj = normalise_cnpj(row.get("CNPJ_FUNDO_CLASSE") or row.get("CNPJ_FUNDO"))
                info = classes.get(cnpj)
                if info is None:
                    continue
                cand = make_candidate(row, info, index_row["official_url"],
                                      index_row["sha256"], year)
                if cand is not None and cand.url not in seen:
                    seen.add(cand.url)
                    older.append(cand)
            for cand in ordered_candidates(older, family_counts):
                process(cand)

        missing = preserve - selected_shas
        if missing:
            record_error(state, "br-diverse/manifest.json", "missing existing SHA-256: " + ", ".join(sorted(missing)))
        complete = len(state["documents"]) >= args.target and not missing
        save_state(manifest_path, state, store, "complete" if complete else "incomplete")
        print("FINISHED %s: %d verified distinct Cambial files at %s" % (
            "complete" if complete else "incomplete", len(state["documents"]), manifest_path))
        return 0 if complete else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Add verified CVM Cambial originals to BATCH/balanced/br-extra.")
    parser.add_argument("--batch", required=True, help="local batch root (read-only)")
    parser.add_argument("--module", required=True,
                        help="dataset module directory containing filing_store.py and filing_sources.py")
    parser.add_argument("--target", required=True, type=int,
                        help="minimum number of verified distinct Cambial files (120)")
    args = parser.parse_args(argv)
    if args.target <= 0:
        parser.error("--target must be positive")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
