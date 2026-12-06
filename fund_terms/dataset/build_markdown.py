#!/usr/bin/env python3
"""Build an offline Markdown edition from local filing caches and Firecrawl receipts."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import marshal
import os
import re
import sqlite3
import stat
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote

from process_local_sources import pdf_page_count
from recover_pdf_blank import prove_blank

HASH = re.compile(r"^[0-9a-f]{64}$")
RUNNER_REVISION = "incremental-markdown-v3-local-table-fallback"
LOCAL_TABLE_REVISION = "local-ruled-result-v1"
FIXED_WIDTH_SCHEMA = "source-verified-fixed-width-v1"
FIXED_WIDTH_ROUTE = "local_source_verified_fixed_width"
FIXED_WIDTH_LABEL = "Source-verified fixed-width transcription"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def clean(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()


def safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")[:100] or "filing"


def resolve_path(value: str | Path, roots: list[Path]) -> Path | None:
    path = Path(unquote(str(value)))
    candidates = [path] if path.is_absolute() else [root / path for root in roots]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def original_index(root: Path) -> dict[str, Path]:
    """Index content-addressed originals once so stale absolute cache paths still resolve."""
    found: dict[str, Path] = {}
    if root.is_dir():
        for path in root.rglob("*"):
            if path.is_file():
                match = re.match(r"([0-9a-f]{64})(?:\.|$)", path.name)
                if match:
                    found.setdefault(match.group(1), path.resolve())
    return found


def import_api(module_name: str, function_name: str):
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def implementation_fingerprint(module: Any, function: Any, revision_name: str) -> dict[str, str]:
    """Fingerprint the loaded implementation, including edits without a revision bump."""
    revision = str(getattr(module, revision_name, ""))
    module_path = getattr(module, "__file__", None)
    if module_path:
        try:
            digest = sha256(Path(module_path).read_bytes())
        except OSError:
            digest = ""
    else:
        code = getattr(function, "__code__", None)
        digest = sha256(marshal.dumps(code)) if code is not None else sha256(repr(function).encode())
    return {"revision": revision, "sha256": digest}


def receipt_pages(db: Path, artifact_root: Path, queue_sha: str) -> dict[tuple[str, int], dict[str, Any]]:
    """Read one short, read-only SQLite snapshot and validate its linked artifacts."""
    uri = db.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    conn.execute("PRAGMA busy_timeout=2000")
    result: dict[tuple[str, int], dict[str, Any]] = {}
    try:
        conn.execute("BEGIN")
        rows = conn.execute(
            "SELECT p.sha,p.physical,p.markdown_sha,a.id,a.upload_sha,a.charged "
            "FROM page p JOIN attempt a ON a.id=p.attempt "
            "WHERE a.status='complete' AND p.markdown_sha IS NOT NULL"
        ).fetchall()
        for page_sha, physical, markdown_sha, attempt_id, upload_sha, _charged in rows:
            if not HASH.fullmatch(str(page_sha)) or int(physical) < 1 or not HASH.fullmatch(str(markdown_sha)):
                continue
            stem = artifact_root / "pages" / str(page_sha) / f"p{int(physical):04d}"
            meta_path, md_path = stem.with_suffix(".json"), stem.with_suffix(".md")
            try:
                meta = load(meta_path)
                raw = md_path.read_bytes()
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            if sha256(raw) != markdown_sha:
                continue
            if (meta.get("approved_queue_sha256") != queue_sha
                    or meta.get("markdown_sha256") != markdown_sha
                    or meta.get("physical_page") != int(physical)
                    or meta.get("attempt") != attempt_id
                    or not isinstance(meta.get("firecrawl_parse_id"), str)
                    or not meta["firecrawl_parse_id"].strip()
                    or meta.get("upload_sha256") != upload_sha
                    or meta.get("source_sha256") != page_sha
                    or meta.get("source_id") is None):
                continue
            result[(str(meta["source_sha256"]), int(physical))] = {"meta": meta, "markdown": raw.decode("utf-8"), "attempt_id": attempt_id}
        conn.rollback()
    finally:
        conn.close()
    return result


def local_pdf_page(root: Path | None, source_sha: str, page: int, ptext: Path) -> tuple[str, str] | None:
    """Accept an attested table or prose result for the exact physical page."""
    if root is None:
        return None
    try:
        stem = root / "pages" / source_sha / f"p{page:04d}"
        meta = load(stem.with_suffix(".json"))
        md_path = stem.with_suffix(".md")
        raw, text = md_path.read_bytes(), ptext.read_bytes()
        module = importlib.import_module("recover_pdf_tables")
        algo = {"revision": str(module.REVISION), "sha256": sha256(Path(module.__file__).read_bytes())}
        provenance = meta.get("provenance", {})
        if (meta.get("status") != "ready" or meta.get("source_sha256") != source_sha
                or meta.get("page") != page or meta.get("local_text_sha256") != sha256(text)
                or meta.get("markdown_sha256") != sha256(raw)
                or provenance.get("pdf_sha256") != source_sha or provenance.get("physical_page") != page
                or provenance.get("local_text_sha256") != sha256(text)):
            return None
        if meta.get("algorithm") == algo and b"<table>" in raw:
            return raw.decode("utf-8"), "local_source_structured_table"
        prose = importlib.import_module("recover_pdf_prose")
        if (meta.get("algorithm") == prose.fingerprint() and provenance.get("kind") == "verified_prose"
                and raw.startswith(b"<p>") and raw.rstrip().endswith(b"</p>") and b"<table>" not in raw):
            return raw.decode("utf-8"), "local_source_verified_prose"
        return None
    except (OSError, ValueError, TypeError, KeyError, UnicodeError, ImportError, AttributeError, json.JSONDecodeError):
        return None


def local_table_page(root: Path | None, source_sha: str, page: int, ptext: Path) -> str | None:
    result = local_pdf_page(root, source_sha, page, ptext)
    return result[0] if result and result[1] == "local_source_structured_table" else None


def read_proof_file(root: Path, relative: str) -> bytes:
    """Read a canonical bundle member without following symlinks inside the bundle."""
    *parents, name = relative.split("/")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        directory = os.open(root, dir_flags)
        stack.callback(os.close, directory)
        for part in parents:
            directory = os.open(part, dir_flags, dir_fd=directory)
            stack.callback(os.close, directory)
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as file:
            if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
                raise ValueError(f"fixed-width proof file is not a regular file: {relative}")
            return file.read()


def unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate fixed-width manifest field: {key}")
        result[key] = value
    return result


def fixed_width_manifest(root: Path, pin: str) -> tuple[str, dict[tuple[str, int], dict[str, Any]]]:
    raw = read_proof_file(root, "manifest.json")
    if sha256(raw) != pin:
        raise ValueError("fixed-width manifest SHA-256 does not match the requested pin")
    manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_json_object)
    if (not isinstance(manifest, dict) or manifest.get("schema") != FIXED_WIDTH_SCHEMA
            or not isinstance(manifest.get("pages"), list)):
        raise ValueError("invalid fixed-width proof manifest schema")
    report_sha = manifest.get("proof_report_sha256")
    if not isinstance(report_sha, str) or not HASH.fullmatch(report_sha):
        raise ValueError("invalid fixed-width proof report SHA-256")
    if sha256(read_proof_file(root, "proof-report.json")) != report_sha:
        raise ValueError("fixed-width proof report SHA-256 mismatch")

    pages = {}
    digest_fields = ("source_sha256", "local_text_sha256", "draft_layout_sha256", "pdfium_word_coordinates_sha256")
    for entry in manifest["pages"]:
        if not isinstance(entry, dict) or any(
                not isinstance(entry.get(field), str) or not HASH.fullmatch(entry[field]) for field in digest_fields):
            raise ValueError("invalid fixed-width proof page SHA-256")
        source_sha, page = entry["source_sha256"], entry.get("physical_page")
        if type(page) is not int or page < 1 or entry.get("verdict") != "verified_coordinate_layout":
            raise ValueError("invalid fixed-width proof page identity or verdict")
        layout_path = f"layouts/{source_sha}/p{page:04d}.txt"
        if entry.get("layout") != layout_path:
            raise ValueError(f"noncanonical fixed-width proof layout path for {source_sha} page {page}")
        if (source_sha, page) in pages:
            raise ValueError(f"duplicate fixed-width proof page: {source_sha} page {page}")
        pages[source_sha, page] = {
            field: entry[field] for field in (*digest_fields, "physical_page", "verdict", "layout")
        }
    return report_sha, pages


def fixed_width_page(root: Path, entry: dict[str, Any], ptext: Path) -> str:
    if sha256(ptext.read_bytes()) != entry["local_text_sha256"]:
        raise ValueError("fixed-width proof local page text SHA-256 mismatch")
    raw = read_proof_file(root, entry["layout"])
    if sha256(raw) != entry["draft_layout_sha256"]:
        raise ValueError("fixed-width proof layout SHA-256 mismatch")
    layout = raw.decode("utf-8")
    if not layout.strip() or "\x00" in layout:
        raise ValueError("fixed-width proof layout is empty or contains NUL")
    longest_run = max((len(run) for run in re.findall(r"`+", layout)), default=0)
    fence = "`" * max(3, longest_run + 1)
    final_break = "" if layout.endswith(("\n", "\r")) else "\n"
    return f"**{FIXED_WIDTH_LABEL}**\n\n{fence}\n{layout}{final_break}{fence}"


def _status(reason: str, state: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"status": state, "reason": reason, **(extra or {})}


def page_text_path(args, country: str, source: dict, queue: dict, cache_root: Path, page: int) -> Path:
    cache_key = str(queue.get("cache_key"))
    name = f"p{page:04d}.txt"
    linked = resolve_path(source.get("text_link", ""), [args.br_edition]) if country == "BR" else None
    root = args.br_queue.parent if country == "BR" else cache_root
    ptext = linked.parent / name if linked else root / "pages" / cache_key / name
    if ptext.is_file():
        return ptext
    alternatives = [args.br_edition / cache / "pages" / cache_key / name
                    for cache in ("processed-native", "processed-reserve")]
    return next((v for v in alternatives if v.is_file()), ptext)


def build(args: argparse.Namespace, *, review_filing: Callable[..., None] | None = None) -> dict[str, Any]:
    from review_proofs import ROUTE as automated_route, manifest as automated_manifest, page as automated_page
    import source_page_repair_proofs as repair_proofs

    repair_route = repair_proofs.ROUTE
    repair_routes = (repair_proofs.ROUTE, repair_proofs.DUAL_ROUTE)
    repair_root = getattr(args, "source_repair_proofs", None)
    repair_pin = getattr(args, "source_repair_proof_sha256", None)
    if (repair_root is None) != (repair_pin is None):
        raise ValueError("source page repair proof directory and exact manifest SHA-256 are required together")
    repair_pages = repair_proofs.manifest(Path(repair_root), repair_pin) if repair_root is not None else {}

    automated_root = getattr(args, "automated_review_proofs", None)
    automated_pin = getattr(args, "automated_review_proof_sha256", None)
    if (automated_root is None) != (automated_pin is None):
        raise ValueError("automated review proof directory and exact manifest SHA-256 are required together")
    automated_pages = automated_manifest(Path(automated_root), automated_pin) if automated_root is not None else {}
    proof_root = getattr(args, "fixed_width_proofs", None)
    proof_pin = getattr(args, "fixed_width_proof_sha256", None)
    if (proof_root is None) != (proof_pin is None):
        raise ValueError("--fixed-width-proofs and --fixed-width-proof-sha256 are required together")
    proof_summary = {}
    proof_pages = {}
    if proof_root is not None:
        if not isinstance(proof_pin, str) or not HASH.fullmatch(proof_pin.lower()):
            raise ValueError("--fixed-width-proof-sha256 must be a 64-character hexadecimal SHA-256")
        proof_summary["manifest_sha256"] = proof_pin.lower()
        try:
            report_sha, proof_pages = fixed_width_manifest(Path(proof_root), proof_pin.lower())
            proof_summary["proof_report_sha256"] = report_sha
        except (OSError, ValueError, RecursionError) as exc:
            proof_summary["rejection"] = str(exc)

    native = import_api("markdown_native", "render_native")
    merge = import_api("markdown_pdf", "merge_pdf_page")
    native_module = importlib.import_module("markdown_native")
    pdf_module = importlib.import_module("markdown_pdf")
    edition = load(args.br_edition / "manifest.json")
    pending_file = args.br_edition / "pending-pages.json"
    br_pending = load(pending_file)
    us_manifest = load(args.us_manifest)
    us_queue = load(args.us_queue)
    br_queue = load(args.br_queue)
    queue_sha = sha256(pending_file.read_bytes())
    receipts = receipt_pages(args.firecrawl_db, args.firecrawl_root, queue_sha)
    local_tables = getattr(args, "local_tables", None)
    originals = original_index(args.step1_root)

    # BR edition records preserve its accepted source order; the queue supplies cache keys and anchors.
    docs: list[tuple[str, dict[str, Any], dict[str, Any], Path, list[dict[str, Any]]]] = []
    # The edition can contain reserve/native substitutions absent from the broad BR queue.
    # Its pending-pages.json is the authoritative snapshot for those sources.
    br_qdocs = {d.get("source_sha256"): d for d in br_pending.get("documents", [])}
    br_qdocs.update({d.get("source_sha256"): d for d in br_queue.get("documents", [])
                     if d.get("source_sha256") not in br_qdocs})
    br_pages: dict[str, list[dict[str, Any]]] = {}
    for p in br_pending.get("pending_pdf_pages", []):
        br_pages.setdefault(p.get("source_sha256", ""), []).append(p)
    for row in edition.get("documents", []):
        sha = str(row.get("sha256", "")).lower()
        q = br_qdocs.get(sha) or {"source_sha256": sha, "source_id": row.get("document_id") or row.get("filing_id")}
        docs.append(("BR", row, q, args.br_queue.parent, br_pages.get(sha, [])))

    us_qdocs = {d.get("source_sha256"): d for d in us_queue.get("documents", [])}
    us_pages: dict[str, list[dict[str, Any]]] = {}
    for p in us_queue.get("pending_pdf_pages", []):
        us_pages.setdefault(p.get("source_sha256", ""), []).append(p)
    for row in us_manifest.get("documents", []):
        sha = str(row.get("sha256", "")).lower()
        q = us_qdocs.get(sha) or {"source_sha256": sha, "source_id": row.get("document_id") or row.get("filing_id")}
        docs.append(("US", row, q, args.us_queue.parent, us_pages.get(sha, [])))

    statuses: list[dict[str, Any]] = []
    index_lines = ["# Incremental filing Markdown edition", ""]
    if "rejection" in proof_summary:
        index_lines.extend(["The fixed-width proof bundle failed validation. See status.json for details.", ""])
    index_lines.extend(["| Source | Status | Markdown | Evidence | Reason |", "|---|---|---|---|---|"])
    for country, source, q, cache_root, queued in docs:
        source_sha = str(source.get("sha256", "")).lower()
        source_id = str(q.get("source_id") or source.get("document_id") or source.get("filing_id") or "")
        key = f"{country}:{source_sha}"
        out_name = f"{country.lower()}-{safe_id(source_id)}-{source_sha[:12]}.md"
        out_path = args.out / "filings" / out_name
        status_path = args.out / "status" / f"{country.lower()}-{source_sha}.json"
        state = _status("", "pending", {"source_sha256": source_sha, "source_id": source_id, "country": country})
        previous = {}
        try:
            if not HASH.fullmatch(source_sha) or source_sha != q.get("source_sha256"):
                raise ValueError("source SHA does not match queue identity")
            try:
                cached_state = load(status_path)
                if isinstance(cached_state, dict):
                    previous = cached_state
            except (OSError, ValueError):
                pass
            declared_ids = {str(source.get(k)) for k in ("document_id", "filing_id") if source.get(k)}
            if declared_ids and source_id not in declared_ids:
                raise ValueError("canonical source ID does not match the edition manifest")
            if source_id != q.get("source_id"):
                raise ValueError("canonical source ID does not match queue identity")
            raw_path = resolve_path(q.get("resolved_path", ""), [Path.cwd(), args.step1_root])
            if raw_path is None:
                # Source manifests may be rooted at either the step1 batch or step2 cache.
                raw_path = resolve_path(source.get("local_path", ""), [args.step1_root, args.step2_root, Path.cwd()])
            raw_path = raw_path or originals.get(source_sha)
            if raw_path is None or sha256(raw_path.read_bytes()) != source_sha:
                raise ValueError("original source missing or SHA-256 mismatch")
            if q.get("country") and q["country"].upper() != country:
                raise ValueError("country identity mismatch")
            if source.get("country") and str(source["country"]).upper() != country:
                raise ValueError("edition manifest country mismatch")
            fingerprint_inputs = {"revision": RUNNER_REVISION, "country": country,
                                  "native_renderer": implementation_fingerprint(native_module, native, "RENDERER_REVISION"),
                                  "pdf_merger": implementation_fingerprint(pdf_module, merge, "RENDERER_REVISION"),
                                  "source_sha256": source_sha, "source_id": source_id,
                                  "cache_key": q.get("cache_key"), "approved_queue_sha256": queue_sha}
            fingerprint = sha256(json.dumps(fingerprint_inputs, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            try:
                previous_file = args.out / previous.get("markdown", "")
                # Queued PDF pages depend on external receipt and proof bytes.
                if (not queued and previous.get("status") == "ready" and previous.get("input_fingerprint") == fingerprint
                        and all(p.get("route") not in ("local_source_verified_blank", FIXED_WIDTH_ROUTE, automated_route, *repair_routes)
                                for p in previous.get("pages", []))
                        and previous.get("markdown_sha256") and previous_file.is_file()
                        and sha256(previous_file.read_bytes()) == previous["markdown_sha256"]):
                    state = previous
                    statuses.append({"key": key, **state, "status_file": str(status_path.relative_to(args.out))})
                    index_lines.append(f"| {country} · {source_id} | ready | [{out_name}](filings/{out_name}) | [status](status/{status_path.name}) |  |")
                    continue
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                pass
            fmt = str(q.get("format") or q.get("kind") or source.get("format", "")).lower()
            rendered: list[str] = []
            page_statuses: list[dict[str, Any]] = []
            if fmt == "pdf":
                count = int(q.get("page_count") or source.get("physical_pages") or 0)
                if count < 1:
                    raise ValueError("PDF has no validated physical page count")
                pending_by_num = {int(p.get("page") or 0): p for p in queued}
                source_page_count = None
                for page_num in range(1, count + 1):
                    p = pending_by_num.get(page_num)
                    if p and (p.get("source_sha256") != source_sha or p.get("source_id") != source_id
                              or int(p.get("native_page") or 0) != page_num
                              or p.get("document_cache_key") != q.get("cache_key")
                              or p.get("page_text") != f"pages/{q.get('cache_key')}/p{page_num:04d}.txt"):
                        raise ValueError(f"invalid source/page anchor at page {page_num}")
                    ptext = page_text_path(args, country, source, q, cache_root, page_num)
                    if not ptext.is_file():
                        page_statuses.append({"page": page_num, "status": "pending", "reason": "local page text missing"})
                        continue
                    local_md = native(ptext, "txt") or ""
                    if not isinstance(local_md, str):
                        raise ValueError(f"native renderer returned non-text at page {page_num}")
                    route = "native"
                    page_evidence = {}
                    if not clean(local_md) and not p:
                        blank = prove_blank(raw_path, page_num)
                        if blank is None:
                            page_statuses.append({"page": page_num, "status": "blocked", "reason": "native page text is empty"})
                            continue
                        local_md = "> Blank source page."
                        route = "local_source_verified_blank"
                        page_evidence["blank_source_proof"] = {**blank, "source_sha256": source_sha}
                    receipt = receipts.get((source_sha, page_num)) if p else None
                    paid_rejection = None
                    if receipt:
                        meta = receipt["meta"]
                        if (meta.get("source_id") != source_id or meta.get("physical_page") != page_num
                                or meta.get("source_sha256") != source_sha):
                            paid_rejection = _status("Firecrawl receipt identity mismatch", "pending")
                        else:
                            try:
                                local_md = merge(
                                    local_md,
                                    receipt["markdown"],
                                    source_pdf_path=raw_path,
                                    source_page=page_num,
                                )
                            except ValueError as exc:
                                paid_rejection = _status(str(exc) or "page merge rejected", "blocked")
                            else:
                                route = "paid_firecrawl"
                    if p and route != "paid_firecrawl":
                        local_result = local_pdf_page(local_tables, source_sha, page_num, ptext)
                        proof = proof_pages.get((source_sha, page_num)) if local_result is None else None
                        if proof is not None:
                            try:
                                fixed_md = fixed_width_page(Path(proof_root), proof, ptext)
                                if source_page_count is None:
                                    source_page_count = pdf_page_count(raw_path)
                                if source_page_count != count:
                                    raise ValueError("fixed-width proof source PDF page count disagrees with the queue")
                            except (OSError, ValueError, RuntimeError) as exc:
                                page_evidence["fixed_width_proof_rejection"] = str(exc)
                            else:
                                local_result = fixed_md, FIXED_WIDTH_ROUTE
                                page_evidence["fixed_width_proof"] = {**proof_summary, **proof}
                        review = automated_pages.get((source_sha, page_num)) if local_result is None and country == "BR" else None
                        if review is not None:
                            try:
                                reviewed_md, review_proof = automated_page(Path(automated_root), review, raw_path, page_num, ptext)
                                if source_page_count is None:
                                    source_page_count = pdf_page_count(raw_path)
                                if source_page_count != count:
                                    raise ValueError("automated review PDF page count disagrees with the queue")
                            except (OSError, ValueError, RuntimeError) as exc:
                                page_evidence["automated_review_rejection"] = str(exc)
                            else:
                                local_result = reviewed_md, automated_route
                                page_evidence["automated_review_proof"] = review_proof
                        repair = repair_pages.get((source_sha, page_num)) if local_result is None and country == "BR" else None
                        if repair is not None:
                            try:
                                repaired_md, repair_proof = repair_proofs.page(Path(repair_root), repair, page_num, ptext)
                                if source_page_count is None:
                                    source_page_count = pdf_page_count(raw_path)
                                if source_page_count != count:
                                    raise ValueError("source page repair PDF page count disagrees with the queue")
                            except (OSError, ValueError, RuntimeError, KeyError, TypeError, json.JSONDecodeError) as exc:
                                page_evidence["source_page_repair_rejection"] = str(exc)
                            else:
                                local_result = repaired_md, repair_proof.pop("route")
                                page_evidence["source_page_repair_proof"] = repair_proof
                        if local_result is not None:
                            local_md, route = local_result
                            if route not in (FIXED_WIDTH_ROUTE, automated_route, *repair_routes):
                                evidence_key = ("local_table_markdown_sha256" if route == "local_source_structured_table"
                                                else "local_prose_markdown_sha256")
                                page_evidence[evidence_key] = sha256(local_md.encode("utf-8"))
                            if paid_rejection:
                                page_evidence["paid_merge_rejection"] = paid_rejection["reason"]
                        elif paid_rejection:
                            page_statuses.append({"page": page_num, **paid_rejection, **page_evidence})
                            continue
                        else:
                            page_statuses.append({"page": page_num, "status": "pending", "route": "pending",
                                                  "reason": "awaiting validated Firecrawl receipt or source proof", **page_evidence})
                            continue
                    page_md = local_md if route in (FIXED_WIDTH_ROUTE, automated_route, *repair_routes) else clean(local_md)
                    rendered.append(f"<!-- {source_id} page {page_num} -->\n\n{page_md}")
                    page_statuses.append({"page": page_num, "status": "ready", "route": route, **page_evidence})
            else:
                # Native formats must be rendered from the verified original. Cached
                # flattened text can omit tables, headings, and notes irreversibly.
                local_md = native(raw_path, fmt) or ""
                if not isinstance(local_md, str):
                    raise ValueError("native renderer returned non-text")
                if not clean(local_md):
                    raise ValueError("native Markdown renderer returned empty text")
                rendered = [clean(local_md)]
                page_statuses = [{"status": "ready"}]
            pending = [p for p in page_statuses if p["status"] != "ready"]
            if pending:
                state = _status("one or more pages are pending or blocked", "incomplete", {"pages": page_statuses})
            else:
                fixed_width_evidence = [
                    p["fixed_width_proof"] for p in page_statuses if p.get("route") == FIXED_WIDTH_ROUTE
                ]
                if fixed_width_evidence:
                    fingerprint_inputs["fixed_width_proofs"] = fixed_width_evidence
                automated_evidence = [p["automated_review_proof"] for p in page_statuses if p.get("route") == automated_route]
                if automated_evidence:
                    fingerprint_inputs["automated_review_proofs"] = automated_evidence
                repair_evidence = [p["source_page_repair_proof"] for p in page_statuses if p.get("route") in repair_routes]
                if repair_evidence:
                    fingerprint_inputs["source_page_repair_proofs"] = repair_evidence
                if fixed_width_evidence or automated_evidence or repair_evidence:
                    fingerprint = sha256(json.dumps(fingerprint_inputs, sort_keys=True, separators=(",", ":")).encode("utf-8"))
                body = f"<!-- {country} | {source_id} | {source_sha} -->\n\n" + "\n\n---\n\n".join(rendered).rstrip() + "\n"
                encoded = body.encode("utf-8")
                atomic_write(out_path, encoded)
                state = _status("", "ready", {"source_sha256": source_sha, "source_id": source_id,
                                               "markdown": str(out_path.relative_to(args.out)), "markdown_sha256": sha256(encoded),
                                               "input_fingerprint": fingerprint, "pages": page_statuses})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            state = _status(str(exc), "incomplete", {"source_sha256": source_sha, "source_id": source_id, "country": country})
        # Retire a formerly published transcription if its authorization no longer holds.
        previous_pages = previous.get("pages")
        if (state["status"] == "incomplete" and previous.get("status") == "ready"
                and previous.get("markdown") == str(out_path.relative_to(args.out))
                and isinstance(previous_pages, list)
                and any(isinstance(p, dict) and p.get("route") in (FIXED_WIDTH_ROUTE, automated_route, *repair_routes) for p in previous_pages)):
            out_path.unlink(missing_ok=True)
        if review_filing and state["status"] == "incomplete" and state.get("pages") and fmt == "pdf":
            review_filing(source_id, source_sha, raw_path, page_statuses, rendered)
        atomic_write(status_path, (json.dumps(state, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        statuses.append({"key": key, **state, "status_file": str(status_path.relative_to(args.out))})
        md_link = f"[{out_name}](filings/{out_name})" if state["status"] == "ready" else ""
        ev_link = f"[status](status/{status_path.name})"
        fixed_width_pages = [str(p["page"]) for p in state.get("pages", []) if p.get("route") == FIXED_WIDTH_ROUTE]
        if fixed_width_pages:
            ev_link += f" · {FIXED_WIDTH_LABEL} ({', '.join(fixed_width_pages)})"
        repaired_pages = [str(p["page"]) for p in state.get("pages", []) if p.get("route") == repair_route]
        dual_pages = [str(p["page"]) for p in state.get("pages", []) if p.get("route") == repair_proofs.DUAL_ROUTE]
        if dual_pages:
            ev_link += f" · scanned pages, two independent readers ({', '.join(dual_pages)})"
        if repaired_pages:
            ev_link += f" · source page repair ({', '.join(repaired_pages)})"
        for provider, label in (("opencode-go", "OpenCode Go"), ("openrouter-luna-batch", "OpenRouter Batch"),
                                ("openrouter-luna-live", "OpenRouter standard")):
            reviewed_pages = [str(p["page"]) for p in state.get("pages", []) if p.get("route") == automated_route
                              and p["automated_review_proof"]["provider"] == provider]
            if reviewed_pages:
                ev_link += f" · {label} review ({', '.join(reviewed_pages)})"
        reason = state.get("reason", "").replace("|", "\\|").replace("\n", " ")
        index_lines.append(f"| {country} · {source_id} | {state['status']} | {md_link} | {ev_link} | {reason} |")
    summary = {"schema": "incremental-filing-markdown-v1", "status": "ready" if statuses and all(s["status"] == "ready" for s in statuses) else "incomplete",
               "ready": sum(s["status"] == "ready" for s in statuses), "incomplete": sum(s["status"] != "ready" for s in statuses), "filings": statuses}
    if proof_summary:
        summary["fixed_width_proofs"] = proof_summary
    if repair_root is not None:
        summary["source_page_repair_proofs"] = {"manifest_sha256": repair_pin, "pages": len(repair_pages),
                                                **repair_proofs.module_identity()}
    if automated_root is not None:
        summary["automated_review_proofs"] = {"manifest_sha256": automated_pin, "pages": len(automated_pages),
                                              "provider": next(iter(automated_pages.values()), {}).get("provider")}
    atomic_write(args.out / "index.md", ("\n".join(index_lines) + "\n").encode("utf-8"))
    atomic_write(args.out / "status.json", (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--br-edition", type=Path, default=Path(".cache/fund-terms-step2/budget-substitutions/edition"))
    p.add_argument("--br-queue", type=Path, default=Path(".cache/fund-terms-step2/processed/br/queue.json"))
    p.add_argument("--us-manifest", type=Path, default=Path(".cache/fund-terms-step2/inputs/us-working/manifest.json"))
    p.add_argument("--us-queue", type=Path, default=Path(".cache/fund-terms-step2/processed/us/queue.json"))
    p.add_argument("--firecrawl-db", type=Path, default=Path(".cache/fund-terms-step2/firecrawl-run/run.sqlite3"))
    p.add_argument("--firecrawl-root", type=Path, default=Path(".cache/fund-terms-step2/firecrawl-run"))
    p.add_argument("--step1-root", type=Path, default=Path(".cache/fund-terms-step1/batch"))
    p.add_argument("--local-tables", type=Path, help="validated local recover_pdf_edition.py result folder")
    p.add_argument("--fixed-width-proofs", type=Path, help="source-verified fixed-width proof bundle")
    p.add_argument("--fixed-width-proof-sha256", help="SHA-256 pin for the fixed-width bundle's manifest.json")
    p.add_argument("--automated-review-proofs", type=Path, help="private source-fidelity review receipt bundle")
    p.add_argument("--automated-review-proof-sha256", help="SHA-256 pin for the automated review bundle's manifest.json")
    p.add_argument("--source-repair-proofs", type=Path, help="deterministic source-page repair bundle")
    p.add_argument("--source-repair-proof-sha256", help="SHA-256 pin for the repair bundle's manifest.json")
    p.add_argument("--step2-root", type=Path, default=Path(".cache/fund-terms-step2"))
    p.add_argument("--out", type=Path, default=Path(".cache/fund-terms-step2/markdown-edition"))
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        result = build(args)
        if rejection := result.get("fixed_width_proofs", {}).get("rejection"):
            raise ValueError(rejection)
        print(json.dumps({k: result[k] for k in ("status", "ready", "incomplete")}, ensure_ascii=False))
        return 0 if result["status"] == "ready" else 1
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, ImportError, AttributeError) as exc:
        print(f"build_markdown.py: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
