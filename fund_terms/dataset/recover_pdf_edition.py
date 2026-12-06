#!/usr/bin/env python3
"""Recover source-verified PDF tables and prose locally."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import recover_pdf_prose as prose
import recover_pdf_tables as api

HASH = re.compile(r"^[0-9a-f]{64}$")
REPO_ROOT = Path(__file__).resolve().parents[3]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        try: os.unlink(name)
        except FileNotFoundError: pass


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint() -> dict[str, str]:
    return {"revision": api.REVISION, "sha256": digest(Path(api.__file__).read_bytes())}


def publish_page_metadata(path: Path, result: dict[str, Any], data: bytes) -> None:
    if result["status"] == "ready":
        if not path.is_file() or path.read_bytes() != data:
            atomic(path, data)
    else:
        path.unlink(missing_ok=True)


def _work(item: tuple[dict[str, Any], str, str, str]) -> dict[str, Any]:
    page, raw, text_path, out = item
    text = Path(text_path).read_bytes().decode("utf-8")
    text_sha = digest(text.encode("utf-8"))
    source_sha = page["source_sha256"]
    stem = Path(out) / "pages" / source_sha / f"p{int(page['page']):04d}"
    status_path = Path(out) / "status" / source_sha / stem.with_suffix(".json").name
    identity = {"source_sha256": source_sha, "page": int(page["page"]), "local_text_sha256": text_sha}
    algorithm = fingerprint()
    result = None
    try:
        previous = load(status_path)
        verified = previous.pop("result_sha256", None)
        if (previous.get("status") == "held" and previous.get("algorithm") == algorithm
                and all(previous.get(k) == v for k, v in identity.items())
                and verified == digest(json.dumps(previous, sort_keys=True, separators=(",", ":")).encode())):
            result = previous
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if result is None:
        result = api.recover_pdf_page(raw, int(page["page"]), text)
    prose_rejection = None
    if result["status"] == "held":
        try:
            alternative = prose.recover(raw, int(page["page"]), text)
        except (AttributeError, AssertionError, RecursionError, OverflowError) as error:
            # Malformed native tag trees can fail inside pdfplumber's traversal.
            alternative = {"status": "held", "reason": f"malformed_pdf_structure_tree_{type(error).__name__}"}
        if alternative["status"] == "ready":
            result, algorithm = alternative, prose.fingerprint()
        else:
            prose_rejection = alternative.get("reason")
    prov = result.get("provenance", {})
    base = {**identity, "algorithm": algorithm, "status": result["status"], "reason": result.get("reason")}
    markdown = result.get("markdown") or ""
    structure = (markdown.startswith("<p>") and markdown.rstrip().endswith("</p>")
                 if algorithm == prose.fingerprint() else "<table>" in markdown)
    if (result["status"] == "ready" and structure and prov.get("pdf_sha256") == source_sha
            and prov.get("physical_page") == int(page["page"]) and prov.get("local_text_sha256") == text_sha):
        md = markdown.encode("utf-8")
        base.update(status="ready", markdown_sha256=digest(md), provenance=prov)
        atomic(stem.with_suffix(".md"), md)
    else:
        base.update(status="held", reason=result.get("reason") or "provenance_or_structure_validation_failed")
        if prose_rejection:
            base.update(prose_rejection=prose_rejection, prose_algorithm=prose.fingerprint())
    base["result_sha256"] = digest(json.dumps(base, sort_keys=True, separators=(",", ":")).encode())
    data = json.dumps(base, sort_keys=True, indent=2).encode()
    publish_page_metadata(stem.with_suffix(".json"), base, data)
    atomic(status_path, data)
    return base


def local_inputs(page: dict[str, Any], doc: dict[str, Any], source: dict[str, Any],
                 edition: Path, step1: Path) -> tuple[Path | None, Path | None, str | None]:
    num = page["page"]
    cache_key = doc.get("cache_key")
    basename = f"p{num:04d}.txt"
    if (page.get("native_page") != num or not isinstance(cache_key, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", cache_key)
            or page.get("document_cache_key") != cache_key
            or page.get("page_text") != f"pages/{cache_key}/{basename}"):
        return None, None, "invalid_page_identity"

    link = source.get("text_link")
    if not link:
        return None, None, "local_page_text_missing"
    text_dir = (edition / unquote(link)).resolve().parent
    if text_dir.name != cache_key:
        return None, None, "invalid_page_identity"
    text_path = text_dir / basename
    if not text_path.is_file():
        return None, None, "local_page_text_missing"

    resolved_path = page.get("resolved_path") or doc.get("resolved_path")
    if resolved_path:
        raw = (REPO_ROOT / resolved_path).resolve()
        if raw.is_file():
            return raw, text_path, None
    local_path = source.get("local_path")
    if local_path:
        raw = (step1 / local_path).resolve()
        if raw.is_relative_to(step1) and raw.is_file():
            return raw, text_path, None
    return None, None, "original_pdf_missing"


def run(edition: Path, step1: Path, out: Path, workers: int, limit: int | None = None,
        sample: int | None = None) -> list[dict[str, Any]]:
    manifest, pending = load(edition / "manifest.json"), load(edition / "pending-pages.json")
    docs = {d.get("source_sha256"): d for d in pending["documents"]}
    selected = pending["pending_pdf_pages"]
    if sample is not None:
        selected = selected[:sample]
    if limit is not None:
        selected = selected[:limit]
    manifest_by_sha = {d["sha256"]: d for d in manifest["documents"]}
    fp = fingerprint()
    supported = (fp, prose.fingerprint())
    work = []
    results = []
    step1 = step1.resolve()
    raw_digests: dict[Path, str] = {}
    for page in selected:
        sha, num = page.get("source_sha256"), page.get("page")
        if not isinstance(sha, str) or not HASH.fullmatch(sha) or type(num) is not int or num < 1:
            results.append({"source_sha256": sha, "page": num, "status": "held",
                            "reason": "invalid_page_identity", "algorithm": fp})
            continue
        status_path = out / "status" / sha / f"p{num:04d}.json"
        mdpath = out / "pages" / sha / f"p{num:04d}.md"
        raw, text_path, reason = local_inputs(page, docs.get(sha, {}), manifest_by_sha.get(sha, {}), edition, step1)
        if reason is None:
            if raw not in raw_digests:
                with raw.open("rb") as source_file:
                    raw_digests[raw] = hashlib.file_digest(source_file, "sha256").hexdigest()
            if raw_digests[raw] != sha:
                reason = "original_pdf_sha256_mismatch"
        if reason:
            held = {"source_sha256": sha, "page": num, "status": "held", "reason": reason,
                    "algorithm": fp}
            data = json.dumps(held, sort_keys=True, indent=2).encode()
            publish_page_metadata(mdpath.with_suffix(".json"), held, data)
            atomic(status_path, data)
            results.append(held)
            continue

        # Recheck local inputs before reuse. Held pages can try a new proof.
        try:
            data = status_path.read_bytes()
            prev = json.loads(data)
            if (prev.get("source_sha256") == sha and prev.get("page") == num
                    and prev.get("local_text_sha256") == digest(text_path.read_bytes())):
                reused_ready = (prev.get("status") == "ready" and prev.get("algorithm") in supported
                                and mdpath.is_file() and prev.get("markdown_sha256") == digest(mdpath.read_bytes()))
                reused_held = (prev.get("status") == "held" and prev.get("algorithm") == fp
                              and prev.get("prose_algorithm") == supported[1]
                              and prev.get("prose_rejection") != "unusable_prose_source"
                              and prev.get("result_sha256") == digest(json.dumps(
                                  {k: v for k, v in prev.items() if k != "result_sha256"},
                                  sort_keys=True, separators=(",", ":")).encode()))
                if reused_ready or reused_held:
                    publish_page_metadata(mdpath.with_suffix(".json"), prev, data)
                    results.append(prev)
                    continue
        except (OSError, KeyError, ValueError, TypeError): pass
        work.append((page, str(raw), str(text_path), str(out)))
    if workers <= 1:
        results.extend(map(_work, work))
    else:
        with mp.Pool(min(workers, 4)) as pool: results.extend(pool.map(_work, work))
    return results


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edition", type=Path, required=True, help="directory containing manifest.json and pending-pages.json")
    p.add_argument("--step1-root", type=Path, required=True, help="local source batch root")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--sample", type=int, help="process first N pending pages")
    a = p.parse_args()
    if not 1 <= a.workers <= 4 or (a.limit is not None and a.limit < 0) or (a.sample is not None and a.sample < 0): p.error("workers must be 1..4; limits must be nonnegative")
    results = run(a.edition, a.step1_root, a.out, a.workers, a.limit, a.sample)
    summary = {"algorithm": fingerprint(), "prose_algorithm": prose.fingerprint(),
               "total": len(results), "ready": sum(r.get("status") == "ready" for r in results),
               "held": sum(r.get("status") != "ready" for r in results), "results": results}
    atomic(a.out / "summary.json", json.dumps(summary, sort_keys=True, indent=2).encode())
    print(json.dumps({k: summary[k] for k in ("total", "ready", "held")}))
    return 0


if __name__ == "__main__": raise SystemExit(main())
