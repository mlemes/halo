"""Replay a pinned deterministic source-page repair bundle against the original PDF text."""
from __future__ import annotations

import hashlib
import importlib
import json
import re
from pathlib import Path

SCHEMA = "source-page-repair-v1"
ROUTE = "local_source_page_repair"
DUAL_ROUTE = "scanned_dual_reader"
DUAL_ROUTE = "scanned_dual_reader"
HASH = re.compile(r"[a-f0-9]{64}")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def module_identity() -> dict:
    module = importlib.import_module("repair_source_page")
    return {"revision": str(module.REVISION), "module_sha256": digest(Path(module.__file__).read_bytes())}


def manifest(root: Path, pin: str) -> dict[tuple[str, int], dict]:
    from build_markdown import read_proof_file, unique_json_object
    raw = read_proof_file(root, "manifest.json")
    if not isinstance(pin, str) or not HASH.fullmatch(pin) or digest(raw) != pin:
        raise ValueError("source page repair manifest SHA-256 mismatch")
    value = json.loads(raw, object_pairs_hook=unique_json_object)
    if value.get("schema") != SCHEMA:
        raise ValueError("unsupported source page repair schema")
    pages = {}
    for entry in value["pages"]:
        if any(not HASH.fullmatch(str(entry.get(k, ""))) for k in ("source_sha256", "markdown_sha256", "meta_sha256")):
            raise ValueError("source page repair proof hash is invalid")
        page = entry.get("physical_page")
        key = entry["source_sha256"], page
        if type(page) is not int or page < 1 or key in pages:
            raise ValueError("source page repair page anchor is invalid or duplicated")
        pages[key] = entry
    return pages


def page(root: Path, entry: dict, physical: int, ptext: Path) -> tuple[str, dict]:
    from build_markdown import read_proof_file, unique_json_object
    sha = entry["source_sha256"]
    stem = f"pages/{sha}/p{physical:04d}"
    raw_meta, raw_md = read_proof_file(root, stem + ".json"), read_proof_file(root, stem + ".md")
    text_sha = digest(ptext.read_bytes())
    if digest(raw_meta) != entry["meta_sha256"] or digest(raw_md) != entry["markdown_sha256"]:
        raise ValueError("source page repair bundle file SHA-256 mismatch")
    meta = json.loads(raw_meta, object_pairs_hook=unique_json_object)
    identity = module_identity()
    if (meta.get("status") != "ready" or meta.get("source_sha256") != sha or meta.get("physical_page") != physical
            or meta.get("local_text_sha256") != text_sha or meta.get("markdown_sha256") != entry["markdown_sha256"]):
        raise ValueError("source page repair page or current local text has changed")
    if meta.get("revision") != identity["revision"] or meta.get("module_sha256") != identity["module_sha256"]:
        raise ValueError("source page repair module revision or file SHA-256 mismatch")
    receipts = []
    for item in meta.get("receipts", []):
        data = read_proof_file(root, f"receipts/{item['crop_rgb_sha256']}.json")
        if digest(data) != item["receipt_sha256"]:
            raise ValueError("source page repair visual receipt SHA-256 mismatch")
        receipts.append(item)
    md = raw_md.decode("utf-8")
    if not md.strip() or "\x00" in md:
        raise ValueError("source page repair Markdown is empty or contains NUL")
    route, dual = ROUTE, {}
    if meta.get("route") == DUAL_ROUTE:
        import scanned_dual_reader as dr
        route = DUAL_ROUTE
        raw_ocr = read_proof_file(root, stem + ".ocr.txt")
        info = meta.get("dual_reader") or {}
        if digest(raw_ocr) != info.get("ocr_text_sha256") or len(receipts) != 1:
            raise ValueError("dual reader OCR text or receipt does not match the proof metadata")
        vision = json.loads(read_proof_file(root, f"receipts/{receipts[0]['crop_rgb_sha256']}.json"))
        if vision.get("text") != md or digest(md.encode("utf-8")) != entry["markdown_sha256"]:
            raise ValueError("dual reader Markdown is not the vision reader receipt text")
        score = dr.agreement(raw_ocr.decode("utf-8"), md)
        if not score["ok"]:
            raise ValueError("dual reader agreement below the release threshold")
        dual = {"ocr_text_sha256": info["ocr_text_sha256"], "agreement": score, "reader_revision": dr.REVISION}
    return md, {"route": route, **dual, "source_sha256": sha, "physical_page": physical, "local_text_sha256": text_sha,
                "markdown_sha256": entry["markdown_sha256"], "meta_sha256": entry["meta_sha256"],
                **identity, "visual_receipts": receipts}
