"""Replay a pinned provider receipt against the original PDF and page cache."""
from __future__ import annotations

import json
from pathlib import Path
import re

from review_opencode_go import Ledger, PROVIDER, billing
from review_openrouter_batch import LIVE_PROVIDER, PROVIDER as BATCH_PROVIDER, replay as replay_openrouter
from review_pdf_evidence import accepted_decision, canonical, digest, markdown, prepare

SCHEMA = "automated-fidelity-review-v1"
ROUTE = "automated_source_fidelity"
HASH = re.compile(r"[a-f0-9]{64}")
SEALS = ("request_sha256", "provider_reply_sha256", "response_sha256")
PAGE_HASHES = (*SEALS, "source_sha256", "local_text_sha256", "draft_sha256", "evidence_sha256")


def manifest(root: Path, pin: str) -> dict[tuple[str, int], dict]:
    from build_markdown import read_proof_file, unique_json_object
    raw = read_proof_file(root, "manifest.json")
    if not HASH.fullmatch(pin) or digest(raw) != pin:
        raise ValueError("automated review manifest SHA-256 mismatch")
    value = json.loads(raw, object_pairs_hook=unique_json_object)
    provider = value.get("provider")
    if value.get("schema") != SCHEMA or provider not in (PROVIDER, BATCH_PROVIDER):
        raise ValueError("unsupported automated review proof provider or schema")
    pages = {}
    for entry in value["pages"]:
        if any(not HASH.fullmatch(str(entry.get(key, ""))) for key in PAGE_HASHES):
            raise ValueError("automated review proof identity or hash is invalid")
        source, page = entry["source_sha256"], entry["physical_page"]
        key = source, page
        if type(page) is not int or page < 1 or key in pages:
            raise ValueError("automated review proof page anchor is invalid or duplicated")
        page_provider = entry.get("provider", provider)
        if page_provider != provider and (provider, page_provider) != (BATCH_PROVIDER, LIVE_PROVIDER):
            raise ValueError("automated review proof page has a different provider")
        pages[key] = {**entry, "provider": page_provider}
    return pages


def proof_entry(evidence: dict, receipt: dict, local_text_sha: str) -> dict:
    return {**{field: receipt[field] for field in SEALS},
            "source_sha256": evidence["source_sha256"], "physical_page": evidence["physical_page"],
            "draft_sha256": evidence["draft_sha256"], "local_text_sha256": local_text_sha,
            "evidence_sha256": digest(canonical(evidence))}


def page(root: Path, entry: dict, source: Path, physical: int, ptext: Path) -> tuple[str, dict]:
    from build_markdown import read_proof_file
    sha = entry["source_sha256"]
    if physical != entry["physical_page"] or digest(ptext.read_bytes()) != entry["local_text_sha256"]:
        raise ValueError("automated review page or current local text has changed")
    candidate = read_proof_file(root, f"drafts/{sha}/p{physical:04d}.txt")
    if digest(candidate) != entry["draft_sha256"]:
        raise ValueError("automated review draft has changed")
    if entry.get("provider") in (BATCH_PROVIDER, LIVE_PROVIDER):
        return markdown(candidate), replay_openrouter(root, entry, source, physical, candidate)
    evidence, request = prepare(source, physical, candidate)
    if evidence["source_sha256"] != sha or digest(canonical(evidence)) != entry["evidence_sha256"]:
        raise ValueError("automated review original or positional evidence has changed")
    receipt = Ledger.replay(root / "go-review.sqlite3", evidence, request)
    if receipt["provider"] != PROVIDER or any(receipt[field] != entry[field] for field in SEALS):
        raise ValueError("automated review receipt does not match the pinned original and draft")
    verdict, reason = accepted_decision(receipt["response"], evidence, request)
    if verdict != "PASS":
        raise ValueError(f"{verdict}: {reason}")
    return markdown(candidate), {**entry, "provider": PROVIDER, "model": request["model"],
                                 "original_image_sha256": evidence["image_sha256"], "decision": verdict,
                                 "source_rows_checked": len(evidence["rows"]),
                                 "quota_allowance_usd_equivalent": str(billing(receipt["response"]))}
