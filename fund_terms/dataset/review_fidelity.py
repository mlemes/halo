"""Run a quota-only visual review pilot and seal the new private Markdown edition."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys

import audit_markdown
import build_markdown
from publish_balanced import EXPANDED_CATEGORIES
from review_opencode_go import Ledger, MAX_SOURCES, PROVIDER, RESERVE, ReviewError, credential, model_contract, quota
from review_pdf_evidence import MODEL, accepted_decision, canonical, digest, prepare
from review_proofs import SCHEMA, ROUTE, proof_entry

FIXED_PIN = "5127311d574e91560fe969c506b0200095c63e9ab23dd60f4b8e496a6ab730dd"


def put(path: Path, value) -> None:
    build_markdown.atomic_write(path, canonical(value) + b"\n")


def exchange(first: Path, second: Path) -> None:
    """Atomically change the local edition while keeping the preceding edition."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(first), -100, os.fsencode(second), 2):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def entries(active: dict, draft_root: Path, layouts: Path):
    approved = build_markdown.load(draft_root / "manifest.private.json")["filings"]
    layout_rows = build_markdown.load(layouts / "draft-layouts.private.json")["drafts"]
    layout_rows = {(row["source_sha256"], row["physical_page"]): row for row in layout_rows}
    active_rows = {r["key"]: r for r in active["filings"]}
    for doc in approved:
        sha = doc["source_sha256"]
        record = active_rows.get("BR:" + sha, {})
        if record.get("status") != "incomplete":
            continue
        pending = {r["page"] for r in record.get("pages", []) if r["status"] != "ready"}
        listed = {r["physical_page"] for r in doc["pages"] if r["status"] == "held_for_review"}
        if pending and pending == listed:
            yield sha, pending, [layout_rows.get((sha, p)) for p in sorted(pending)]


def review_documents(step: Path, active: dict, draft_root: Path, layouts: Path, proof: Path, maximum: int, *, live: bool) -> dict:
    if live:
        put(proof / "provider-model.json", model_contract())
        quota(credential(), allowance=maximum * RESERVE)
    ledger = Ledger(proof) if live else None
    status = {"mode": "go-quota-only" if live else "offline-preflight", "provider": PROVIDER,
              "model": MODEL, "results": [], "stop": None}
    accepted = []
    sent_filings = 0
    br_edition = step / "budget-substitutions/edition"
    br_queue = step / "processed/br/queue.json"
    args = argparse.Namespace(br_edition=br_edition, br_queue=br_queue)
    sources = {r["sha256"]: r for r in build_markdown.load(br_edition / "manifest.json")["documents"]}
    queues = {r["source_sha256"]: r for r in build_markdown.load(br_queue)["documents"]}
    current_pending = build_markdown.load(br_edition / "pending-pages.json")
    queues.update({r["source_sha256"]: r for r in current_pending["documents"]})
    queued_pages = {(r["source_sha256"], r["page"]) for r in current_pending["pending_pdf_pages"]}
    documents = sorted(entries(active, draft_root, layouts), key=lambda r: (len(r[1]), r[0]))
    for sha, pending, layouts_for_doc in documents:
        if sent_filings >= maximum:
            break
        # The pilot favors short filings with complete existing draft evidence.
        if len(pending) > 3 or any(not row or row.get("draft_verification") != "verified_cached_layout"
                                   for row in layouts_for_doc):
            continue
        log = {"source_sha256": sha, "pages": sorted(pending)}
        status["results"].append(log)
        prepared = []
        try:
            for row in layouts_for_doc:
                physical = row["physical_page"]
                candidate = build_markdown.read_proof_file(layouts, row["layout"])
                if digest(candidate) != row["layout_sha256"]:
                    raise ValueError("candidate is not the unchanged exact draft")
                if (sha, physical) not in queued_pages or sha not in sources or sha not in queues:
                    raise ValueError("physical page is outside the active edition's review queue")
                ptext = build_markdown.page_text_path(args, "BR", sources[sha], queues[sha], br_queue.parent, physical)
                if digest(ptext.read_bytes()) != row["local_text_sha256"]:
                    raise ValueError("current local page text differs from the draft's binding")
                evidence, request = prepare(Path(row["original_path"]), physical, candidate)
                if evidence["source_sha256"] != sha:
                    raise ValueError("original SHA-256 mismatch")
                prepared.append((candidate, evidence, request, row["local_text_sha256"]))
        except (OSError, ValueError, RuntimeError) as exc:
            log.update(verdict="UNCERTAIN", reason=str(exc))
            continue
        sent_filings += 1
        if ledger is None:
            log.update(verdict="ELIGIBLE", reason="independent exact PDF row and column evidence")
            continue
        complete = []
        for candidate, evidence, request, local_text in prepared:
            try:
                receipt = ledger.review(evidence, request, quota_only=True)
            except (OSError, ReviewError, sqlite3.Error) as exc:
                status["stop"] = str(exc)
                log.update(verdict="UNCERTAIN", reason=str(exc))
                break
            verdict, reason = accepted_decision(receipt["response"], evidence, request)
            physical = evidence["physical_page"]
            log.setdefault("page_decisions", []).append({"page": physical, "verdict": verdict, "reason": reason,
                                                         "reply_sha256": receipt["provider_reply_sha256"]})
            if verdict != "PASS":
                log.update(verdict=verdict, reason=reason)
                break
            build_markdown.atomic_write(proof / f"drafts/{sha}/p{physical:04d}.txt", candidate)
            complete.append(proof_entry(evidence, receipt, local_text))
        if len(complete) == len(pending):
            log.update(verdict="PASS", reason="every held physical page passed")
            accepted.extend(complete)
        put(proof / "last-status.json", status)
        if status["stop"]:
            break
    status["counts"] = dict(Counter(row["verdict"] for row in status["results"]))
    status["provider_filing_counts"] = dict(Counter(
        row["verdict"] for row in status["results"] if row.get("page_decisions")
    ))
    status["accepted_pages"] = len(accepted)
    put(proof / "last-status.json", status)
    if accepted:
        put(proof / "manifest.json", {"schema": SCHEMA, "provider": PROVIDER, "pages": accepted})
    return status


def build_args(step: Path, stage: Path, proof: Path) -> argparse.Namespace:
    pin = digest((proof / "manifest.json").read_bytes())
    return build_markdown.parser().parse_args([
        "--br-edition", str(step / "budget-substitutions/edition"), "--br-queue", str(step / "processed/br/queue.json"),
        "--us-manifest", str(step / "inputs/us-working/manifest.json"), "--us-queue", str(step / "processed/us/queue.json"),
        "--step1-root", str(step.parent / "fund-terms-step1/batch"), "--step2-root", str(step),
        "--firecrawl-db", str(step / "firecrawl-run/run.sqlite3"), "--firecrawl-root", str(step / "firecrawl-run"),
        "--local-tables", str(step / "local-tables"), "--fixed-width-proofs", str(step / "fixed-width-approved"),
        "--fixed-width-proof-sha256", FIXED_PIN, "--automated-review-proofs", str(proof),
        "--automated-review-proof-sha256", pin, "--out", str(stage),
    ])


def checked_delta(previous: dict, current: dict, stage: Path) -> set[str]:
    old = {r["key"]: r for r in previous["filings"]}
    new = {r["key"]: r for r in current["filings"]}
    if len(old) != len(previous["filings"]) or len(new) != len(current["filings"]) or old.keys() != new.keys():
        raise ValueError("rebuilt edition changed the original selection")
    added = set()
    for key, row in new.items():
        prior = old[key]
        if row["status"] == "ready" and digest((stage / row["markdown"]).read_bytes()) != row["markdown_sha256"]:
            raise ValueError("rebuilt Markdown artifact does not match its SHA-256")
        if prior["status"] == "ready":
            if row["status"] != "ready" or prior["markdown_sha256"] != row["markdown_sha256"]:
                raise ValueError("existing assembled Markdown changed in the pilot rebuild")
        elif row["status"] == "ready":
            before = {p["page"] for p in prior["pages"] if p["status"] != "ready"}
            after = {p["page"] for p in row["pages"] if p.get("route") == ROUTE}
            if not after or before != after:
                raise ValueError("new filing lacks automated coverage of every previously held page")
            added.add(key.split(":", 1)[1])
    return added


def audit_inputs(args: argparse.Namespace, report: Path) -> argparse.Namespace:
    return argparse.Namespace(out_dir=args.out, br_edition=args.br_edition, br_queue=args.br_queue,
        us_manifest=args.us_manifest, us_queue=args.us_queue, step2_root=args.step2_root,
        report=report, seed=17, per_stratum=1)


def audit_stage(args: argparse.Namespace, count: int) -> None:
    out = args.out
    result = audit_markdown.audit(audit_inputs(args, out / "qa-report.json"))
    if result["counts"]["pass"] != count or result["counts"]["flagged"] or result["counts"]["read_errors"]:
        raise ReviewError("whole-document numeric QA blocked release; see staged qa-report.json")
    seal = digest((out / "status.json").read_bytes())
    build_markdown.atomic_write(out / "qa-report.status.sha256", f"{seal}  status.json\n".encode())
    index = out / "index.md"
    lines = index.read_text(encoding="utf-8").splitlines()
    lines[2:2] = ["[Whole-edition numeric QA](qa-report.json)", ""]
    build_markdown.atomic_write(index, ("\n".join(lines) + "\n").encode())


def remaining_drafts(drafts: Path, stage: Path, added: set[str]) -> None:
    data = build_markdown.load(drafts / "manifest.private.json")
    retired = [r for r in data["filings"] if r["source_sha256"] in added]
    if len(retired) != len(added):
        raise ValueError("held draft index does not cover the new filings")
    pending = [r for r in data["filings"] if r["source_sha256"] not in added]
    counts = Counter(p["status"] for row in pending for p in row["pages"])
    shutil.copytree(drafts, stage, copy_function=os.link, symlinks=True)
    for row in retired:
        (stage / row["draft_markdown"]).unlink()
    put(stage / "manifest.private.json", {**data, "filings": pending, "counts": dict(counts)})
    lines = (drafts / "index.md").read_text(encoding="utf-8").splitlines()
    retired_links = {row["draft_markdown"] for row in retired}
    lines = [line for line in lines if not any(f"({link})" in line for link in retired_links)]
    headings = [i for i, line in enumerate(lines) if re.search(r"held filings with [\d,]+ pages requiring review", line)]
    if len(headings) != 1:
        raise ValueError("held draft index has an unexpected heading")
    lines[headings[0]] = re.sub(r"[\d,]+ held filings with [\d,]+ pages requiring review\.",
        f"{len(pending):,} held filings with {counts['held_for_review']:,} pages requiring review.", lines[headings[0]])
    build_markdown.atomic_write(stage / "index.md", ("\n".join(lines) + "\n").encode())


def stage_review(step: Path, proof: Path, previous: dict, stage: Path) -> tuple[dict, set[str]]:
    args = build_args(step, stage, proof)
    current = build_markdown.build(args)
    added = checked_delta(previous, current, stage)
    proposed = build_markdown.load(proof / "manifest.json")
    expected = {p["source_sha256"] for p in proposed["pages"]}
    if not added or added != expected:
        raise ReviewError("validated page receipts did not assemble every proposed complete filing")
    scoped = audit_markdown.audit(audit_inputs(args, proof / "proposed-numeric-qa.json"),
                                   source_keys={"BR:" + sha for sha in added})
    passed = {row["source_sha256"] for row in scoped["records"] if row["status"] == "pass"}
    if scoped["counts"]["read_errors"]:
        raise ReviewError("whole-document numeric evidence could not be read")
    if added != passed:
        put(proof / "proposed-manifest.json", proposed)
        kept = [page for page in proposed["pages"] if page["source_sha256"] in passed]
        put(proof / "manifest.json", {**proposed, "pages": kept})
        if not passed:
            return {"status": "held_by_numeric_qa", "new_filings": 0,
                    "ready": previous["ready"], "held": previous["incomplete"]}, set()
        args = build_args(step, stage, proof)
        current = build_markdown.build(args)
        added = checked_delta(previous, current, stage)
        if added != passed:
            raise ReviewError("filings that passed the document audit did not replay")
    audit_stage(args, current["ready"])
    receipt = {"status": "prepared", "new_filings": len(added), "ready": current["ready"],
               "held_by_numeric_qa": len(expected - passed), "held": current["incomplete"],
               "manifest_sha256": args.automated_review_proof_sha256,
               "status_sha256": digest((stage / "status.json").read_bytes()),
               "qa_sha256": digest((stage / "qa-report.json").read_bytes())}
    totals = Counter(row["key"].split(":", 1)[0] for row in current["filings"] if row["status"] == "ready")
    put(proof / "publish-counts.json", {
        country: {"ready": totals[country], "categories": dict.fromkeys(categories, 125)}
        for country, categories in EXPANDED_CATEGORIES.items()
    })
    return receipt, added


def release(step: Path, proof: Path, previous: dict, active_sha: str, *, published_hashes: dict | None = None) -> dict:
    active = step / "consolidated-markdown"
    drafts = step / "filing-review-native-layout"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    stage = step / ("markdown-before-go-" + stamp)
    held_stage = step / ("review-before-go-" + stamp)
    receipt, added = stage_review(step, proof, previous, stage)
    if published_hashes:
        checked = build_markdown.load(stage / "status.json")
        hashes = {row["key"]: row["markdown_sha256"] for row in checked["filings"] if row["status"] == "ready"}
        if any(hashes.get(key) != value for key, value in published_hashes.items()):
            raise ReviewError("final edition did not preserve the published checkpoint Markdown")
    if not added:
        return receipt
    remaining_drafts(drafts, held_stage, added)
    # Keep separately maintained private review and source-fidelity witnesses.
    for path in active.iterdir():
        if not (stage / path.name).exists():
            if path.is_dir():
                shutil.copytree(path, stage / path.name, copy_function=os.link, symlinks=True)
            elif path.is_file():
                os.link(path, stage / path.name)
    if digest((active / "status.json").read_bytes()) != active_sha:
        raise ReviewError("live edition changed during the staged build")
    receipt.update(preceding=str(stage), preceding_review=str(held_stage))
    put(proof / "promotion.json", receipt)
    exchange(drafts, held_stage)
    try:
        exchange(active, stage)
    except OSError:
        exchange(drafts, held_stage)
        raise
    receipt["status"] = "released"
    put(proof / "promotion.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step2-root", type=Path, default=Path(".cache/fund-terms-step2"))
    parser.add_argument("--max-filings", type=int, choices=range(1, MAX_SOURCES + 1), default=4)
    parser.add_argument("--run-go-pilot", action="store_true",
                        help="use the approved Go subscription after verifying sufficient included quota")
    args = parser.parse_args()
    os.umask(0o077)
    step = args.step2_root
    root = step / "firecrawl-run"
    active = step / "consolidated-markdown"
    draft = step / "filing-review-native-layout"
    layouts = root / "route-screen/fixed-width-review"
    proof = root / ("opencode-go-review" if args.run_go_pilot else "opencode-go-preflight")
    proof.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with ExitStack() as stack:
            lock = stack.enter_context((proof / "pilot.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.run_go_pilot:
                refresh = stack.enter_context((root / "markdown-refresh.lock").open("a"))
                try:
                    fcntl.flock(refresh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ReviewError("local Markdown refresh owns the release lock") from exc
            sealed = (active / "status.json").read_bytes()
            checksum = digest(sealed)
            if (active / "qa-report.status.sha256").read_text().split()[0] != checksum:
                raise ReviewError("active corpus status is not sealed by numeric QA")
            prior = json.loads(sealed)
            if args.run_go_pilot and (proof / "promotion.json").exists():
                promotion = build_markdown.load(proof / "promotion.json")
                if promotion["status"] == "released" and promotion["status_sha256"] == checksum:
                    print(json.dumps(promotion))
                    return 0
                raise ReviewError("prior release did not reconcile with the active seal")
            status = review_documents(step, prior, draft, layouts, proof, args.max_filings, live=args.run_go_pilot)
            print(json.dumps({key: status[key] for key in (
                "mode", "counts", "provider_filing_counts", "accepted_pages", "stop"
            )}), flush=True)
            if status["accepted_pages"]:
                print(json.dumps(release(step, proof, prior, checksum)))
            return 2 if status["stop"] else 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"review_fidelity: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
