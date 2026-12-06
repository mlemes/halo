"""Exercise the production release gate on original synthetic PDF fixtures."""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import sqlite3
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import build_markdown
from review_fidelity import audit_stage, checked_delta, put, release
from review_opencode_go import DECISIONS, Ledger, MODEL, PROVIDER, ReviewError
from review_pdf_evidence import EvidenceError, accepted_decision, canonical, digest, prepare
from review_proofs import ROUTE, SCHEMA, manifest, proof_entry
from test_recover_pdf_tables import label, write_pdf

DRAFT = b"Net asset limits\nClass    Change      Cap\nA        -1.25%      9.00%\nB        +2.75%      7.00%\nFootnote 1 applies.\n"


def stream():
    return [label(50, 20, "Net asset limits"),
            label(50, 45, "Class"), label(160, 45, "Change"), label(270, 45, "Cap"),
            label(50, 70, "A"), label(160, 70, "-1.25%"), label(270, 70, "9.00%"),
            label(50, 95, "B"), label(160, 95, "+2.75%"), label(270, 95, "7.00%"),
            label(50, 122, "Footnote 1 applies.")]


@unittest.skipUnless(importlib.util.find_spec("pypdfium2"), "PDFium is an optional dependency")
class ReviewFidelityTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.proof = self.root / "test-only-ledger"
        self.src = self.root / "original.pdf"
        write_pdf(self.src, [stream(), stream()])
        self.original_sha = digest(self.src.read_bytes())
        self.evidence, self.request = prepare(self.src, 1, DRAFT)

    def response(self, confidence=.96):
        return {"model": MODEL, "answers": {key: {"type": "noul", "noul": confidence}
                                            for key in self.request["questions"]},
                "usage": {"cost": 0, "opencode": {"billing_source": "go", "allowance": .001}}}

    def create_receipt(self, response):
        calls = []

        def network(request, timeout):
            calls.append(request.full_url)
            if request.full_url == DECISIONS:
                return io.BytesIO(canonical(response))
            return io.BytesIO(canonical({"usage": {
                meter: {"status": "ok", "percent": 0} for meter in ("rolling", "weekly", "monthly")
            }}))

        ledger = Ledger(self.proof)
        with patch("review_opencode_go.credential", return_value="synthetic-fixture-only"):
            receipt = ledger.review(self.evidence, self.request, quota_only=True, opener=network)
            self.assertEqual(ledger.review(self.evidence, self.request, quota_only=True, opener=network), receipt)
        self.assertEqual(calls.count(DECISIONS), 1)
        proof = proof_entry(self.evidence, receipt, digest(DRAFT))
        build_markdown.atomic_write(self.proof / f"drafts/{self.original_sha}/p0001.txt", DRAFT)
        put(self.proof / "manifest.json", {"schema": SCHEMA, "provider": PROVIDER, "pages": [proof]})
        return proof

    def args(self, count=2, pending=(1,)):
        root = self.root
        edition = root / "br-edition"
        queue = root / "active-br" / "queue.json"
        us_manifest = root / "us-manifest.json"
        us_queue = root / "us-queue.json"
        put(edition / "manifest.json", {"documents": [{"sha256": self.original_sha, "document_id": "fixture"}]})
        rows = {"documents": [{"source_id": "fixture", "source_sha256": self.original_sha,
                               "format": "pdf", "cache_key": "fixture", "page_count": count,
                               "country": "BR", "resolved_path": str(self.src)}]}
        put(queue, rows)
        put(edition / "pending-pages.json", {"pending_pdf_pages": [
            {"source_sha256": self.original_sha, "page": p, "native_page": p, "source_id": "fixture",
             "document_cache_key": "fixture", "page_text": f"pages/fixture/p{p:04d}.txt"} for p in pending]})
        for p in (1, 2):
            build_markdown.atomic_write(queue.parent / "pages/fixture" / f"p{p:04d}.txt", DRAFT)
        put(us_manifest, {"documents": []})
        put(us_queue, {"documents": [], "pending_pdf_pages": []})
        with sqlite3.connect(root / "no-firecrawl.sqlite3") as db:
            db.executescript("CREATE TABLE attempt(id TEXT PRIMARY KEY,status TEXT,upload_sha TEXT,charged INTEGER);"
                             "CREATE TABLE page(sha TEXT,physical INTEGER,markdown_sha TEXT,attempt TEXT);")
        return argparse.Namespace(br_edition=edition, br_queue=queue, us_manifest=us_manifest, us_queue=us_queue,
                                  firecrawl_db=root / "no-firecrawl.sqlite3", firecrawl_root=root,
                                  step1_root=root, step2_root=root, out=root / "active-fixture",
                                  automated_review_proofs=self.proof,
                                  automated_review_proof_sha256=digest((self.proof / "manifest.json").read_bytes()))

    def test_passing_review_releases_complete_filing_via_builder_and_whole_filing_qa(self):
        entry = self.create_receipt(self.response())
        args = self.args()
        baseline_args = argparse.Namespace(**vars(args))
        baseline_args.automated_review_proofs = baseline_args.automated_review_proof_sha256 = None
        baseline_args.out = self.root / "previous"
        before = build_markdown.build(baseline_args)
        self.assertEqual((before["ready"], before["incomplete"]), (0, 1))
        after = build_markdown.build(args)
        self.assertEqual((after["ready"], after["incomplete"]), (1, 0))
        self.assertEqual(checked_delta(before, after, args.out), {self.original_sha})
        audit_stage(args, 1)
        self.assertEqual(json.loads((args.out / "qa-report.json").read_bytes())["counts"]["pass"], 1)
        row = after["filings"][0]
        self.assertEqual(row["pages"][0]["route"], ROUTE)
        self.assertEqual(row["pages"][0]["automated_review_proof"]["response_sha256"], entry["response_sha256"])
        self.assertIn(DRAFT, (args.out / row["markdown"]).read_bytes())
        self.assertEqual(row["pages"][1]["route"], "native")
        self.assertIn("OpenCode Go review (1)", (args.out / "index.md").read_text())

    def test_wrong_sign_swapped_values_and_collapsed_gutters_are_rejected(self):
        for wrong in (DRAFT.replace(b"-1.25%", b"+1.25%"),
                      DRAFT.replace(b"-1.25%      9.00%", b"9.00%      -1.25%"),
                      DRAFT.replace(b"      9.00%", b" 9.00%"),
                      DRAFT.replace(b"      9.00%", b"                   9.00%")):
            with self.subTest(wrong=wrong), self.assertRaises(EvidenceError):
                prepare(self.src, 1, wrong)

    def test_verified_filing_auto_releases_and_retires_the_review_draft(self):
        self.create_receipt(self.response())
        args = self.args()
        before_args = argparse.Namespace(**vars(args))
        before_args.out = self.root / "consolidated-markdown"
        before_args.automated_review_proofs = before_args.automated_review_proof_sha256 = None
        before = build_markdown.build(before_args)
        old_seal = digest((before_args.out / "status.json").read_bytes())
        held = self.root / "filing-review-native-layout"
        put(held / "manifest.private.json", {"filings": [{"source_sha256": self.original_sha,
            "draft_markdown": "filings/original.md", "pages": [{"status": "held_for_review"}]}]})
        build_markdown.atomic_write(held / "filings/original.md", DRAFT)
        build_markdown.atomic_write(held / "index.md", b"1 held filings with 1 pages requiring review.\n[Draft](filings/original.md)\n")

        def fixture_args(step, stage, proof):
            return argparse.Namespace(**{**vars(args), "out": stage})

        with patch("review_fidelity.build_args", side_effect=fixture_args):
            result = release(self.root, self.proof, before, old_seal)
        self.assertEqual((result["status"], result["new_filings"], result["ready"], result["held"]), ("released", 1, 1, 0))
        self.assertFalse((held / "filings/original.md").exists())
        self.assertTrue((Path(result["preceding_review"]) / "filings/original.md").exists())
        final_checksum = digest((before_args.out / "status.json").read_bytes())
        self.assertEqual((before_args.out / "qa-report.status.sha256").read_text().split()[0], final_checksum)
        self.assertEqual(digest((Path(result["preceding"]) / "status.json").read_bytes()), old_seal)

    def test_uncertain_and_incomplete_decisions(self):
        self.assertEqual(accepted_decision(self.response(.60), self.evidence, self.request)[0], "UNCERTAIN")
        self.assertEqual(accepted_decision(self.response(.04), self.evidence, self.request)[0], "FAIL")
        response = self.response()
        del response["answers"]["verdict"]
        self.create_receipt(response)
        args = self.args()
        report = build_markdown.build(args)
        self.assertEqual(report["ready"], 0)
        self.assertIn("exact page questions", report["filings"][0]["pages"][0]["automated_review_rejection"])

    def test_partial_filing_and_stale_pins_leave_it_held(self):
        self.create_receipt(self.response())
        args = self.args(pending=(1, 2))
        report = build_markdown.build(args)
        self.assertEqual((report["ready"], report["incomplete"]), (0, 1))
        pages = report["filings"][0]["pages"]
        self.assertEqual([(p["page"], p["status"]) for p in pages], [(1, "ready"), (2, "pending")])
        ptext = args.br_queue.parent / "pages/fixture/p0001.txt"
        ptext.write_bytes(DRAFT + b"\n")
        report = build_markdown.build(args)
        self.assertIn("current local text has changed", report["filings"][0]["pages"][0]["automated_review_rejection"])
        with self.assertRaisesRegex(ValueError, "manifest SHA-256 mismatch"):
            manifest(self.proof, "0" * 64)

    def test_quota_confirmation_and_ambiguous_attempt(self):
        ledger = Ledger(self.proof)
        with patch("review_opencode_go.credential", return_value="synthetic-fixture-only"):
            with self.assertRaisesRegex(ReviewError, "included quota"):
                ledger.review(self.evidence, self.request)
            with self.assertRaisesRegex(ReviewError, "omitted verifiable quota accounting"):
                def bad_response(request, timeout):
                    if request.full_url == DECISIONS:
                        return io.BytesIO(b'{"model":"gemini-decision-1"}')
                    return io.BytesIO(canonical({"usage": {
                        meter: {"status": "ok", "percent": 0} for meter in ("rolling", "weekly", "monthly")
                    }}))
                ledger.review(self.evidence, self.request, quota_only=True, opener=bad_response)
            with sqlite3.connect(ledger.path) as db:
                raw, accounted = db.execute("SELECT reply, charged_quota FROM response").fetchone()
                self.assertIsNotNone(raw)
                self.assertIsNone(accounted)
            with self.assertRaisesRegex(ReviewError, "prior attempt is unresolved"):
                ledger.review(self.evidence, self.request, quota_only=True, opener=self.fail)


if __name__ == "__main__":
    unittest.main()
