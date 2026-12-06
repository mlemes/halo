import json
import shutil
import sys
import unittest
from pathlib import Path

import repair_source_page
import test_build_markdown as tbm
from test_build_markdown import build_markdown, digest, put_json
from test_recover_pdf_tables import label

ROUTE = "local_source_page_repair"


class SourcePageRepairRouteTest(unittest.TestCase):
    fixture = tbm.BuildMarkdownTest.fixture
    apis = tbm.BuildMarkdownTest.apis
    real_pdf_fixture = tbm.BuildMarkdownTest.real_pdf_fixture

    def bundle(self, args, source_sha, texts, pages, mutate=None):
        root = args.step2_root / "repair-bundle"
        pdf = args.step1_root / "fund.pdf"
        entries = []
        for n in pages:
            text = texts / f"p{n:04d}.txt"
            result = repair_source_page.repair(pdf, n, text.read_bytes())
            self.assertEqual(result["status"], "verified", result["reason"])
            md = result["markdown"].encode("utf-8")
            module = Path(repair_source_page.__file__).read_bytes()
            meta = {"source_sha256": source_sha, "physical_page": n, "status": "ready",
                    "local_text_sha256": digest(text.read_bytes()), "markdown_sha256": digest(md),
                    "revision": repair_source_page.REVISION, "module_sha256": digest(module),
                    "receipts": [], "evidence": result["evidence"]}
            if mutate:
                meta = mutate(meta)
            stem = root / "pages" / source_sha / f"p{n:04d}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            stem.with_suffix(".md").write_bytes(md)
            put_json(stem.with_suffix(".json"), meta)
            entries.append({"source_sha256": source_sha, "physical_page": n,
                            "markdown_sha256": digest(md), "meta_sha256": digest(stem.with_suffix(".json").read_bytes())})
        put_json(root / "manifest.json", {"schema": "source-page-repair-v1", "pages": entries})
        args.source_repair_proofs = root
        args.source_repair_proof_sha256 = digest((root / "manifest.json").read_bytes())
        return root

    def setUpFixture(self):
        args, source_sha, texts = self.real_pdf_fixture(
            [[label(40, 40, "Intro")], [label(40, 40, "Taxa de administracao"), label(40, 70, "Valor 1,25%")]], queued=(2,))
        args.fixed_width_proofs = None
        return args, source_sha, texts

    def build(self, args):
        with self.apis():
            return build_markdown.build(args)

    def test_pending_page_is_ready_through_bound_repair_route(self):
        args, sha, texts = self.setUpFixture()
        self.bundle(args, sha, texts, [2])
        filing = self.build(args)["filings"][0]
        self.assertEqual(filing["status"], "ready", filing)
        page = filing["pages"][1]
        self.assertEqual(page["route"], ROUTE)
        proof = page["source_page_repair_proof"]
        for key in ("source_sha256", "physical_page", "local_text_sha256", "markdown_sha256", "revision", "module_sha256"):
            self.assertIn(key, proof)
        self.assertEqual(proof["module_sha256"], digest(Path(repair_source_page.__file__).read_bytes()))
        text = (args.out / filing["markdown"]).read_text(encoding="utf-8")
        self.assertIn("1,25%", text)

    def test_tampered_markdown_module_or_text_leaves_page_pending(self):
        for kind in ("md", "module", "text", "pin"):
            with self.subTest(kind):
                args, sha, texts = self.setUpFixture()
                root = self.bundle(args, sha, texts, [2],
                                   mutate=(lambda m: {**m, "module_sha256": "0" * 64}) if kind == "module" else None)
                stem = root / "pages" / sha / "p0002"
                if kind == "md":
                    stem.with_suffix(".md").write_bytes(b"<p>forged</p>")
                if kind == "text":
                    (texts / "p0002.txt").write_text("changed", encoding="utf-8")
                if kind == "pin":
                    args.source_repair_proof_sha256 = "1" * 64
                try:
                    filing = self.build(args)["filings"][0]
                except ValueError as exc:
                    self.assertEqual(kind, "pin", exc)
                    continue
                self.assertEqual(filing["status"], "incomplete")
                self.assertIn("source_page_repair_rejection", filing["pages"][1])

    def test_pin_and_directory_are_required_together(self):
        args, sha, texts = self.setUpFixture()
        self.bundle(args, sha, texts, [2])
        args.source_repair_proof_sha256 = None
        with self.assertRaises(ValueError):
            self.build(args)

if __name__ == "__main__":
    unittest.main()
