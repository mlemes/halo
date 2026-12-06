import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import build_markdown
from recover_pdf_blank import prove_blank
import recover_pdf_edition as batch
import recover_pdf_prose as prose
from test_recover_pdf_tables import label, rule, write_pdf


def sha(data):
    return hashlib.sha256(data).hexdigest()


class LocalTableReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = "a" * 64
        self.page = 2
        self.text = self.root / "p0002.txt"
        self.text.write_text("Heading\nA  B\n1  2\n", encoding="utf-8")
        self.folder = self.root / "local"
        stem = self.folder / "pages" / self.source / "p0002"
        stem.parent.mkdir(parents=True)
        self.md = b"<p>Heading</p>\n<table><tbody><tr><td>A</td></tr></tbody></table>\n"
        stem.with_suffix(".md").write_bytes(self.md)
        import recover_pdf_tables as api
        self.provenance = {"pdf_sha256": self.source, "physical_page": self.page,
                           "local_text_sha256": sha(self.text.read_bytes())}
        self.meta = {"status": "ready", "source_sha256": self.source, "page": self.page,
                     "local_text_sha256": sha(self.text.read_bytes()),
                     "algorithm": {"revision": api.REVISION, "sha256": sha(Path(api.__file__).read_bytes())},
                     "markdown_sha256": sha(self.md), "provenance": self.provenance}
        stem.with_suffix(".json").write_text(json.dumps(self.meta))
        self.stem = stem

    def tearDown(self):
        self.tmp.cleanup()

    def test_accepts_source_verified_result(self):
        self.assertEqual(build_markdown.local_table_page(self.folder, self.source, self.page, self.text), self.md.decode())

    def test_rejects_modified_cached_table_even_if_structure_looks_valid(self):
        self.stem.with_suffix(".md").write_bytes(self.md.replace(b">A<", b">Z<"))
        self.assertIsNone(build_markdown.local_table_page(self.folder, self.source, self.page, self.text))

    def test_rejects_stale_text_digest(self):
        self.text.write_text("changed", encoding="utf-8")
        self.assertIsNone(build_markdown.local_table_page(self.folder, self.source, self.page, self.text))

    def test_rejects_provenance_page_mismatch(self):
        self.meta["provenance"]["physical_page"] = 3
        self.stem.with_suffix(".json").write_text(json.dumps(self.meta))
        self.assertIsNone(build_markdown.local_table_page(self.folder, self.source, self.page, self.text))

    def test_batch_persists_only_api_validated_markdown(self):
        page = {"source_sha256": self.source, "page": self.page}
        self.stem.with_suffix(".md").unlink()
        with patch.object(batch.api, "recover_pdf_page", return_value={"status": "ready", "markdown": "forged", "provenance": {"pdf_sha256": "bad"}}):
            result = batch._work((page, str(self.root / "input.pdf"), str(self.text), str(self.folder)))
        self.assertEqual(result["status"], "held")
        self.assertFalse((self.folder / "pages" / self.source / "p0002.md").exists())

    def test_source_prose_fallback_has_separate_proof_and_rejects_tampering(self):
        pdf = self.root / "paragraph.pdf"
        sentence = "The investor may request a complete review of the relevant operating terms."
        lines = [sentence] * 10
        write_pdf(pdf, [[label(35, 60 + 16 * i, line) for i, line in enumerate(lines)]])
        self.text.write_text("\n".join(lines))
        source = sha(pdf.read_bytes())
        result = batch._work(({"source_sha256": source, "page": 1}, str(pdf), str(self.text), str(self.folder)))
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["algorithm"], prose.fingerprint())
        parsed = build_markdown.local_pdf_page(self.folder, source, 1, self.text)
        self.assertEqual(parsed[1], "local_source_verified_prose")
        self.assertEqual(parsed[0].count(sentence), len(lines))
        self.assertIsNone(build_markdown.local_table_page(self.folder, source, 1, self.text))
        stem = self.folder / "pages" / source / "p0001.md"
        stem.write_text(parsed[0].replace("investor", "manager"))
        self.assertIsNone(build_markdown.local_pdf_page(self.folder, source, 1, self.text))

    def test_source_prose_proof_holds_columns_and_numeric_rows(self):
        pdf = self.root / "separated.pdf"
        labels = "Management payment is subject to the following charge"
        for item in ("The contract applies", "1,25%"):
            with self.subTest(item=item):
                write_pdf(pdf, [[instruction for i in range(10) for instruction in
                               (label(35, 60 + 16 * i, labels), label(360, 60 + 16 * i, item))]])
                result = prose.recover(pdf, 1, "\n".join([f"{labels} {item}"] * 10))
                self.assertEqual(result["status"], "held")
                self.assertEqual(result["reason"], "nonprose_word_alignment")

    def test_only_an_empty_physical_pdf_page_certifies_as_blank(self):
        pdf = self.root / "blank-and-ink.pdf"
        write_pdf(pdf, [[], [rule(70, 90, 170, 90)], [label(35, 100, "Visible content")]])
        blank = prove_blank(pdf, 1)
        self.assertEqual(blank["physical_page"], 1)
        self.assertEqual(len(blank["poppler_rgb_sha256"]), 64)
        self.assertEqual(len(blank["pdfium_rgb_sha256"]), 64)
        for n in (2, 3, 4):
            self.assertIsNone(prove_blank(pdf, n))


class EditionInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.edition = self.root / ".cache/fund-terms-step2/budget-substitutions/edition"
        self.edition.mkdir(parents=True)
        self.step1 = self.root / ".cache/fund-terms-step1/batch"
        self.raw = self.step1 / "balanced/source.pdf"
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(b"original PDF bytes")
        self.source = sha(self.raw.read_bytes())
        self.cache_key = "a" * 64
        self.out = self.root / "results"
        root = patch.object(batch, "REPO_ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        recover = patch.object(batch.api, "recover_pdf_page", side_effect=self.recovered)
        self.recover = recover.start()
        self.addCleanup(recover.stop)

    def recovered(self, raw, page, text):
        return {"status": "ready", "markdown": f"<table>{text}</table>",
                "provenance": {"pdf_sha256": sha(Path(raw).read_bytes()), "physical_page": page,
                               "local_text_sha256": sha(text.encode())}}

    def write_edition(self, link, *, resolved_path=None, pages=(2,), **page_overrides):
        if resolved_path is None:
            resolved_path = str(self.raw.relative_to(self.root))
        source = {"sha256": self.source, "local_path": "balanced/source.pdf", "text_link": link}
        doc = {"source_sha256": self.source, "cache_key": self.cache_key, "resolved_path": resolved_path}
        queue = [{"source_sha256": self.source, "page": num, "native_page": num,
                  "document_cache_key": self.cache_key, "resolved_path": resolved_path,
                  "page_text": f"pages/{self.cache_key}/p{num:04d}.txt", **page_overrides} for num in pages]
        (self.edition / "manifest.json").write_text(json.dumps({"version": 1, "documents": [source]}))
        (self.edition / "pending-pages.json").write_text(json.dumps({"documents": [doc], "pending_pdf_pages": queue}))

    def write_text(self, cache_root, text, page=2):
        path = self.edition / cache_root / "pages" / self.cache_key / f"p{page:04d}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path.resolve()

    def run_edition(self):
        return batch.run(self.edition, self.step1, self.out, workers=1)

    def test_same_sha_uses_manifest_cache_root_and_retries_missing_inputs(self):
        self.write_edition(f"../../processed/br/pages/{self.cache_key}/document.txt")
        self.write_text("../../processed/br", "Historical")
        self.assertEqual(self.run_edition()[0]["status"], "ready")
        self.recover.assert_called_once_with(str(self.raw), 2, "Historical")
        self.recover.reset_mock()

        absolute_raw = self.root / "reserve.pdf"
        absolute_raw.write_bytes(self.raw.read_bytes())
        self.write_edition(f"../processed%20reserve/pages/{self.cache_key}/document.txt",
                           resolved_path=str(absolute_raw))
        self.assertEqual(self.run_edition()[0]["reason"], "local_page_text_missing")
        self.recover.assert_not_called()
        text_path = self.write_text("../processed reserve", "Reserve")
        result = self.run_edition()[0]
        self.assertEqual(result["status"], "ready")
        self.recover.assert_called_once_with(str(absolute_raw), 2, "Reserve")
        self.assertEqual(build_markdown.local_table_page(self.out, self.source, 2, text_path),
                         "<table>Reserve</table>")
        self.recover.reset_mock()
        (self.out / "pages" / self.source / "p0002.json").unlink()
        self.assertEqual(self.run_edition()[0], result)
        self.recover.assert_not_called()
        self.assertEqual(build_markdown.local_table_page(self.out, self.source, 2, text_path),
                         "<table>Reserve</table>")
        absolute_raw.write_bytes(b"wrong PDF")
        self.assertEqual(self.run_edition()[0]["reason"], "original_pdf_sha256_mismatch")
        self.assertIsNone(build_markdown.local_table_page(self.out, self.source, 2, text_path))

    def test_falls_back_to_step1_source_and_verifies_once_for_multiple_pages(self):
        self.write_edition(f"../processed-native/pages/{self.cache_key}/document.txt",
                           resolved_path="absent.pdf", pages=(2, 3))
        self.write_text("../processed-native", "Second")
        self.write_text("../processed-native", "Third", page=3)
        with patch.object(batch.hashlib, "file_digest", wraps=hashlib.file_digest) as verify:
            self.assertEqual([r["status"] for r in self.run_edition()], ["ready", "ready"])
            verify.assert_called_once()

    def test_rejects_mismatched_cache_keys_and_page_text_paths(self):
        self.write_text("../processed-native", "Native")
        link = f"../processed-native/pages/{self.cache_key}/document.txt"
        cases = [
            (link, {"document_cache_key": "wrong"}),
            (link, {"page_text": f"pages/{self.cache_key}/p0003.txt"}),
            (link, {"page_text": f"pages/wrong/../{self.cache_key}/p0002.txt"}),
            (link.replace(self.cache_key, "wrong"), {}),
        ]
        for text_link, overrides in cases:
            with self.subTest(text_link=text_link, overrides=overrides):
                self.write_edition(text_link, **overrides)
                self.assertEqual(self.run_edition()[0]["reason"], "invalid_page_identity")
        self.recover.assert_not_called()


if __name__ == "__main__":
    unittest.main()
