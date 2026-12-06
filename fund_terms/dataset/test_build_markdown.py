import hashlib
import importlib.util
import json
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from process_local_sources import clean_text
from test_recover_pdf_tables import label, rule, write_pdf

SCRIPT = Path(__file__).with_name("build_markdown.py")
spec = importlib.util.spec_from_file_location("build_markdown", SCRIPT)
build_markdown = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = build_markdown
spec.loader.exec_module(build_markdown)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class BuildMarkdownTest(unittest.TestCase):
    def fixture(self, with_receipt=True):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        br_edition = root / "edition"
        br_queue = root / "processed" / "br" / "queue.json"
        us_queue = root / "processed" / "us" / "queue.json"
        us_manifest = root / "inputs" / "us-working" / "manifest.json"
        source_pdf = root / "batch" / "fund.pdf"
        source_pdf.parent.mkdir(parents=True)
        source_pdf.write_bytes(b"%PDF-test-fixture")
        br_sha, us_sha = digest(source_pdf.read_bytes()), digest(b"<html>native source</html>")
        us_source = root / "batch" / "form.htm"
        us_source.write_bytes(b"<html>native source</html>")
        key, source_id = "cache-br", "DOC-001.pdf"
        br_text = root / "processed" / "br archive" / "pages" / key / "p0001.txt"
        br_text.parent.mkdir(parents=True)
        br_text.write_text("local section", encoding="utf-8")
        pending = {"pending_pdf_pages": [{"source_sha256": br_sha, "source_id": source_id,
                                           "page": 1, "native_page": 1, "document_cache_key": key,
                                           "page_text": f"pages/{key}/p0001.txt"}]}
        put_json(br_edition / "manifest.json", {"documents": [{"sha256": br_sha, "document_id": source_id,
                                                                   "text_link": "../processed/br%20archive/pages/cache-br/p0001.txt"}]})
        put_json(br_edition / "pending-pages.json", pending)
        put_json(br_queue, {"documents": [{"country": "BR", "source_sha256": br_sha, "source_id": source_id,
                                            "resolved_path": str(source_pdf), "format": "pdf", "page_count": 1,
                                            "cache_key": key}]})
        us_cache = us_queue.parent / "pages" / "cache-us" / "document.txt"
        us_cache.parent.mkdir(parents=True)
        us_cache.write_text("US native text", encoding="utf-8")
        put_json(us_manifest, {"documents": [{"sha256": us_sha, "document_id": "0001-24-000001", "format": "htm"}]})
        put_json(us_queue, {"documents": [{"country": "US", "source_sha256": us_sha, "source_id": "0001-24-000001",
                                            "resolved_path": str(us_source), "format": "html", "cache_key": "cache-us",
                                            "text_path": "pages/cache-us/document.txt"}]})
        fc_root = root / "firecrawl"
        db = fc_root / "run.sqlite3"
        fc_root.mkdir()
        conn = sqlite3.connect(db)
        conn.executescript("CREATE TABLE attempt(id TEXT PRIMARY KEY,status TEXT,upload_sha TEXT,charged INTEGER); CREATE TABLE page(sha TEXT,physical INTEGER,markdown_sha TEXT,attempt TEXT);")
        if with_receipt:
            md = b"| col |\n|---|\n| data |"
            md_sha = digest(md)
            upload_sha = digest(b"standalone one-page upload")
            conn.execute("INSERT INTO attempt VALUES('opaque-ledger-attempt-9','complete',?,1)", (upload_sha,))
            conn.execute("INSERT INTO page VALUES(?,?,?,?)", (br_sha, 1, md_sha, "opaque-ledger-attempt-9"))
            put_json(fc_root / "pages" / br_sha / "p0001.json", {
                "approved_queue_sha256": digest((br_edition / "pending-pages.json").read_bytes()),
                "source_sha256": br_sha, "physical_page": 1, "source_id": source_id,
                "upload_sha256": upload_sha, "attempt": "opaque-ledger-attempt-9",
                "firecrawl_parse_id": "fc-parse-uuid-7f91", "markdown_sha256": md_sha})
            (fc_root / "pages" / br_sha / "p0001.md").write_bytes(md)
        conn.commit()
        conn.close()
        args = types.SimpleNamespace(br_edition=br_edition, br_queue=br_queue, us_manifest=us_manifest,
                                     us_queue=us_queue, firecrawl_db=db, firecrawl_root=fc_root,
                                     batch_root=root / "batch", step1_root=root / "batch", step2_root=root,
                                     out=root / "out")
        tmp.cleanup = tmp.cleanup
        return tmp, args, br_sha

    def test_receipt_rejects_attempt_upload_and_parse_id_swaps(self):
        tmp, args, br_sha = self.fixture()
        self.addCleanup(tmp.cleanup)
        receipt = args.firecrawl_root / "pages" / br_sha / "p0001.json"
        original = json.loads(receipt.read_text(encoding="utf-8"))
        for field, wrong in (("attempt", "fc-parse-uuid-7f91"),
                             ("upload_sha256", br_sha), ("firecrawl_parse_id", ""),
                             ("source_sha256", digest(b"different source"))):
            changed = dict(original, **{field: wrong})
            put_json(receipt, changed)
            self.assertEqual(build_markdown.receipt_pages(args.firecrawl_db, args.firecrawl_root,
                                                           original["approved_queue_sha256"]), {})
        put_json(receipt, original)
        receipts = build_markdown.receipt_pages(args.firecrawl_db, args.firecrawl_root,
                                                  original["approved_queue_sha256"])
        self.assertIn((br_sha, 1), receipts)

    def apis(self):
        native = types.ModuleType("markdown_native")
        native.render_native = lambda path, fmt: Path(path).read_text(encoding="utf-8")
        pdf = types.ModuleType("markdown_pdf")
        pdf.merge_pdf_page = lambda local, fc, *, source_pdf_path, source_page: local + "\n\n" + fc
        return patch.dict(sys.modules, {"markdown_native": native, "markdown_pdf": pdf})

    def test_pdf_merge_receives_verified_original_and_physical_page(self):
        tmp, args, br_sha = self.fixture()
        self.addCleanup(tmp.cleanup)
        source_pdf = args.batch_root / "fund.pdf"
        calls = []
        with self.apis():
            pdf = sys.modules["markdown_pdf"]
            def capture(local, remote, *, source_pdf_path, source_page):
                calls.append((source_pdf_path, source_page))
                return local + "\n\n" + remote
            pdf.merge_pdf_page = capture
            result = build_markdown.build(args)
        self.assertEqual(result["incomplete"], 0)
        self.assertEqual(calls, [(source_pdf, 1)])
        self.assertEqual(digest(source_pdf.read_bytes()), br_sha)

    def test_ready_corpus_has_one_stable_markdown_per_filing(self):
        tmp, args, br_sha = self.fixture()
        self.addCleanup(tmp.cleanup)
        with self.apis():
            first = build_markdown.build(args)
            br_file = args.out / "filings" / f"br-DOC-001.pdf-{br_sha[:12]}.md"
            before = br_file.read_bytes()
            second = build_markdown.build(args)
        self.assertEqual((first["ready"], first["incomplete"]), (2, 0))
        self.assertEqual(before, br_file.read_bytes())
        self.assertEqual(first["filings"][0]["markdown_sha256"], second["filings"][0]["markdown_sha256"])
        self.assertIn("| data |", br_file.read_text(encoding="utf-8"))

    def test_loaded_renderer_revision_and_merger_code_change_cache_fingerprint(self):
        tmp, args, _ = self.fixture()
        self.addCleanup(tmp.cleanup)
        with self.apis():
            modules = sys.modules
            build_markdown.build(args)
            native = modules["markdown_native"]
            pdf = modules["markdown_pdf"]
            status_file = next((args.out / "status").glob("us-*.json"))
            first = json.loads(status_file.read_text())["input_fingerprint"]
            md_file = args.out / json.loads(status_file.read_text())["markdown"]
            artifact = md_file.read_bytes()
            native.RENDERER_REVISION = "changed-native-renderer"
            build_markdown.build(args)
            second = json.loads(status_file.read_text())["input_fingerprint"]
            self.assertNotEqual(first, second)
            self.assertEqual(artifact, md_file.read_bytes())
            native.RENDERER_REVISION = "changed-native-renderer"
            pdf.merge_pdf_page = lambda local, remote, **kwargs: local + "\nchanged\n" + remote
            build_markdown.build(args)
            third = json.loads(status_file.read_text())["input_fingerprint"]
        self.assertNotEqual(second, third)

    def test_main_accepts_documented_cli_flags_and_resolves_roots(self):
        tmp, args, _ = self.fixture()
        self.addCleanup(tmp.cleanup)
        argv = ["--br-edition", str(args.br_edition), "--br-queue", str(args.br_queue),
                "--us-manifest", str(args.us_manifest), "--us-queue", str(args.us_queue),
                "--firecrawl-db", str(args.firecrawl_db), "--firecrawl-root", str(args.firecrawl_root),
                "--step1-root", str(args.step1_root), "--step2-root", str(args.step2_root),
                "--out", str(args.out)]
        with self.apis(), redirect_stdout(StringIO()):
            code = build_markdown.main(argv)
        self.assertEqual(code, 0)
        summary = json.loads((args.out / "status.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["ready"], summary["incomplete"]), (2, 0))

    def test_real_cli_renders_original_html_and_docx_tables_not_flat_cache(self):
        tmp, args, _ = self.fixture()
        self.addCleanup(tmp.cleanup)
        import zipfile
        html_path = args.step1_root / "form.htm"
        html_bytes = b"<h1>Terms</h1><table><thead><tr><th>Class</th><th>Fee</th></tr></thead><tbody><tr><td>Class A</td><td>0.75%</td></tr></tbody></table><p>(1) Subject to availability.</p>"
        html_path.write_bytes(html_bytes)
        flat = args.us_queue.parent / "pages" / "cache-us" / "document.txt"
        flat.write_text("Terms Class A 0.75%", encoding="utf-8")
        us_manifest = json.loads(args.us_manifest.read_text(encoding="utf-8"))
        us_queue = json.loads(args.us_queue.read_text(encoding="utf-8"))
        html_sha = digest(html_bytes)
        us_manifest["documents"][0].update(sha256=html_sha, format="html")
        us_queue["documents"][0].update(source_sha256=html_sha, format="html")

        docx_path = args.step1_root / "terms.docx"
        document = b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Minimum</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>$1,000</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'
        with zipfile.ZipFile(docx_path, "w") as archive:
            archive.writestr("word/document.xml", document)
        docx_sha = digest(docx_path.read_bytes())
        us_manifest["documents"].append({"sha256": docx_sha, "document_id": "WORD-2", "format": "docx"})
        us_queue["documents"].append({"country": "US", "source_sha256": docx_sha, "source_id": "WORD-2",
                                       "resolved_path": str(docx_path), "format": "docx", "cache_key": "flat-docx",
                                       "text_path": "pages/flat-docx/document.txt"})
        put_json(args.us_manifest, us_manifest)
        put_json(args.us_queue, us_queue)
        sys.path.insert(0, str(SCRIPT.parent))
        import markdown_pdf
        argv = ["--br-edition", str(args.br_edition), "--br-queue", str(args.br_queue),
                "--us-manifest", str(args.us_manifest), "--us-queue", str(args.us_queue),
                "--firecrawl-db", str(args.firecrawl_db), "--firecrawl-root", str(args.firecrawl_root),
                "--step1-root", str(args.step1_root), "--step2-root", str(args.step2_root), "--out", str(args.out)]
        with patch.object(markdown_pdf, "merge_pdf_page", lambda local, remote, **kwargs: local + "\n\n" + remote), \
             patch.dict(sys.modules, {"markdown_pdf": markdown_pdf}), redirect_stdout(StringIO()):
            code = build_markdown.main(argv)
        self.assertEqual(code, 0, json.loads((args.out / "status.json").read_text(encoding="utf-8")))
        outputs = list((args.out / "filings").glob("us-*.md"))
        html_out = next(p for p in outputs if "0001-24-000001" in p.name)
        docx_out = next(p for p in outputs if "WORD-2" in p.name)
        html_md, docx_md = html_out.read_text(), docx_out.read_text()
        self.assertIn("| Class | Fee |", html_md)
        self.assertIn("| Class A | 0.75% |", html_md)
        self.assertIn("(1) Subject to availability.", html_md)
        self.assertNotIn("Terms Class A 0.75%", html_md)
        self.assertIn("<td>Minimum</td><td>$1,000</td>", docx_md)
        status_file = next((args.out / "status").glob("us-*.json"))
        status_before = json.loads(status_file.read_text(encoding="utf-8"))
        previous = status_before["input_fingerprint"]
        stable_file = args.out / status_before["markdown"]
        old_bytes = stable_file.read_bytes()
        import markdown_native
        old_render = markdown_native.render_native
        changed_render = lambda path, fmt: old_render(path, fmt) + "\n\nRenderer changed."
        with patch.object(markdown_native, "RENDERER_REVISION", "test-native-revision"), \
             patch.object(markdown_native, "render_native", changed_render), \
             patch.object(markdown_pdf, "merge_pdf_page", lambda local, remote, **kwargs: local + "\n\n" + remote), \
             patch.dict(sys.modules, {"markdown_native": markdown_native, "markdown_pdf": markdown_pdf}), redirect_stdout(StringIO()):
            self.assertEqual(build_markdown.main(argv), 0)
            changed_status = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertNotEqual(previous, changed_status["input_fingerprint"])
            self.assertNotEqual(old_bytes, stable_file.read_bytes())
            changed_bytes = stable_file.read_bytes()
            self.assertIn(b"Renderer changed.", changed_bytes)
            self.assertEqual(build_markdown.main(argv), 0)
            self.assertEqual(changed_bytes, stable_file.read_bytes())

    def test_missing_receipt_is_pending_and_never_ready(self):
        tmp, args, _ = self.fixture(with_receipt=False)
        self.addCleanup(tmp.cleanup)
        with self.apis():
            result = build_markdown.build(args)
        br_status = next(s for s in result["filings"] if s["key"].startswith("BR:"))
        self.assertEqual(br_status["status"], "incomplete")
        self.assertNotIn("markdown", br_status)
        self.assertTrue((args.out / br_status["status_file"]).is_file())
        self.assertEqual(result["ready"], 1)

    def test_merge_rejection_is_recorded_at_page_level(self):
        tmp, args, _ = self.fixture()
        self.addCleanup(tmp.cleanup)
        with self.apis():
            native = sys.modules["markdown_native"]
            pdf = sys.modules["markdown_pdf"]
            native.render_native = lambda _path, _fmt: ""
            def reject_empty(local, _firecrawl, **kwargs):
                if not local:
                    raise ValueError("local text is empty or table-only")
                return local
            pdf.merge_pdf_page = reject_empty
            result = build_markdown.build(args)
        br_status = next(s for s in result["filings"] if s["key"].startswith("BR:"))
        self.assertEqual(br_status["status"], "incomplete")
        self.assertEqual(br_status["pages"][0]["status"], "blocked")
        self.assertEqual(br_status["pages"][0]["reason"], "local text is empty or table-only")

    def test_rejected_paid_merge_can_use_verified_source_grid(self):
        import recover_pdf_tables

        tmp, args, source_sha = self.fixture()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        args.local_tables = root / "local-tables"
        text_path = root / "processed" / "br archive" / "pages" / "cache-br" / "p0001.txt"
        text_sha = digest(text_path.read_bytes())
        native_markdown = b"<p>Local source note.</p>\n<table><tr><td>42%</td></tr></table>"
        native_sha = digest(native_markdown)
        stem = args.local_tables / "pages" / source_sha / "p0001"
        put_json(stem.with_suffix(".json"), {
            "status": "ready", "source_sha256": source_sha, "page": 1,
            "local_text_sha256": text_sha, "markdown_sha256": native_sha,
            "algorithm": {"revision": recover_pdf_tables.REVISION,
                          "sha256": digest(Path(recover_pdf_tables.__file__).read_bytes())},
            "provenance": {"pdf_sha256": source_sha, "physical_page": 1, "local_text_sha256": text_sha},
        })
        stem.with_suffix(".md").write_bytes(native_markdown)

        def reject_paid(*_args, **_kwargs):
            raise ValueError("paid table alignment rejected")

        with self.apis():
            sys.modules["markdown_pdf"].merge_pdf_page = reject_paid
            first = build_markdown.build(args)
            found = next(s for s in first["filings"] if s["key"] == f"BR:{source_sha}")
            self.assertEqual(found["status"], "ready")
            self.assertEqual(found["pages"][0], {
                "page": 1, "status": "ready", "route": "local_source_structured_table",
                "local_table_markdown_sha256": native_sha, "paid_merge_rejection": "paid table alignment rejected",
            })
            self.assertIn(native_markdown, (args.out / found["markdown"]).read_bytes())
            self.assertNotIn(b"| data |", (args.out / found["markdown"]).read_bytes())

            stem.with_suffix(".md").write_bytes(native_markdown.replace(b"42%", b"43%"))
            args.out = root / "rejected-output"
            second = build_markdown.build(args)
            found = next(s for s in second["filings"] if s["key"] == f"BR:{source_sha}")
            self.assertEqual(found["status"], "incomplete")
            self.assertEqual(found["pages"][0]["reason"], "paid table alignment rejected")

    def real_pdf_fixture(self, pages, queued):
        tmp, args, _ = self.fixture(with_receipt=False)
        self.addCleanup(tmp.cleanup)
        pdf = args.step1_root / "fund.pdf"
        write_pdf(pdf, pages)
        source_sha = digest(pdf.read_bytes())
        for path, changes in (
            (args.br_edition / "manifest.json", {"sha256": source_sha}),
            (args.br_queue, {"source_sha256": source_sha, "page_count": len(pages)}),
        ):
            data = json.loads(path.read_bytes())
            data["documents"][0].update(changes)
            put_json(path, data)
        path = args.br_edition / "pending-pages.json"
        anchor = json.loads(path.read_bytes())["pending_pdf_pages"][0]
        put_json(path, {"pending_pdf_pages": [
            dict(anchor, source_sha256=source_sha, page=n, native_page=n, page_text=f"pages/cache-br/p{n:04d}.txt")
            for n in queued
        ]})
        page_dir = Path(tmp.name) / "processed" / "br archive" / "pages" / "cache-br"
        layout = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], encoding="utf-8")
        for n, page in enumerate(layout.split("\f")[:len(pages)], 1):
            (page_dir / f"p{n:04d}.txt").write_bytes((clean_text(page) + "\n").encode("utf-8"))
        args.fixed_width_proofs = Path(tmp.name) / "proofs"
        put_json(args.fixed_width_proofs / "proof-report.json", {"fixture": "synthetic coordinate layout verification"})
        return args, source_sha, page_dir

    def proof_entry(self, args, source_sha, n, text_path, layout):
        path = f"layouts/{source_sha}/p{n:04d}.txt"
        artifact = args.fixed_width_proofs / path
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(layout)
        return {
            "source_sha256": source_sha, "physical_page": n,
            "local_text_sha256": digest(text_path.read_bytes()),
            "draft_layout_sha256": digest(layout),
            "pdfium_word_coordinates_sha256": digest(b"synthetic coordinate evidence"),
            "verdict": "verified_coordinate_layout", "layout": path,
        }

    def pin_proofs(self, args, pages):
        root = args.fixed_width_proofs
        manifest = {
            "schema": "source-verified-fixed-width-v1",
            "proof_report_sha256": digest((root / "proof-report.json").read_bytes()),
            "pages": pages,
        }
        put_json(root / "manifest.json", manifest)
        args.fixed_width_proof_sha256 = digest((root / "manifest.json").read_bytes())
        return manifest

    def test_fixed_width_cli_mixed_filing_preserves_literal_layout_and_priority(self):
        from recover_pdf_edition import _work

        grid = [
            *(rule(60, y, 300, y) for y in (80, 106, 132, 158)),
            *(rule(x, 80, x, 158) for x in (60, 180, 300)),
            label(70, 96, "Fund", True), label(190, 96, "Rate", True),
            label(70, 122, "Class A"), label(190, 122, "1,25%"),
            label(70, 148, "Class B"), label(190, 148, "2,50%"),
        ]
        args, source_sha, texts = self.real_pdf_fixture([
            [label(40, 40, "Native introduction")],
            [label(40, 40, "Rate"), label(160, 40, "1,25%"),
             label(40, 60, "`````"), label(40, 80, "<table>  *literal*   | value |")],
            grid, grid,
        ], queued=(2, 3, 4))
        exact_layout = b"\r\n     Rate       1,25%  \r\n`````\r\n  <table>  *literal*   | value |\r\n\r\n"
        entries = [self.proof_entry(args, source_sha, n, texts / f"p{n:04d}.txt",
                                    exact_layout if n == 2 else (texts / f"p{n:04d}.txt").read_bytes())
                   for n in (4, 3, 2, 1)]
        manifest = self.pin_proofs(args, entries)
        args.local_tables = args.step2_root / "local-tables"
        pending = args.br_edition / "pending-pages.json"
        page = json.loads(pending.read_bytes())["pending_pdf_pages"][1]
        result = _work((page, str(args.step1_root / "fund.pdf"), str(texts / "p0003.txt"), str(args.local_tables)))
        self.assertEqual(result["status"], "ready", result["reason"])

        md = b"| Fund | Rate |\n|---|---|\n| Class A | 1,25% |\n| Class B | 2,50% |"
        with closing(sqlite3.connect(args.firecrawl_db)) as conn, conn:
            for n, payload in ((2, b"Rate 1,25%"), (4, md)):
                attempt = f"test-attempt-{n}"
                upload_sha = digest(f"synthetic paid upload {n}".encode())
                conn.execute("INSERT INTO attempt VALUES(?,'complete',?,1)", (attempt, upload_sha))
                conn.execute("INSERT INTO page VALUES(?,?,?,?)", (source_sha, n, digest(payload), attempt))
                stem = args.firecrawl_root / "pages" / source_sha / f"p{n:04d}"
                put_json(stem.with_suffix(".json"), {
                    "approved_queue_sha256": digest(pending.read_bytes()), "source_sha256": source_sha,
                    "physical_page": n, "source_id": "DOC-001.pdf", "upload_sha256": upload_sha,
                    "attempt": attempt, "firecrawl_parse_id": f"test-parse-{n}", "markdown_sha256": digest(payload),
                })
                stem.with_suffix(".md").write_bytes(payload)
        options = ("br_edition", "br_queue", "us_manifest", "us_queue", "firecrawl_db", "firecrawl_root",
                   "step1_root", "step2_root", "local_tables", "out", "fixed_width_proofs", "fixed_width_proof_sha256")
        cli = [sys.executable, str(SCRIPT)]
        for option in options:
            cli.extend(("--" + option.replace("_", "-"), str(getattr(args, option))))
        for missing in ("--fixed-width-proofs", "--fixed-width-proof-sha256"):
            i = cli.index(missing)
            result = subprocess.run(cli[:i] + cli[i + 2:], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("required together", result.stderr)
        result = subprocess.run(cli[:-1] + ["invalid-pin"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("64-character hexadecimal", result.stderr)
        result = subprocess.run(cli, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads((args.out / "status.json").read_bytes())
        filing = summary["filings"][0]
        self.assertEqual((summary["ready"], summary["incomplete"]), (2, 0))
        self.assertEqual([p["route"] for p in filing["pages"]],
                         ["native", "local_source_verified_fixed_width", "local_source_structured_table", "paid_firecrawl"])
        self.assertEqual(filing["pages"][1]["fixed_width_proof"], {
            **entries[2], "manifest_sha256": args.fixed_width_proof_sha256,
            "proof_report_sha256": manifest["proof_report_sha256"],
        })
        self.assertIn("NO_TABLE_CONTENT_MISMATCH", filing["pages"][1]["paid_merge_rejection"])
        rendered = (args.out / filing["markdown"]).read_bytes()
        self.assertTrue(rendered.startswith(f"<!-- BR | DOC-001.pdf | {source_sha} -->".encode()))
        markers = [f"<!-- DOC-001.pdf page {n} -->".encode() for n in range(1, 5)]
        self.assertEqual([rendered.index(marker) for marker in markers],
                         sorted(rendered.index(marker) for marker in markers))
        self.assertEqual(rendered.split(markers[1])[1].split(markers[2])[0],
                         b"\n\n**Source-verified fixed-width transcription**\n\n``````\n"
                         + exact_layout + b"``````\n\n---\n\n")
        self.assertIn(md, rendered)
        self.assertIn("<table>", rendered.split(markers[2])[1].decode())
        self.assertIn("Source-verified fixed-width transcription (2)", (args.out / "index.md").read_text())

    def test_fixed_width_proofs_require_the_same_pending_source_and_page(self):
        args, source_sha, texts = self.real_pdf_fixture(
            [[label(40, 40, "First source page")], [label(40, 40, "Second source page")]], queued=(1, 2))
        first = self.proof_entry(args, source_sha, 1, texts / "p0001.txt", b"First    source page")
        second = self.proof_entry(args, source_sha, 2, texts / "p0002.txt", b"Second    source page")
        wrong_source = self.proof_entry(args, digest(b"other source"), 2, texts / "p0002.txt", b"Second    source page")
        wrong_page = self.proof_entry(args, source_sha, 3, texts / "p0002.txt", b"Second    source page")
        for entries in ([first], [first, wrong_source], [first, wrong_page]):
            self.pin_proofs(args, entries)
            filing = build_markdown.build(args)["filings"][0]
            self.assertEqual(filing["status"], "incomplete")
            self.assertNotIn("markdown", filing)
            self.assertEqual([p["route"] for p in filing["pages"]], ["local_source_verified_fixed_width", "pending"])
        self.pin_proofs(args, [first, second])
        filing = build_markdown.build(args)["filings"][0]
        text = (args.out / filing["markdown"]).read_bytes()
        self.assertIn(b"```\nSecond    source page\n```", text)

        queue = json.loads(args.br_queue.read_bytes())
        queue["documents"][0]["page_count"] = 3
        put_json(args.br_queue, queue)
        pending_path = args.br_edition / "pending-pages.json"
        pending = json.loads(pending_path.read_bytes())
        pending["pending_pdf_pages"].append(dict(pending["pending_pdf_pages"][1],
                                                 page=3, native_page=3, page_text="pages/cache-br/p0003.txt"))
        put_json(pending_path, pending)
        (texts / "p0003.txt").write_bytes((texts / "p0002.txt").read_bytes())
        self.pin_proofs(args, [first, second, wrong_page])
        filing = build_markdown.build(args)["filings"][0]
        self.assertEqual(filing["status"], "incomplete")
        self.assertIn("PDF page count", filing["pages"][2]["fixed_width_proof_rejection"])

    def test_fixed_width_tampering_invalidates_previously_ready_output(self):
        args, source_sha, texts = self.real_pdf_fixture([[label(40, 40, "Rate 1,25%")]], queued=(1,))
        text_path = texts / "p0001.txt"
        entry = self.proof_entry(args, source_sha, 1, text_path, b"    Rate      1,25% \n")
        self.pin_proofs(args, [entry])
        root = args.fixed_width_proofs
        layout = root / entry["layout"]
        for path, message in ((root / "manifest.json", "manifest SHA-256"),
                              (root / "proof-report.json", "report SHA-256"),
                              (layout, "layout SHA-256"), (text_path, "local page text SHA-256")):
            with self.subTest(path=path):
                ready = build_markdown.build(args)["filings"][0]
                output = args.out / ready["markdown"]
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                summary = build_markdown.build(args)
                filing = summary["filings"][0]
                self.assertEqual(filing["status"], "incomplete")
                self.assertFalse(output.exists())
                reason = (summary["fixed_width_proofs"].get("rejection")
                          or filing["pages"][0]["fixed_width_proof_rejection"])
                self.assertIn(message, reason)
                path.write_bytes(original)
        for path in (root / "manifest.json", root / "proof-report.json", root / "layouts", layout, root):
            with self.subTest(symlink=path):
                ready = build_markdown.build(args)["filings"][0]
                target = path.with_name(path.name + ".moved")
                path.rename(target)
                path.symlink_to(target, target_is_directory=target.is_dir())
                self.assertEqual(build_markdown.build(args)["filings"][0]["status"], "incomplete")
                self.assertFalse((args.out / ready["markdown"]).exists())
                path.unlink()
                target.rename(path)

        original = build_markdown.build(args)["filings"][0]
        # Repinning evidence alone invalidates the input fingerprint, even if the rendered bytes are identical.
        self.pin_proofs(args, [dict(entry, pdfium_word_coordinates_sha256=digest(b"updated evidence"))])
        repinned = build_markdown.build(args)["filings"][0]
        self.assertNotEqual(repinned["input_fingerprint"], original["input_fingerprint"])
        self.assertEqual(repinned["markdown_sha256"], original["markdown_sha256"])
        self.assertEqual(build_markdown.build(args)["filings"][0], repinned)
        del args.fixed_width_proofs, args.fixed_width_proof_sha256
        summary = build_markdown.build(args)
        self.assertNotIn("fixed_width_proofs", summary)
        self.assertEqual(summary["filings"][0]["pages"][0]["route"], "pending")
        self.assertFalse((args.out / repinned["markdown"]).exists())

    def test_fixed_width_manifest_rejects_unsafe_paths_duplicate_keys_and_malformed_hashes(self):
        args, source_sha, texts = self.real_pdf_fixture([[label(40, 40, "Source page")]], queued=(1,))
        entry = self.proof_entry(args, source_sha, 1, texts / "p0001.txt", b"Source    page")
        cases = [([entry, entry], "duplicate fixed-width proof page"),
                 ([dict(entry, layout="./" + entry["layout"])], "noncanonical"),
                 ([dict(entry, layout="../" + entry["layout"])], "noncanonical"),
                 ([dict(entry, layout=str(args.fixed_width_proofs / entry["layout"]))], "noncanonical"),
                 ([dict(entry, physical_page=True)], "identity or verdict"),
                 ([dict(entry, verdict="held")], "identity or verdict")]
        for field in ("source_sha256", "local_text_sha256", "draft_layout_sha256", "pdfium_word_coordinates_sha256"):
            cases.append(([dict(entry, **{field: "g" * 64})], "page SHA-256"))
        for entries, reason in cases:
            with self.subTest(entries=entries):
                self.pin_proofs(args, entries)
                summary = build_markdown.build(args)
                self.assertEqual(summary["filings"][0]["status"], "incomplete")
                self.assertIn(reason, summary["fixed_width_proofs"]["rejection"])
        self.pin_proofs(args, [entry])
        path = args.fixed_width_proofs / "manifest.json"
        duplicate = path.read_bytes().replace(b'"physical_page": 1', b'"physical_page": 2, "physical_page": 1')
        path.write_bytes(duplicate)
        args.fixed_width_proof_sha256 = digest(duplicate)
        summary = build_markdown.build(args)
        self.assertEqual(summary["filings"][0]["status"], "incomplete")
        self.assertIn("duplicate fixed-width manifest field", summary["fixed_width_proofs"]["rejection"])


if __name__ == "__main__":
    unittest.main()
