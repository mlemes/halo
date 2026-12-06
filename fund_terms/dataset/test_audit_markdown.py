import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import audit_markdown

SCRIPT = Path(__file__).with_name("audit_markdown.py")


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class AuditMarkdownTest(unittest.TestCase):
    def test_numeric_multiset_detects_dropped_percent_and_changed_amount(self):
        ref = "Management fee 1.25% and commitment $1,000,000."
        self.assertEqual(audit_markdown.tokens(ref) - audit_markdown.tokens("Management fee 1.25 and commitment $900,000."),
                         {"1.25%": 1, "$1,000,000": 1})

    def test_native_html_soft_wrap_keeps_values_within_the_same_flow(self):
        def counted(value):
            return audit_markdown.tokens(audit_markdown.extract_markdown_text(value, html_soft_wrap=True))

        self.assertEqual(counted("398 basis\npoints"), {"398basispoints": 1})
        self.assertEqual(counted("<td>$\t\n<font>0.79</font></td>"), {"$0.79": 1})
        for boundary in ("<br>", "\n\n", "  \n", "\\\n", "</td><td>", "</p><p>"):
            with self.subTest(boundary=boundary):
                self.assertEqual(counted(f"10{boundary}percent"), {"10": 1})
        self.assertEqual(counted("<pre>$\n100</pre>"), {"100": 1})

    def test_verified_html_rows_keep_labeled_amounts_and_boundaries(self):
        source = b"""<table><tr><th>Label</th><th>Rate</th><th>Net amount</th><th>Waiver</th></tr>
        <tr><td>Class A</td><td>0.75
            <span> %</span></td><td>$
            <b>1,979.76</b></td><td>$(10.22)</td></tr>
        <tr><td>Class B</td><td>10<br>%</td><td>$</td><td>20</td></tr></table>
        <p>Offer: June 14, 2019, for 10 <em> percent</em>.</p>"""
        good = (
            "| Label | Rate | Net amount | Waiver |\n| --- | --- | --- | --- |\n"
            "| Class A | 0.75% | $1,979.76 | $(10.22) |\n"
            "| Class B | 10<br>% | $ | 20 |\n\nOffer: June 14, 2019, for 10\npercent."
        )
        examples = [
            (good, None),
            (good.replace("$1,979.76", "$1,979.67"), "numeric token attrition"),
            (good.replace("$(10.22)", "$10.22"), "numeric token attrition"),
            (good.replace("$1,979.76 | $(10.22)", "$(10.22) | $1,979.76"), "numeric table row mismatch"),
            (good.replace("10<br>%", "10%"), "numeric table row mismatch"),
            (good.replace("$ | 20", " | $20"), "numeric table row mismatch"),
            (good.replace("for 10\npercent", "for 10\n\npercent"), "numeric token attrition"),
            (good.replace("June 14", "June 15"), "numeric token attrition"),
        ]
        for md, reason in examples:
            with self.subTest(markdown=md):
                tmp, args, _ = self._raw_fixture(raw_bytes=source, md_body=md.encode())
                with tmp:
                    row = audit_markdown.audit(args)["records"][0]
                    if reason is None:
                        self.assertEqual(row["status"], "pass", row["reasons"])
                    else:
                        self.assertTrue(any(r.startswith(reason) for r in row["reasons"]), row)
                        if " | $1,979.76 |\n" in md:
                            self.assertFalse(any(r.startswith("numeric token attrition") for r in row["reasons"]))

    def fixture(self, md=b"<!-- BR | DOC-1 | {sha} -->\n\nFee 1.25%."):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        br = root / "br"
        br.mkdir()
        source_sha = "a" * 64
        text_path = root / "cache" / "pages" / "key" / "document.txt"
        text_path.parent.mkdir(parents=True)
        text_path.write_text("Fee 1.25%.", encoding="utf-8")
        source = {"sha256": source_sha, "document_id": "DOC-1", "format": "html"}
        queue = {"source_sha256": source_sha, "source_id": "DOC-1", "format": "html", "cache_key": "key", "text_path": "pages/key/document.txt"}
        put(br / "manifest.json", {"documents": [source]})
        put(br / "pending-pages.json", {"documents": []})
        put(root / "us-manifest.json", {"documents": []})
        put(root / "br-queue.json", {"documents": [queue]})
        put(root / "us-queue.json", {"documents": []})
        output = root / "output"
        (output / "filings").mkdir(parents=True)
        body = md.replace(b"{sha}", source_sha.encode())
        (output / "filings" / "x.md").write_bytes(body)
        put(output / "status.json", {"filings": [{"status": "ready", "country": "BR", "source_sha256": source_sha,
             "source_id": "DOC-1", "markdown": "filings/x.md", "markdown_sha256": hashlib.sha256(body).hexdigest()}]})
        args = type("Args", (), {"out_dir": output, "br_edition": br, "us_manifest": root / "us-manifest.json",
              "br_queue": root / "br-queue.json", "us_queue": root / "us-queue.json", "step2_root": root / "cache",
              "report": root / "audit.json", "seed": 31, "per_stratum": 1})()
        return tmp, args

    def test_sha_mismatch_is_flagged_and_sample_is_repeatable(self):
        tmp, args = self.fixture()
        self.addCleanup(tmp.cleanup)
        first = audit_markdown.audit(args)
        second = audit_markdown.audit(args)
        self.assertEqual(first["first_review_sample"], second["first_review_sample"])
        self.assertEqual(first["counts"]["pass"], 1)
        path = args.out_dir / "filings" / "x.md"
        path.write_text(path.read_text() + " altered", encoding="utf-8")
        changed = audit_markdown.audit(args)
        self.assertEqual(changed["counts"]["flagged"], 1)
        self.assertIn("Markdown file SHA mismatch", changed["records"][0]["reasons"])

    def test_dropped_percent_is_flagged(self):
        tmp, args = self.fixture(b"<!-- BR | DOC-1 | {sha} -->\n\nFee 1.25.")
        self.addCleanup(tmp.cleanup)
        result = audit_markdown.audit(args)
        self.assertTrue(any("numeric token attrition" in x for x in result["records"][0]["reasons"]))

    def test_host_cli_consumes_explicit_output_directory(self):
        tmp, args = self.fixture()
        self.addCleanup(tmp.cleanup)
        result = subprocess.run([sys.executable, str(SCRIPT), "--out-dir", str(args.out_dir),
            "--br-edition", str(args.br_edition), "--br-queue", str(args.br_queue),
            "--us-manifest", str(args.us_manifest), "--us-queue", str(args.us_queue),
            "--step2-root", str(args.step2_root), "--report", str(args.report)],
            text=True, capture_output=True, check=True)
        self.assertIn('"pass": 1', result.stdout)
        self.assertTrue(args.report.is_file())

    def test_real_aggregate_schema_counts_pending_separately_and_reads_status_file(self):
        tmp, args = self.fixture()
        self.addCleanup(tmp.cleanup)
        output = args.out_dir
        ready = json.loads((output / "status.json").read_text())['filings'][0]
        ready.update({"key": "BR:" + "a" * 64, "status_file": "status/br-" + "a" * 64 + ".json"})
        (output / "status").mkdir()
        put(output / ready["status_file"], {k: ready[k] for k in ("status", "source_sha256", "source_id", "markdown", "markdown_sha256")})
        put(output / "status.json", {"schema": "incremental-filing-markdown-v1", "ready": 1, "incomplete": 1,
             "filings": [ready, {"key": "US:" + "b" * 64, "status": "incomplete", "reason": "awaiting pages",
                                  "status_file": "status/us-" + "b" * 64 + ".json"}]})
        result = audit_markdown.audit(args)
        self.assertEqual(result["counts"]["pass"], 1)
        self.assertEqual(result["counts"]["flagged"], 0)
        self.assertEqual(result["counts"]["waiting"], 1)
        self.assertEqual(result["counts"]["ready_audited"], 1)

    def test_genuinely_missing_markdown_is_flagged_and_counted_as_read_error(self):
        tmp, args = self.fixture()
        self.addCleanup(tmp.cleanup)
        (args.out_dir / "filings" / "x.md").unlink()
        result = audit_markdown.audit(args)
        self.assertEqual(result["counts"]["flagged"], 1)
        self.assertEqual(result["counts"]["read_errors"], 1)
        self.assertIn("Markdown file missing or unreadable", result["records"][0]["reasons"])

    def _raw_fixture(self, *, country="US", fmt="html", raw_bytes=b"", cache_text="", md_body=b""):
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        br = root / "br"
        br.mkdir()
        source_sha = hashlib.sha256(raw_bytes).hexdigest()
        raw_rel = f"raw/source.{fmt}"
        raw_path = root / "cache" / raw_rel
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(raw_bytes)
        text_path = root / "cache" / "pages" / "key" / "document.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(cache_text, encoding="utf-8")
        doc = {"sha256": source_sha, "document_id": "DOC-1", "format": fmt}
        q = {"source_sha256": source_sha, "source_id": "DOC-1", "format": fmt, "cache_key": "key",
             "text_path": "pages/key/document.txt", "resolved_path": raw_rel}
        put(br / "manifest.json", {"documents": [doc] if country == "BR" else []})
        put(br / "pending-pages.json", {"documents": []})
        put(root / "us-manifest.json", {"documents": [doc] if country == "US" else []})
        put(root / "br-queue.json", {"documents": [q] if country == "BR" else []})
        put(root / "us-queue.json", {"documents": [q] if country == "US" else []})
        output = root / "output"
        (output / "filings").mkdir(parents=True)
        header = f"<!-- {country} | DOC-1 | {source_sha} -->\n\n".encode()
        body = header + md_body
        (output / "filings" / "x.md").write_bytes(body)
        put(output / "status.json", {"filings": [{"status": "ready", "country": country, "source_sha256": source_sha,
             "source_id": "DOC-1", "markdown": "filings/x.md", "markdown_sha256": hashlib.sha256(body).hexdigest()}]})
        args = type("Args", (), {"out_dir": output, "br_edition": br, "us_manifest": root / "us-manifest.json",
              "br_queue": root / "br-queue.json", "us_queue": root / "us-queue.json", "step2_root": root / "cache",
              "report": root / "audit.json", "seed": 31, "per_stratum": 1})()
        return tmp, args, raw_path

    def test_numeric_signed_and_no_cross_gap_joining(self):
        self.assertNotEqual(audit_markdown.tokens("-1.25%"), audit_markdown.tokens("1.25%"))
        self.assertEqual(audit_markdown.tokens("-1.25%"), {"-1.25%": 1})
        self.assertEqual(audit_markdown.tokens("−.25% and +.25%"), {"-.25%": 1, "+.25%": 1})
        self.assertEqual(audit_markdown.tokens("31\n\n\n201"), {"31": 1, "201": 1})
        self.assertEqual(audit_markdown.tokens("31" + " " * 14 + "201"), {"31": 1, "201": 1})
        self.assertEqual(audit_markdown.tokens("31 | 201"), {"31": 1, "201": 1})
        self.assertEqual(audit_markdown.tokens("100 200"), {"100": 1, "200": 1})
        self.assertEqual(audit_markdown.tokens("$12 500"), audit_markdown.tokens("$12\u00a0500"))

    def test_raw_sec_scope_overrides_stale_cache_and_ignores_envelope_exhibits_hidden(self):
        sec_raw = (
            b"<SEC-HEADER>ACCESSION 999999</SEC-HEADER>\n"
            b"<DOCUMENT>\n<TYPE>8-K\n<SEQUENCE>1\n<TEXT>\n"
            b"<html><head><title>777777</title><style>.x{width:100}</style></head>"
            b"<body><ix:hidden><ix:nonFraction>666666</ix:nonFraction></ix:hidden>"
            b"<div style=\"display:none\">555555</div>"
            b"<p ix:scale=\"0\"><span>$</span><span>250,000</span> change -1.25%.</p>"
            b"<table><tr><td>31</td><td>201</td></tr></table>"
            b"</body></html>\n"
            b"</TEXT>\n</DOCUMENT>\n"
            b"<DOCUMENT>\n<TYPE>EX-99.1\n<SEQUENCE>2\n<TEXT>\nExhibit 888888\n</TEXT>\n</DOCUMENT>\n"
        )
        # Cache falsely has envelope 999999 and omits 250,000 and -1.25%.
        tmp, args, _ = self._raw_fixture(
            country="US", fmt="html", raw_bytes=sec_raw,
            cache_text="ACCESSION 999999",
            md_body=b"1. Item $250,000 change -1.25%.[^1]\n\n<table><tr><td>31</td><td>201</td></tr></table>\n\n[^1]: note",
        )
        self.addCleanup(tmp.cleanup)
        res = audit_markdown.audit(args)
        self.assertEqual(res["counts"]["pass"], 1)
        self.assertEqual(res["counts"]["flagged"], 0)

    def test_signed_attribute_and_comment_do_not_mask_genuine_loss(self):
        raw_html = b"<html><body><p>Return was -1.25%.</p></body></html>"
        # Output drops the minus sign in visible text, but has -1.25% in comment and attribute.
        md = b"<!-- -1.25% -->\nReturn was <span data-val=\"-1.25%\" ix:val=\"-1.25%\">1.25%</span>."
        tmp, args, _ = self._raw_fixture(country="BR", fmt="html", raw_bytes=raw_html, cache_text="Return was 1.25%.", md_body=md)
        self.addCleanup(tmp.cleanup)
        res = audit_markdown.audit(args)
        self.assertEqual(res["counts"]["flagged"], 1)
        self.assertTrue(any("-1.25%" in r for r in res["records"][0]["reasons"]))

    def test_sec_primary_with_crlf_and_optional_sgml_tag_spacing(self):
        raw = b"<DOCUMENT >\r\n<SEQUENCE>1\r\n<TEXT >Fee 5%.</TEXT>\r\n</DOCUMENT>"
        tmp, args, _ = self._raw_fixture(raw_bytes=raw, cache_text="Exhibit 4321", md_body=b"Fee 5%.")
        self.addCleanup(tmp.cleanup)
        result = audit_markdown.audit(args)
        self.assertEqual(result["counts"]["pass"], 1)
        self.assertEqual(result["counts"]["read_errors"], 0)

    def test_decoded_literal_angle_brackets_keep_the_visible_amount(self):
        raw = b"<html><body><p>Bound &lt; 5% &gt; applies.</p></body></html>"
        tmp, args, _ = self._raw_fixture(raw_bytes=raw, cache_text="", md_body=b"Bound applies.")
        self.addCleanup(tmp.cleanup)
        result = audit_markdown.audit(args)
        self.assertEqual(result["counts"]["flagged"], 1)
        self.assertIn("numeric token attrition: 5%×1", result["records"][0]["reasons"])

    def test_docx_raw_paragraphs_and_referenced_notes_override_cached_fake_merge(self):
        buf = io.BytesIO()
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body>'
            '<w:p><w:r><w:t>2021</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>15%</w:t></w:r><w:r><w:footnoteReference w:id="2"/></w:r></w:p>'
            '</w:body></w:document>'
        )
        fn_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:footnote w:type="separator" w:id="-1"><w:p><w:r><w:t>0</w:t></w:r></w:p></w:footnote>'
            '<w:footnote w:id="2"><w:p><w:r><w:footnoteRef/><w:t>777</w:t></w:r></w:p></w:footnote>'
            '<w:footnote w:id="99"><w:p><w:r><w:t>55555</w:t></w:r></w:p></w:footnote>'
            '</w:footnotes>'
        )
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)
            zf.writestr("word/footnotes.xml", fn_xml)
        docx_bytes = buf.getvalue()

        # Cache has merged fake "202115%", while Markdown has real separate 2021, 15%, and referenced note 777.
        tmp, args, _ = self._raw_fixture(
            country="BR", fmt="docx", raw_bytes=docx_bytes,
            cache_text="202115%", md_body=b"2021\n\n15%[^1]\n\n[^1]: 777",
        )
        self.addCleanup(tmp.cleanup)
        res = audit_markdown.audit(args)
        self.assertEqual(res["counts"]["pass"], 1)

        # If Markdown instead has the merged fake 202115%, raw DOCX flags missing 2021, 15%, and 777.
        tmp2, args2, _ = self._raw_fixture(
            country="BR", fmt="docx", raw_bytes=docx_bytes,
            cache_text="202115%", md_body=b"202115%",
        )
        self.addCleanup(tmp2.cleanup)
        res2 = audit_markdown.audit(args2)
        self.assertEqual(res2["counts"]["flagged"], 1)
        self.assertTrue(any("numeric token attrition" in r for r in res2["records"][0]["reasons"]))

    def test_fail_closed_on_missing_sha_mismatch_and_ambiguous_raw(self):
        # Missing declared original must fail closed and not fall back to cache.
        tmp, args, raw_path = self._raw_fixture(country="US", fmt="html", raw_bytes=b"<p>100</p>", cache_text="100", md_body=b"100")
        self.addCleanup(tmp.cleanup)
        raw_path.unlink()
        res = audit_markdown.audit(args)
        self.assertEqual(res["counts"]["flagged"], 1)
        self.assertEqual(res["counts"]["read_errors"], 1)
        self.assertIn("declared original missing or unreadable", res["records"][0]["reasons"])

        # Ambiguous SEC <SEQUENCE>1 must fail closed explicitly.
        ambig = (
            b"<DOCUMENT>\n<TYPE>10-K\n<SEQUENCE>1\n<TEXT>100</TEXT>\n</DOCUMENT>\n"
            b"<DOCUMENT>\n<TYPE>10-K\n<SEQUENCE>1\n<TEXT>200</TEXT>\n</DOCUMENT>\n"
        )
        tmp2, args2, _ = self._raw_fixture(country="US", fmt="html", raw_bytes=ambig, cache_text="100", md_body=b"100")
        self.addCleanup(tmp2.cleanup)
        res2 = audit_markdown.audit(args2)
        self.assertEqual(res2["counts"]["flagged"], 1)
        self.assertEqual(res2["counts"]["read_errors"], 1)
        self.assertTrue(any("ambiguous SEC primary document" in r for r in res2["records"][0]["reasons"]))


if __name__ == "__main__":
    unittest.main()
