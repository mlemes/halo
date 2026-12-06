"""Synthetic local-only coverage for native Markdown rendering."""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from markdown_native import render_native, _sgml_tables


class NativeMarkdownTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def put(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_html_headings_inline_join_hidden_and_spacing(self):
        source = b'''<ix:header><p>ignore metadata</p></ix:header>
        <section><h2>Investment Terms</h2><p>Class <b>A</b> earns US$ 1,234.56 per unit.</p>
        <p hidden>secret $999</p><p style="display: none">also hidden</p>
        <p>Net asset va<span style="font-size:1pt;color:#fcfcfc">x</span>lue</p>
        <div>Inline <b>terms</b> stay together.</div></section>'''
        rendered = render_native(self.put("filing.html", source), "html")
        self.assertIn("## Investment Terms", rendered)
        self.assertIn("Class A earns US$ 1,234.56 per unit.", rendered)
        self.assertIn("Net asset value", rendered)
        self.assertIn("Inline terms stay together.", rendered)
        self.assertNotIn("ignore metadata", rendered)
        self.assertNotIn("secret", rendered)
        self.assertNotIn("999", rendered)

    def test_html_semantic_table_and_adjacent_footnote(self):
        source = b'''<h1>Fee Schedule</h1><div><table><thead><tr><th>Type</th><th>Annual fee</th></tr></thead>
        <tbody><tr><td>Management</td><td>0.75%</td></tr></tbody></table>
        <p>(1) Fee is calculated on net assets.</p></div>'''
        rendered = render_native(self.put("table.htm", source), "htm")
        self.assertIn("| Type | Annual fee |", rendered)
        self.assertIn("| Management | 0.75% |", rendered)
        self.assertIn("(1) Fee is calculated on net assets.", rendered)

    def test_html_document_wrappers_preserve_blocks_and_inline_content(self):
        source = b'''<!doctype html><html><head><title>ignored title</title></head><body>
        <h2>Wrapped terms</h2><p>Rate <b>A</b> is 0.75%.</p><table><thead><tr><th>Class</th><th>Rate</th></tr></thead>
        <tbody><tr><td>A</td><td>0.75%</td></tr></tbody></table><p>After table.</p></body></html>'''
        rendered = render_native(self.put("wrapped.html", source), "html")
        self.assertIn("## Wrapped terms", rendered)
        self.assertIn("Rate A is 0.75%.", rendered)
        self.assertIn("| Class | Rate |", rendered)
        self.assertEqual(rendered.count("0.75%"), 2)
        self.assertLess(rendered.index("| Class | Rate |"), rendered.index("After table."))

    def test_html_flow_break_keeps_adjacent_phone_and_fax_values_separate(self):
        source = b'''<html><body><div><font>T</font> +1 312 856 0200<br>
        <font>F</font> +1 312 565 4719<br>example.test</div></body></html>'''
        rendered = render_native(self.put("legacy-contacts.html", source), "html")
        self.assertIn("T +1 312 856 0200<br>", rendered)
        self.assertIn("F +1 312 565 4719<br>", rendered)
        self.assertIn("example.test", rendered)

    def test_html_numeric_flow_distinguishes_source_whitespace_and_literal_breaks(self):
        source = b"""<p>Soft 10

        percent; hard 20<span><br></span>percent.</p>
        <table><tr><th>Class</th><th>Rate</th><th>Waiver</th></tr>
        <tr><td>A</td><td>0.75
        %</td><td>$(10.22)</td></tr>
        <tr><td>B</td><td>1.25<br>%</td><td>$20.00</td></tr></table>
        <table><tr><th>Class</th><th>Rate</th></tr>
        <tr><td>A</td><td><p>25</p><p>percent</p></td></tr></table>"""
        rendered = render_native(self.put("numeric-flows.html", source), "html")
        self.assertIn("Soft 10 percent; hard 20<br>percent.", rendered)
        self.assertIn("| A | 0.75 % | $(10.22) |", rendered)
        self.assertIn("| B | 1.25<br>% | $20.00 |", rendered)
        self.assertIn("<td><p>25</p><p>percent</p></td>", rendered)

    def test_html_orphan_exhibit_cells_keep_markers_and_linked_description(self):
        source = b"""<html><body><p>Exhibits:</p>
        <td><p>(a)</p></td><td><p>(1)</p></td>
        <table><tr><td>Certificate of Trust</td></tr></table>
        <td><p>(2)</p></td>
        <table><tr><td>Agreement and Declaration of Trust</td></tr></table>
        </body></html>"""
        rendered = render_native(self.put("exhibits.html", source), "html")
        self.assertIn("(a)\n\n(1)\n\n<table><tr><td>Certificate of Trust", rendered)
        self.assertIn("(2)\n\n<table><tr><td>Agreement and Declaration of Trust", rendered)

    def test_wingdings_checkbox_keeps_day_count_distinct_from_sterling(self):
        source = b"""<p><font style="font-family: Wingdings 2">&#163;</font>&nbsp;60 days</p>
        <p>Amount: &#163;60</p><p><span style="font-family: 'Wingdings 2'">&#163;61</span></p>
        <p><span style="font-family: 'Wingdings 2&#34;">&#163;</span>62</p>"""
        rendered = render_native(self.put("checkbox.html", source), "html")
        self.assertIn("☐\u00a060 days", rendered)
        self.assertIn("Amount: £60", rendered)
        self.assertIn("£61", rendered)
        self.assertIn("£62", rendered)

    def test_edgar_xbrl_wrapper_preserves_numeric_cells_and_visible_facts(self):
        source = b'''<xbrl><html><head><title>Hidden title</title></head><body>
        <ix:header><ix:hidden><p>Hidden amount $999</p></ix:hidden></ix:header>
        <h2>Net assets</h2><div><table>
        <tr><th>Item</th><th>Currency</th><th>Amount</th></tr>
        <tr><td>Receivable for Seed Capital Proceeds</td><td>$</td><td>
        <ix:nonfraction name="fund:Receivable">100,000</ix:nonfraction></td></tr>
        </table><p>The notes form part of these statements.</p></div>
        </body></html></xbrl>'''
        rendered = render_native(self.put("wrapped-xbrl.html", source), "html")
        row = "| Receivable for Seed Capital Proceeds | $ | 100,000 |"
        self.assertIn("| Item | Currency | Amount |", rendered)
        self.assertIn(row, rendered)
        self.assertLess(rendered.index("## Net assets"), rendered.index(row))
        self.assertLess(rendered.index(row), rendered.index("The notes form part"))
        self.assertNotIn("Hidden amount", rendered)
        self.assertNotIn("Hidden title", rendered)

    def test_ixbrl_continuations_preserve_tables_and_inline_facts(self):
        source = b'''<html><body><div><p>Before the schedule.</p>
        <ix:continuation id="cont-1"><ix:nonnumeric name="fund:Schedule">
        <div><table><tr><th>Item</th><th>Amount</th></tr>
        <tr><td>Deferred offering costs</td><td>109,555</td></tr></table></div>
        </ix:nonnumeric></ix:continuation>
        Recorded <ix:nonnumeric name="fund:ShareClass">Class A</ix:nonnumeric> shares.
        <p>After the schedule.</p></div></body></html>'''
        rendered = render_native(self.put("continuation.html", source), "html")
        row = "| Deferred offering costs | 109,555 |"
        self.assertIn(row, rendered)
        self.assertIn("Recorded Class A shares.", rendered)
        self.assertLess(rendered.index("Before the schedule."), rendered.index(row))
        self.assertLess(rendered.index(row), rendered.index("After the schedule."))

    def test_ixbrl_excluded_fact_content_preserves_visible_tables(self):
        source = b'''<xbrl><html><body><div><ix:nonnumeric name="fund:Schedule">
        <ix:exclude><table><tr><th>Expense</th><th>Amount</th></tr>
        <tr><td>Management</td><td>$1,950</td></tr></table>
        <div hidden><table><tr><td>Hidden table</td><td>$99</td></tr></table></div>
        </ix:exclude></ix:nonnumeric>
        Visible <ix:nonnumeric name="fund:Description">Class <ix:exclude>(A)</ix:exclude></ix:nonnumeric> shares.
        </div></body></html>'''
        rendered = render_native(self.put("ix-excluded.html", source), "html")
        self.assertIn("| Management | $1,950 |", rendered)
        self.assertIn("Visible Class (A) shares.", rendered)
        self.assertNotIn("Hidden table", rendered)

    def test_html_implied_paragraph_closure_preserves_adjacent_tables(self):
        source = b'''<html><body><p>First <b>description</b>.<p>Second description.
        <table><tr><th>Item</th><th>Amount</th></tr>
        <tr><td>Expense</td><td>$950</td></tr></table><p>Third description.
        <div><div><table><tr><th>Item</th><th>Weight</th></tr>
        <tr><td>Cash</td><td>3%</td></tr></table></div></div>
        <p>Final note.</p></body></html>'''
        rendered = render_native(self.put("implied-paragraph.html", source), "html")
        expected = ("First description.", "Second description.", "| Expense | $950 |",
                    "Third description.", "| Cash | 3% |", "Final note.")
        positions = [rendered.index(text) for text in expected]
        self.assertEqual(positions, sorted(positions))

    def test_edgar_page_markers_are_transparent_in_html_and_sec_wrapper(self):
        html = b'''<PAGE>\n<h2>Terms</h2><PAGE>\n<table><tr><th>Class</th><th>Fee</th></tr>
        <tr><td>A</td><td>1%</td></tr></table><p>(1) Note.</p><PAGE>'''
        rendered = render_native(self.put("pages.html", html), "html")
        self.assertIn("## Terms", rendered)
        self.assertIn("| A | 1% |", rendered)
        self.assertIn("(1) Note.", rendered)
        self.assertLess(rendered.index("## Terms"), rendered.index("| Class | Fee |"))
        wrapped = b'''<DOCUMENT><SEQUENCE>1<TEXT><PAGE>\n<html><body><h2>Wrapped</h2>
        <table><tr><th>Item</th><th>Value</th></tr><tr><td>X</td><td>2</td></tr></table>
        <p>Footnote (2).</p><PAGE></body></html></TEXT></DOCUMENT>'''
        result = render_native(self.put("wrapped-pages.txt", wrapped), "txt")
        self.assertIn("| X | 2 |", result)
        self.assertIn("Footnote (2).", result)

    def test_inline_edgar_page_markers_preserve_every_following_table(self):
        # Keep this on one line: actual EDGAR files place PAGE after a
        # closed page-break paragraph, with tables immediately following.
        source = (b'<html><body><p>Before page.</p><HR><p>pagebreak</p><PAGE>'
                  b'<table><tr><th>First</th><th>Amount</th></tr><tr><td>A</td><td>$10</td></tr></table>'
                  b'<HR><p>pagebreak</p><PAGE><table><tr><th>Second</th><th>Amount</th></tr>'
                  b'<tr><td>B</td><td>$20</td></tr></table><PAGE>'
                  b'<p>After pages.</p><p>Literal &lt;PAGE&gt; remains visible.</p></body></html>')
        rendered = render_native(self.put("inline-pages.html", source), "html")
        self.assertIn("Before page.", rendered)
        self.assertIn("After pages.", rendered)
        self.assertIn("Literal <PAGE> remains visible.", rendered)
        self.assertEqual(rendered.count("| Amount |"), 2)
        self.assertEqual(rendered.count("| --- |"), 2)
        self.assertIn("| A | $10 |", rendered)
        self.assertIn("| B | $20 |", rendered)
        self.assertLess(rendered.index("Before page."), rendered.index("| First | Amount |"))
        self.assertLess(rendered.index("| First | Amount |"), rendered.index("| Second | Amount |"))
        self.assertLess(rendered.index("| Second | Amount |"), rendered.index("After pages."))

    def test_sec_sequence_one_fixed_width_table_uses_variable_column_positions(self):
        body = "<TABLE>\n<S>         <C>        <C>\n" + "Name        Amount     Rate\n" + "Fund A      $1,250     0.75%\n</TABLE>"
        wrapped = "<DOCUMENT>\n<SEQUENCE>1\n<TEXT>\n" + body + "\n</TEXT>\n</DOCUMENT>\n<DOCUMENT><SEQUENCE>2<TEXT>LEAK</TEXT></DOCUMENT>"
        result = render_native(self.put("sgml-wrapper.txt", wrapped.encode()), "txt")
        self.assertIn("<table>", result)
        self.assertIn("<td>Fund A</td><td>$1,250</td><td>0.75%</td>", result)
        self.assertNotIn("LEAK", result)

    def test_sec_wrapped_html_selects_primary_document_and_keeps_hidden_rules(self):
        source = b'''<DOCUMENT><TYPE>10-K
        <SEQUENCE>1
        <TEXT><html><body><h2>Primary terms</h2><p>Visible line.</p>
        <table><tr><th>Class</th><th>Fee</th></tr><tr><td>A</td><td>1.00%</td></tr></table>
        <p style="display:none">hidden amount 999</p></body></html></TEXT></DOCUMENT>
        <DOCUMENT><SEQUENCE>2<TEXT><h2>Exhibit</h2><table><tr><td>LEAK</td></tr></table></TEXT></DOCUMENT>'''
        rendered = render_native(self.put("wrapped-sec.txt", source), "text")
        self.assertIn("## Primary terms", rendered)
        self.assertIn("| Class | Fee |", rendered)
        self.assertIn("Visible line.", rendered)
        self.assertNotIn("hidden amount", rendered)
        self.assertNotIn("Exhibit", rendered)
        self.assertNotIn("LEAK", rendered)

    def test_html_complex_spans_keep_native_html(self):
        source = b"<table><tr><th>Item</th><th>Value</th></tr><tr><td rowspan='2'>A</td><td>$1.00</td></tr><tr><td>$2.00</td></tr></table>"
        rendered = render_native(self.put("span.html", source), "html")
        self.assertIn("rowspan=\"2\"", rendered)
        self.assertIn("$2.00", rendered)

    def test_sec_text_submission_wrapper(self):
        source = b"""<DOCUMENT>\n<TYPE>10-K\n<SEQUENCE>1\n<TEXT>\n<TITLE>Primary filing\n<TABLE>\nClass A   $1.25\n</TABLE>\n</TEXT>\n</DOCUMENT>\n<DOCUMENT>\n<SEQUENCE>2\n<TEXT>EXHIBIT OMITTED</TEXT>\n</DOCUMENT>"""
        rendered = render_native(self.put("filing.txt", source), "text")
        self.assertIn("Primary filing", rendered)
        self.assertIn("Class A   $1.25", rendered)
        self.assertNotIn("EXHIBIT OMITTED", rendered)

    def test_sgml_fixed_width_fixture_preserves_three_columns_and_values(self):
        source = (
            "<TABLE>\n"
            "<S>                               <C>             <C>\n"
            "Period                            Fund A          Fund B\n"
            "Net asset value, start            $  9.93         $   9.59\n"
            "Distribution                      (0.65)\n"
            "Net change                        $ (0.59)        $  0.25\n"
            "</TABLE>"
        )
        rendered = render_native(self.put("synthetic-sgml.txt", source.encode()), "txt")
        self.assertIn("<table>", rendered)
        self.assertIn("<td>Period</td><td>Fund A</td><td>Fund B</td>", rendered)
        self.assertIn("<td>Net asset value, start</td><td>$  9.93</td><td>$   9.59</td>", rendered)
        self.assertIn("<td>Distribution</td><td>(0.65)</td><td></td>", rendered)
        self.assertIn("(0.65)", rendered)
        self.assertIn("$ (0.59)", rendered)
        self.assertIn("<td>Net change</td><td>$ (0.59)</td><td>$  0.25</td>", rendered)

    def test_sgml_ambiguous_marker_geometry_falls_back(self):
        source = "<TABLE>\n<S>  <C> <C>\nSome unaligned text\n</TABLE>"
        self.assertIsNone(_sgml_tables(source))

    def test_sgml_mixed_marker_layout_preserves_whole_source_block(self):
        source = (
            "Before table.\n<TABLE>\n"
            "<S>                                                                         <C>             <C>\n"
            "First row                                                                    Value A         Value B\n"
            "<S>                                                                         <C>             <C>          <C>\n"
            "Second row                                                                   Value C         Value D      Value E\n"
            "</TABLE>\nAfter table."
        )
        rendered = render_native(self.put("mixed-layout.txt", source.encode()), "txt")
        self.assertIn("```text", rendered)
        self.assertIn("<TABLE>", rendered)
        self.assertIn("</TABLE>", rendered)
        self.assertIn("<S>                                                                         <C>             <C>          <C>", rendered)
        self.assertIn("First row                                                                    Value A         Value B", rendered)
        self.assertIn("Second row                                                                   Value C         Value D      Value E", rendered)
        self.assertNotIn("<table>", rendered)
        self.assertNotIn("<td>", rendered)
        self.assertIn("Before table.", rendered)
        self.assertIn("After table.", rendered)

    def test_docx_heading_tables_order_and_footnotes(self):
        document = b'''<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
          <w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Fund Terms</w:t></w:r></w:p>
          <w:p><w:r><w:t>Minimum investment is $1,000.00</w:t><w:footnoteReference w:id="2"/></w:r></w:p>
          <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Class A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>0.75%</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        </w:body></w:document>'''
        styles = b'''<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/></w:style></w:styles>'''
        notes = b'''<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:footnote w:id="2"><w:p><w:r><w:t>Subject to availability.</w:t></w:r></w:p></w:footnote></w:footnotes>'''
        path = self.root / "terms.docx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", document)
            archive.writestr("word/styles.xml", styles)
            archive.writestr("word/footnotes.xml", notes)
        rendered = render_native(path, "docx")
        self.assertIn("## Fund Terms", rendered)
        self.assertIn("Minimum investment is $1,000.00", rendered)
        self.assertIn("<td>Class A</td><td>0.75%</td>", rendered)
        self.assertIn("[^docx-2]: Subject to availability.", rendered)
        self.assertLess(rendered.index("## Fund Terms"), rendered.index("Minimum investment"))
        self.assertLess(rendered.index("Minimum investment"), rendered.index("<td>Class A"))

    def test_docx_content_controls_preserve_visible_blocks_inline_text_and_table_order(self):
        document = b'''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
        <w:p><w:r><w:t>Before anchor 10.</w:t></w:r></w:p>
        <w:sdt><w:sdtPr><w:alias w:val="HIDDEN CONTROL LABEL 999"/></w:sdtPr><w:sdtContent>
          <w:p><w:r><w:t>1. Definitions 4</w:t></w:r></w:p>
          <w:p><w:r><w:t>2. General terms 8</w:t></w:r></w:p>
          <w:tbl><w:sdt><w:sdtPr><w:id w:val="777"/></w:sdtPr><w:sdtContent><w:tr>
            <w:sdt><w:sdtPr><w:alias w:val="HIDDEN CELL METADATA"/></w:sdtPr><w:sdtContent>
              <w:tc><w:p><w:r><w:t>Class 3</w:t></w:r></w:p></w:tc>
            </w:sdtContent></w:sdt>
            <w:tc><w:p><w:r><w:t>Rate 0.75%</w:t></w:r></w:p></w:tc>
          </w:tr></w:sdtContent></w:sdt></w:tbl>
          <w:p><w:r><w:t>2.1. Formation 12</w:t></w:r></w:p>
          <w:p><w:r><w:t>Inline </w:t><w:sdt><w:sdtPr><w:alias w:val="INLINE METADATA"/></w:sdtPr><w:sdtContent><w:r><w:t>amount $1,250</w:t></w:r></w:sdtContent></w:sdt><w:t>.</w:t></w:r></w:p>
        </w:sdtContent></w:sdt>
        <w:p><w:r><w:t>After anchor 20.</w:t></w:r></w:p>
        </w:body></w:document>'''
        path = self.root / "content-controls.docx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", document)
        rendered = render_native(path, "docx")
        expected = ["Before anchor 10.", "1. Definitions 4", "2. General terms 8",
                    "<td>Class 3</td><td>Rate 0.75%</td>", "2.1. Formation 12",
                    "Inline amount $1,250.", "After anchor 20."]
        positions = [rendered.index(part) for part in expected]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(rendered.count("Definitions 4"), 1)
        self.assertEqual(rendered.count("General terms 8"), 1)
        self.assertEqual(rendered.count("Formation 12"), 1)
        for hidden in ("HIDDEN CONTROL LABEL", "HIDDEN CELL METADATA", "INLINE METADATA", "777", "999"):
            self.assertNotIn(hidden, rendered)

    def test_layout_nested_table_late_header_and_hidden_markup(self):
        source = b'''<table><tr><td><table><tr><td>Amount <b>1,</b>250.00</td></tr></table></td></tr>
        <tr><th>Late heading</th></tr><tr><td><ix:hidden>SECRET</ix:hidden>Visible</td></tr></table>'''
        rendered = render_native(self.put("layout.html", source), "html")
        self.assertIn("1,</b>250.00", rendered)
        self.assertLess(rendered.index("Amount"), rendered.index("Late heading"))
        self.assertIn("Visible", rendered)
        self.assertNotIn("SECRET", rendered)

    def test_docx_cell_paragraphs_and_endnote(self):
        document = b'''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:tbl><w:tr><w:tc><w:p><w:r><w:t>First</w:t></w:r></w:p><w:p><w:r><w:t>Second</w:t><w:endnoteReference w:id="3"/></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'''
        notes = b'''<w:endnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:endnote w:id="3"><w:p><w:r><w:t>Endnote text</w:t></w:r></w:p></w:endnote></w:endnotes>'''
        path = self.root / "endnote.docx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", document)
            archive.writestr("word/endnotes.xml", notes)
        rendered = render_native(path, "docx")
        self.assertIn("First<br>Second[^docx-endnote-3]", rendered)
        self.assertIn("[^docx-endnote-3]: Endnote text", rendered)

    def test_docx_grid_merges_nested_table_and_source_note(self):
        document = b'''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
        <w:tbl><w:tblGrid><w:gridCol/><w:gridCol/><w:gridCol/></w:tblGrid>
        <w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/><w:vMerge w:val="restart"/></w:tcPr>
        <w:p><w:r><w:t>Group</w:t><w:footnoteReference w:id="4"/></w:r></w:p>
        <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Nested value</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:tc>
        <w:tc><w:p><w:r><w:t>Top</w:t></w:r></w:p></w:tc></w:tr>
        <w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/><w:vMerge/></w:tcPr><w:p><w:r><w:t>continued content</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Bottom</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        </w:body></w:document>'''
        notes = b'''<w:footnotes xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:footnote w:id="4"><w:p><w:r><w:t>Original source note.</w:t></w:r></w:p></w:footnote></w:footnotes>'''
        path = self.root / "merged.docx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", document)
            archive.writestr("word/footnotes.xml", notes)
        rendered = render_native(path, "docx")
        self.assertIn('<td colspan="2" rowspan="2">Group[^docx-4]<br><table>', rendered)
        self.assertIn("Nested value", rendered)
        self.assertIn("Bottom</td>", rendered)
        self.assertIn("Nested value</td></tr></table><br>continued content", rendered)
        self.assertIn("[^docx-4]: Original source note.", rendered)

    def test_docx_bad_grid_geometry_is_rejected_explicitly(self):
        document = b'''<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
        <w:tbl><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid><w:tr><w:tc><w:tcPr><w:gridSpan w:val="3"/></w:tcPr><w:p><w:r><w:t>Bad</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        </w:body></w:document>'''
        path = self.root / "bad-grid.docx"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("word/document.xml", document)
        with self.assertRaisesRegex(ValueError, "malformed grid geometry"):
            render_native(path, "docx")


if __name__ == "__main__":
    unittest.main()
