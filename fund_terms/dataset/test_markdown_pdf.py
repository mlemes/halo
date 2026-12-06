import unittest
from unittest.mock import MagicMock, patch
import sys

from markdown_pdf import _pdf_table_confirms_cells, merge_pdf_page


class MergePDFPageTests(unittest.TestCase):
    def setUp(self):
        # Synthetic layout tests stub the source-PDF verifier. Dedicated tests
        # below exercise its cell boundary behavior independently.
        verifier = patch("markdown_pdf._pdf_table_confirms_cells", return_value=True)
        verifier.start()
        self.addCleanup(verifier.stop)

    def merge_table(self, local, remote):
        return merge_pdf_page(local, remote, source_pdf_path="synthetic.pdf", source_page=1)

    def test_rejects_source_row_with_omitted_cell(self):
        local = "Item Rate\nAdmin 1% 99%\nExit 2%\n"
        remote = "| Item | Rate |\n|---|---|\n| Admin | 1% |\n| Exit | 2% |"
        with self.assertRaises(ValueError):
            self.merge_table(local, remote)

    def test_html_inline_numeric_tags_and_unrelated_response(self):
        local = "Item Amount\nAdmin 1,250.00\nExit 3.00\n"
        remote = "<table><tr><th>Item</th><th>Amount</th></tr><tr><td>Admin</td><td>1,<b>250</b>.00</td></tr><tr><td>Exit</td><td>3.00</td></tr></table>"
        self.assertIn(remote, self.merge_table(local, remote))
        with self.assertRaises(ValueError):
            merge_pdf_page(local, "Completely unrelated text")
    def test_replaces_only_aligned_rows_and_preserves_footnote_and_context(self):
        local = (
            "Fund terms\n"
            "Item                            Rate\n"
            "Management fee (annual)      1.25%\n"
            "Performance fee               -2.50%\n"
            "(1) The fee is calculated on net assets.\n"
            "Source units: percentages per year.\n"
            "Reviewed by the administrator.\n"
        )
        remote = """| Item | Rate |
|---|---:|
| Management fee (annual) | 1.25% |
| Performance fee | -2.50% |
"""
        merged = self.merge_table(local, remote)
        self.assertTrue(merged.startswith("Fund terms\n"))
        self.assertIn("(1) The fee is calculated on net assets.\n", merged)
        self.assertIn("Source units: percentages per year.\n", merged)
        self.assertIn("Reviewed by the administrator.\n", merged)
        self.assertIn("| Performance fee | -2.50% |", merged)
        self.assertNotIn("Performance fee               -2.50%", merged)
        self.assertEqual(merged.count("1.25%"), 1)
        self.assertEqual(merged.count("-2.50%"), 1)

    def test_footnote_between_rows_is_flagged_instead_of_repositioned(self):
        local = "Item      Rate\nAdmin     1%\n(1) Calculated on net assets.\nExit      2%\n"
        remote = "| Item | Rate |\n|---|---:|\n| Admin | 1% |\n| Exit | 2% |"
        with self.assertRaisesRegex(ValueError, "footnote/unit placement ambiguous"):
            self.merge_table(local, remote)

    def test_all_rows_must_align_and_negative_sign_is_evidence(self):
        local = "Rates\nA    -100.00\nB    5%\n"
        wrong_sign = "| Name | Amount |\n|---|---:|\n| A | 100.00 |\n| B | 5% |"
        with self.assertRaisesRegex(ValueError, "do not align"):
            self.merge_table(local, wrong_sign)

    def test_exact_row_wrapped_over_four_layout_lines_is_alignable(self):
        local = "Heading\nItem Rate\nManagement\nfee\n(annual)\n1.25%\nExit fee 2.00%\n"
        remote = (
            "| Item | Rate |\n|---|---:|\n"
            "| Management fee (annual) | 1.25% |\n| Exit fee | 2.00% |"
        )
        merged = self.merge_table(local, remote)
        self.assertTrue(merged.startswith("Heading\n"))
        self.assertIn("| Management fee (annual) | 1.25% |", merged)
        self.assertEqual(merged.count("1.25%"), 1)

    def test_row_label_swap_and_superscript_marker_change_stay_blocked(self):
        local = "Admin¹ 1%\nExit² 2%\n"
        label_swap = "| Item | Rate |\n|---|---:|\n| Exit¹ | 1% |\n| Admin² | 2% |"
        with self.assertRaises(ValueError):
            self.merge_table(local, label_swap)
        marker_drop = "| Item | Rate |\n|---|---:|\n| Admin 1% | 1% |\n| Exit² | 2% |"
        with self.assertRaises(ValueError):
            self.merge_table(local, marker_drop)

    def test_duplicate_header_alignment_is_ambiguous(self):
        local = "Fees\nItem       Rate\nItem       Rate\nA          1%\nB          2%\n"
        remote = "| Item | Rate |\n|---|---:|\n| A | 1% |\n| B | 2% |"
        with self.assertRaisesRegex(ValueError, "ambiguous row alignment"):
            self.merge_table(local, remote)

    def test_false_positive_pipe_table_with_unmatched_values_is_flagged(self):
        local = "Payments\nQuarterly distributions are described below.\nQ1 2024    10.0%\n"
        remote = "| Quarter | Return |\n|---|---:|\n| Q1 2024 | 100.0% |"
        with self.assertRaisesRegex(ValueError, "do not align"):
            self.merge_table(local, remote)

    def test_no_table_is_held_even_when_visible_tokens_match(self):
        local = "Net assets were $1,250.00 at year end.\n"
        with self.assertRaisesRegex(ValueError, "no table returned"):
            merge_pdf_page(local, "Net assets were $1,250.00 at year end.")
        with self.assertRaisesRegex(ValueError, "no table returned"):
            merge_pdf_page(local, "Net assets were $9,999.00 at year end.")
        with self.assertRaisesRegex(ValueError, "no table returned"):
            merge_pdf_page("Alpha beta. Alpha beta.\n", "Alpha beta.")

    def test_geometry_text_match_cannot_prove_no_source_table(self):
        local = "A verified heading\nNet assets were $1,250.00 at year end.\n"
        with patch("markdown_pdf._pdf_geometry_confirms_local", return_value=True):
            with self.assertRaisesRegex(ValueError, "no table returned"):
                merge_pdf_page(local, "A paraphrased summary omitting the amount.",
                               source_pdf_path="source.pdf", source_page=7)

    def test_geometry_cannot_override_table_value_mismatch(self):
        local = "Item Amount\nAdmin 1,250.00\nExit 3.00\n"
        remote = "| Item | Amount |\n|---|---:|\n| Admin | 9,999.00 |\n| Exit | 3.00 |"
        with patch("markdown_pdf._pdf_table_confirms_cells", return_value=False), \
             patch("markdown_pdf._pdf_geometry_confirms_local", return_value=True):
            with self.assertRaisesRegex(ValueError, "table_source_cells_unverified"):
                merge_pdf_page(local, remote, source_pdf_path="source.pdf", source_page=1)

    def test_geometry_is_opt_in_and_requires_matching_local_words(self):
        local = "Net assets were $1,250.00.\n"
        with patch("markdown_pdf._pdf_geometry_confirms_local", return_value=False):
            with self.assertRaisesRegex(ValueError, "no table returned"):
                merge_pdf_page(
                    local, "Paraphrase.", source_pdf_path="source.pdf", source_page=1
                )

    def test_html_table_is_detected_and_substituted(self):
        local = "Heading\nTerm              Rate\nMaximum load      2.5%\nFooter\n"
        remote = "<table><tr><th>Term</th><th>Rate</th></tr><tr><td>Maximum load</td><td>2.5%</td></tr></table>"
        merged = self.merge_table(local, remote)
        self.assertIn(remote, merged)
        self.assertTrue(merged.startswith("Heading\n"))
        self.assertTrue(merged.endswith("Footer\n"))

    def test_table_requires_source_geometry(self):
        with patch("markdown_pdf._pdf_table_confirms_cells", return_value=False):
            with self.assertRaisesRegex(ValueError, "table_source_cells_unverified"):
                merge_pdf_page(
                    "Item Amount\nAdmin 1.00\nExit 2.00\n",
                    "| Item | Amount |\n|---|---:|\n| Admin | 1.00 |\n| Exit | 2.00 |",
                    source_pdf_path="source.pdf", source_page=1,
                )

    def test_source_geometry_rejects_shifted_cells_with_same_flat_tokens(self):
        source_table = MagicMock()
        source_table.extract.return_value = [
            ["Item", "Amount", ""],
            ["Admin", "1.00", ""],
            ["Exit", "2.00", ""],
        ]
        page = MagicMock()
        page.find_tables.return_value = [source_table]
        document = MagicMock()
        document.pages = [page]
        context = MagicMock()
        context.__enter__.return_value = document
        context.__exit__.return_value = False
        fake_pdfplumber = MagicMock()
        fake_pdfplumber.open.return_value = context
        with patch.dict(sys.modules, {"pdfplumber": fake_pdfplumber}):
            valid = (("Item", "Amount"), ("Admin", "1.00"), ("Exit", "2.00"))
            shifted = (("Item", "Amount"), ("Admin", ""), ("1.00", "Exit 2.00"))
            self.assertTrue(_pdf_table_confirms_cells(valid, "source.pdf", 1))
            self.assertFalse(_pdf_table_confirms_cells(shifted, "source.pdf", 1))

    def test_source_geometry_rejects_rowwise_empty_cell_shift(self):
        source_table = MagicMock()
        source_table.extract.return_value = [["Admin", "1%", ""], ["", "Admin", "1%"]]
        page = MagicMock(); page.find_tables.return_value = [source_table]
        document = MagicMock(); document.pages = [page]
        context = MagicMock(); context.__enter__.return_value = document
        context.__exit__.return_value = False
        fake_pdfplumber = MagicMock(); fake_pdfplumber.open.return_value = context
        with patch.dict(sys.modules, {"pdfplumber": fake_pdfplumber}):
            returned = (("Admin", "1%"), ("Admin", "1%"))
            self.assertFalse(_pdf_table_confirms_cells(returned, "source.pdf", 1))

    def test_verified_table_that_cannot_be_placed_is_blocked(self):
        local = "A table was omitted from this prose.\n"
        remote = "| Item | Rate |\n|---|---|\n| Admin | 1% |"
        with patch("markdown_pdf._pdf_table_confirms_cells", return_value=True), \
             patch("markdown_pdf._pdf_geometry_confirms_local", return_value=True):
            with self.assertRaisesRegex(ValueError, "do not align"):
                merge_pdf_page(local, remote, source_pdf_path="source.pdf", source_page=1)

    def test_multiple_tables_align_separately_and_keep_page_order(self):
        local = "First\nFee           Rate\nAdmin fee     1%\n\nSecond\nFee           Rate\nExit fee      3%\n"
        remote = (
            "| Fee | Rate |\n|---|---:|\n| Admin fee | 1% |\n\n"
            "| Fee | Rate |\n|---|---:|\n| Exit fee | 3% |"
        )
        merged = self.merge_table(local, remote)
        self.assertLess(merged.index("Admin fee"), merged.index("Second"))
        self.assertLess(merged.index("Second"), merged.index("Exit fee"))
        self.assertEqual(merged.count("1%"), 1)
        self.assertEqual(merged.count("3%"), 1)


if __name__ == "__main__":
    unittest.main()
