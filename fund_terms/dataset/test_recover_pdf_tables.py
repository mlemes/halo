import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from recover_pdf_tables import recover_pdf_page

ROOT = Path(__file__).resolve().parents[1]
HEIGHT = 300


def write_pdf(path, streams):
    """Make a small real PDF without an additional test dependency."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{5 + 2 * i} 0 R" for i in range(len(streams)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(streams)} >>".encode())
    for name in ("Helvetica", "Helvetica-Bold"):
        objects.append(f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} >>".encode())
    for i, stream in enumerate(streams):
        content_id = 6 + 2 * i
        page = ("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 440 300] "
                "/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
                f"/Contents {content_id} 0 R >>")
        objects.append(page.encode())
        data = "\n".join(stream).encode("ascii")
        objects.append(f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")
    buffer = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, data in enumerate(objects, start=1):
        offsets.append(len(buffer))
        buffer.extend(f"{i} 0 obj\n".encode() + data + b"\nendobj\n")
    xref = len(buffer)
    buffer.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        buffer.extend(f"{offset:010} 00000 n \n".encode())
    buffer.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    path.write_bytes(buffer)


def rule(x0, top, x1, bottom):
    return f"{x0} {HEIGHT - top} m {x1} {HEIGHT - bottom} l S"


def label(x, y, text, bold=False):
    font = "F2" if bold else "F1"
    return f"BT /{font} 10 Tf {x} {HEIGHT - y} Td ({text}) Tj ET"


def statement(value_x=158):
    return [
        *(rule(80, y, 360, y) for y in (90, 116, 142, 194)),
        rule(80, 168, 280, 168),
        *(rule(x, 90 if x in (80, 360) else 116, x, 194)
          for x in (80, 150, 220, 280, 360)),
        label(80, 65, "Statement <A> & notes"),
        label(100, 108, "Net asset limits", True),
        label(90, 133, "Fund", True),
        label(160, 133, "Change", True),
        label(289, 133, "Shared cap", True),
        label(90, 158, "Class A"),
        label(value_x, 158, "-1,25%"),
        label(90, 183, "Class B"),
        label(158, 183, "+0,00%"),
        label(289, 173, "10,50%"),
        label(13, 158, "Left note"),
        label(371, 158, "Right note"),
        label(80, 220, "Footnote 1: -0,01%"),
    ]


LOCAL = """Statement <A> & notes
Net asset limits
Fund       Change     Shared cap
Left note  Class A  -1,25%  Right note
10,50% Class B
+0,00%
Footnote 1: -0,01%
"""


def parse_markdown(markdown):
    markup = re.sub(r"<!--.*?-->", "", markdown).replace("<br>", " <br/>")
    return ET.fromstring(f"<root>{markup}</root>")


def content(element):
    return " ".join("".join(element.itertext()).split())


class NativePDFTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.pdf = Path(temp.name) / "original.pdf"

    def test_render_source_cells_spans_empty_column_and_side_notes(self):
        write_pdf(self.pdf, [[label(20, 20, "Unrelated page")], statement()])
        result = recover_pdf_page(self.pdf, 2, LOCAL)
        self.assertEqual(result["status"], "ready", result["reason"])
        evidence = result["provenance"]
        self.assertEqual(evidence["physical_page"], 2)
        self.assertEqual(evidence["pdf_sha256"], sha256(self.pdf.read_bytes()).hexdigest())
        self.assertEqual(evidence["local_check"], "exact_token_multiset")
        blocks = evidence["blocks"]
        root = parse_markdown(result["markdown"])
        self.assertEqual([node.tag for node in root], ["p", "p", "table", "p", "p"])
        self.assertEqual([content(root[i]) for i in (0, 1, 3, 4)],
                         ["Statement <A> & notes", "Left note", "Right note", "Footnote 1: -0,01%"])
        self.assertEqual([b.get("position") for b in blocks],
                         ["above", "beside_left", None, "beside_right", "below"])
        self.assertEqual([b["anchor"] for b in blocks],
                         [f"pdf-page-2-block-{i}" for i in range(1, 6)])
        table = blocks[2]
        self.assertEqual(table["x_edges"], [80, 150, 220, 280, 360])
        self.assertEqual(table["y_edges"], [90, 116, 142, 168, 194])
        rows = root.findall("table/tbody/tr")
        self.assertEqual(rows[0][0].attrib, {"colspan": "4"})
        self.assertEqual(rows[0][0].tag, "th")
        self.assertEqual(content(rows[0][0]), "Net asset limits")
        self.assertEqual([c.tag for c in rows[1]], ["th"] * 4)
        self.assertEqual([content(c) for c in rows[1]], ["Fund", "Change", "", "Shared cap"])
        self.assertEqual([content(c) for c in rows[2]], ["Class A", "-1,25%", "", "10,50%"])
        self.assertEqual(rows[2][3].attrib, {"rowspan": "2"})
        self.assertEqual([content(c) for c in rows[3]], ["Class B", "+0,00%", ""])

    def test_hold_prose_and_bad_physical_page(self):
        write_pdf(self.pdf, [[label(20, 20, "Unrelated page")]])
        result = recover_pdf_page(self.pdf, 1, "Unrelated page")
        self.assertEqual((result["status"], result["reason"]), ("held", "no_ruled_grid"))
        self.assertIsNone(result["markdown"])
        self.assertEqual(recover_pdf_page(self.pdf, 2, "")["reason"], "physical_page_out_of_range")

    def test_hold_word_crossing_cells_and_mismatched_sign(self):
        write_pdf(self.pdf, [statement(value_x=140)])
        result = recover_pdf_page(self.pdf, 1, LOCAL)
        self.assertEqual((result["status"], result["reason"]), ("held", "word_crosses_cell_boundary"))
        write_pdf(self.pdf, [statement()])
        result = recover_pdf_page(self.pdf, 1, LOCAL.replace("-1,25%", "+1,25%"))
        self.assertEqual((result["status"], result["reason"]), ("held", "local_source_text_mismatch"))

    def test_cli_returns_json_for_local_original(self):
        write_pdf(self.pdf, [statement()])
        text = self.pdf.with_suffix(".txt")
        text.write_text(LOCAL, encoding="utf-8")
        command = [sys.executable, "-B", str(ROOT / "dataset/recover_pdf_tables.py"),
                   "--pdf", str(self.pdf), "--page", "1", "--local-text", str(text)]
        proc = subprocess.run(command, check=True, capture_output=True)
        self.assertEqual(json.loads(proc.stdout), json.loads(json.dumps(
            recover_pdf_page(self.pdf, 1, LOCAL))))

    def test_borderless_form_requires_stable_anchors_and_a_source_header(self):
        def source(header_bold=True, second_value_x=210):
            return [
                label(40, 45, "Schedule of deductions"),
                label(40, 90, "Item", header_bold),
                label(208, 90, "Rate", header_bold),
                label(40, 108, "Local levy"),
                label(210, 108, "2,00%"),
                label(40, 126, "Credit"),
                label(second_value_x, 126, "-1,25%"),
                label(40, 144, "Service fee"),
                label(210, 144, "0,10%"),
                label(40, 185, "See Appendix B"),
            ]

        local = ("Schedule of deductions\nItem Rate\nLocal levy 2,00%\n"
                 "Credit -1,25%\nService fee 0,10%\nSee Appendix B")
        write_pdf(self.pdf, [source()])
        result = recover_pdf_page(self.pdf, 1, local)
        self.assertEqual(result["status"], "ready", result["reason"])
        table = result["provenance"]["blocks"][1]
        self.assertEqual(table["method"], "aligned_value_form")
        rows = parse_markdown(result["markdown"]).findall("table/tbody/tr")
        self.assertEqual([[content(c) for c in row] for row in rows],
                         [["Item", "Rate"], ["Local levy", "2,00%"],
                          ["Credit", "-1,25%"], ["Service fee", "0,10%"]])
        for changed in (source(header_bold=False), source(second_value_x=190)):
            write_pdf(self.pdf, [changed])
            self.assertIsNone(recover_pdf_page(self.pdf, 1, local)["markdown"])


@unittest.skipUnless((ROOT / "manifest.json").is_file() and shutil.which("pdftotext"),
                     "offline fixture and Poppler are needed for the source binding audit")
class FixtureSourceTest(unittest.TestCase):
    def test_shared_rates_stay_in_their_physical_columns(self):
        # Fixture case 69 has an identified title, five headers and shared rates.
        # The text is derived from an independent parser of the original PDF.
        case = json.loads((ROOT / "manifest.json").read_bytes())["cases"][68]
        pdf = ROOT / case["one_page_pdf"]
        local = (ROOT / case["local_text"]).read_text(encoding="utf-8")
        result = recover_pdf_page(pdf, 1, local)
        self.assertEqual(result["status"], "ready", result["reason"])
        rows = parse_markdown(result["markdown"]).findall("table/tbody/tr")
        evidence = result["provenance"]["blocks"]
        self.assertEqual([b["kind"] for b in evidence], ["prose", "table", "prose"])
        grid = evidence[1]
        self.assertEqual((len(rows), len(grid["x_edges"]) - 1), (7, 5))
        self.assertEqual(rows[0][0].attrib, {"colspan": "5"})
        self.assertEqual([c.tag for c in rows[1]], ["th"] * 5)
        self.assertEqual([c.get("rowspan") for c in rows[2]], [None, None, "2", None, "2"])
        self.assertEqual(len(rows[3]), 3)

        tsv = subprocess.check_output(["pdftotext", "-tsv", str(pdf), "-"], encoding="utf-8")
        words = [r for r in csv.DictReader(io.StringIO(tsv), delimiter="\t") if r["level"] == "5"]

        def from_original(box):
            x0, top, x1, bottom = box
            return " ".join(w["text"] for w in words
                            if x0 < float(w["left"]) + float(w["width"]) / 2 < x1
                            and top < float(w["top"]) + float(w["height"]) / 2 < bottom)

        # Poppler assigns the title, every header, and separate and shared
        # rates to fixed source regions independently of the emitted HTML.
        for r, c, box in [
            (0, 0, (38, 482, 557, 505)),
            (1, 0, (38, 507, 236, 546)),
            (1, 1, (237, 507, 313, 546)),
            (1, 2, (314, 507, 395, 546)),
            (1, 3, (396, 507, 469, 546)),
            (1, 4, (470, 507, 557, 546)),
            (2, 1, (237, 547, 313, 586)),
            (2, 2, (314, 547, 395, 626)),
            (2, 3, (396, 547, 469, 586)),
            (2, 4, (470, 547, 557, 626)),
            (3, 1, (237, 587, 313, 626)),
            (3, 2, (396, 587, 469, 626)),
        ]:
            with self.subTest(row=r, cell=c):
                expected = from_original(box)
                self.assertTrue(expected)
                # A failing fixture test must never echo source text.
                self.assertTrue(content(rows[r][c]) == expected, "source cell text differs")


if __name__ == "__main__":
    unittest.main()
