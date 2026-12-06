import tempfile
import unittest
from pathlib import Path

from process_local_sources import extract_html, extract_local_text


class SecSourceTests(unittest.TestCase):
    def source(self, content):
        tmp = tempfile.NamedTemporaryFile(delete=False)
        self.addCleanup(Path(tmp.name).unlink)
        tmp.write(content.encode())
        tmp.close()
        return Path(tmp.name)

    def test_edgar_primary_fixed_width_and_exhibit(self):
        path = self.source('<DOCUMENT>\n<TYPE>497\n<SEQUENCE>1\n<TEXT>\n<PAGE>\nFUND\n<TABLE>\n<S>      <C>\nAlpha    42\n</TABLE>\n</TEXT>\n</DOCUMENT>\n<DOCUMENT>\n<SEQUENCE>2\n<TEXT>encoded exhibit</TEXT>\n</DOCUMENT>')
        text = extract_local_text(path)
        self.assertIn('Alpha    42', text)
        self.assertNotIn('<TABLE>', text)
        self.assertNotIn('encoded exhibit', text)

    def test_page_only_and_ordinary_text(self):
        self.assertEqual(extract_local_text(self.source('<PAGE>\n  first    second\n')), 'first    second')
        self.assertEqual(extract_local_text(self.source('Reference <C> and text')), 'Reference <C> and text')

    def test_hidden_xbrl_and_visible_inline_text(self):
        path = self.source('<html><body><div style="display:none"><ix:header><ix:hidden><ix:nonNumeric>falsefalse</ix:nonNumeric></ix:hidden></ix:header></div><p>Section <b>23</b>(c)-3 and inter<b>national</b> shares</p><table><tr><td>A</td><td>B</td></tr></table></body></html>')
        text, tables, _ = extract_html(path)
        self.assertNotIn('falsefalse', text)
        self.assertIn('Section 23(c)-3 and international shares', text)
        self.assertEqual(tables[0]['rows'], [['A', 'B']])

    def test_sec_invisible_spacing_spans(self):
        path = self.source('<p>N<span style="font-size:1pt;color:#fcfcfc">x</span>ie<span style="font-size:1pt;color:#fcfcfc">xxxxxx</span>mehr<span style="font-size:1pt;color:#fcfcfc">,</span></p>')
        text, _, _ = extract_html(path)
        self.assertEqual(text, 'Nie mehr,')

    def test_inline_cell_fragments_preserve_source_adjacency(self):
        text, tables, _ = extract_html(self.source('<table><tr><td>10<b>%</b></td><td>inter<b>national</b> shares</td></tr></table>'))
        self.assertIn('10%', text)
        self.assertEqual(tables[0]['rows'], [['10%', 'international shares']])
        self.assertEqual(tables[0]['origin'], 'native_html_markup')
        self.assertEqual(tables[0]['semantic_role'], 'unverified')

    def test_ambiguous_submission_fails(self):
        with self.assertRaises(RuntimeError):
            extract_local_text(self.source('<DOCUMENT>\n<SEQUENCE>2\n<TEXT>exhibit</TEXT>\n</DOCUMENT>'))


if __name__ == '__main__':
    unittest.main()
