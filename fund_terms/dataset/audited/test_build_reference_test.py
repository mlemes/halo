import unittest

from build_reference_test import combine


def record(document):
    prompt = f"[DOCUMENT]\n{document}\n\nReview date: 2026-06-01"
    return {"country": "US", "messages": [{"content": prompt}]}


class JoinTests(unittest.TestCase):
    def setUp(self):
        self.group = {
            0: record("a b c d"),
            1: record("alpha b c d"),
            2: record("a beta c d"),
            4: record("a b gamma d"),
            6: record("a b c "),
            11: record("alpha beta gamma "),
        }

    def test_join_includes_only_regulatory_and_missing_edits(self):
        self.assertEqual(combine(self.group), record("alpha b c ")["messages"][0]["content"])

    def test_invalid_control(self):
        self.group[11] = record("different")
        with self.assertRaisesRegex(ValueError, "reproduce"):
            combine(self.group)

    def test_conflicting_edits(self):
        self.group[6] = record("x c d")
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            combine(self.group)
