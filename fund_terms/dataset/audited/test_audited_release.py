import unittest

from audited_release import ballot_status, compose, pick
from reference_labels import paired_answer
from test_reference_labels import NEW, f, row


class AuditTests(unittest.TestCase):
    def test_splits(self):
        for split in ("train", "validation", "test_oot"):
            orig = row(0, [f("insufficient_information", "c1")], split=split)
            var = row(2, [f("insufficient_information", "c1")] + NEW[2], split=split)
            self.assertEqual(paired_answer(orig, var, split)["findings"], NEW[2])
            var["split"] = "other"
            with self.assertRaises(ValueError):
                paired_answer(orig, var, split)

    def test_two_clean_required(self):
        clean = {"verdict": "clean", "evidence": "", "reason": "consistent"}
        missing = {"verdict": "missing", "evidence": "excerpt", "reason": "omitted"}
        self.assertEqual(ballot_status(clean, clean, None), "accepted")
        self.assertEqual(ballot_status(clean, missing, clean), "accepted")
        self.assertEqual(ballot_status(None, clean, clean), "accepted")
        self.assertEqual(ballot_status(clean, missing, None), "quarantine")
        self.assertEqual(ballot_status(None, None, clean), "quarantine")
        self.assertEqual(ballot_status(missing, missing, None), "insufficient")

    def test_joins_and_conflicts(self):
        base = "a" + " " * 90 + "b"
        self.assertEqual(compose(base, [(0, 1, "alpha"), (91, 92, "beta")]), "alpha" + " " * 90 + "beta")
        self.assertIsNone(compose(base, [(0, 4, "alpha"), (1, 2, "beta")]))
        self.assertIsNone(compose(base, [(2, 2, "one"), (2, 2, "two")]))

    def test_selection_caps(self):
        options = [{"id": str(i), "source_sha256": str(i), "version": 0} for i in range(3)]
        self.assertEqual(len({r["id"] for r in pick(options, 5, 3)}), 3)
        with self.assertRaises(ValueError):
            pick(options, 4, 1)
