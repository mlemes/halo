import copy
import unittest

import audit_consensus
from audit_consensus import resolve


def rep(verdict, evidence=None, reason="because"):
    if evidence is None:
        evidence = "" if verdict in ("clean", "uncertain") else "quote"
    return {"verdict": verdict, "evidence": evidence, "reason": reason}


class ResolveTests(unittest.TestCase):
    def test_two_clean_accepted(self):
        self.assertEqual(resolve(rep("clean"), rep("clean")), "accepted")

    def test_two_regulatory_excluded(self):
        self.assertEqual(resolve(rep("regulatory"), rep("regulatory")), "excluded")

    def test_two_internal_excluded(self):
        self.assertEqual(resolve(rep("internal"), rep("internal")), "excluded")

    def test_two_missing_insufficient(self):
        self.assertEqual(resolve(rep("missing"), rep("missing")), "insufficient")

    def test_two_uncertain_quarantine(self):
        self.assertEqual(resolve(rep("uncertain"), rep("uncertain")), "quarantine")

    def test_first_two_disagree_no_third_adjudicate(self):
        self.assertEqual(resolve(rep("clean"), rep("missing")), "adjudicate")
        self.assertEqual(resolve(rep("regulatory"), rep("internal")), "adjudicate")

    def test_third_breaks_tie(self):
        self.assertEqual(resolve(rep("clean"), rep("missing"), rep("clean")), "accepted")
        self.assertEqual(resolve(rep("clean"), rep("missing"), rep("missing")), "insufficient")
        self.assertEqual(resolve(rep("regulatory"), rep("internal"), rep("internal")), "excluded")
        self.assertEqual(resolve(rep("clean"), rep("uncertain"), rep("uncertain")), "quarantine")

    def test_three_way_disagreement_quarantine(self):
        self.assertEqual(resolve(rep("clean"), rep("missing"), rep("internal")), "quarantine")
        self.assertEqual(resolve(rep("regulatory"), rep("internal"), rep("clean")), "quarantine")

    def test_first_two_agree_third_ignored(self):
        self.assertEqual(resolve(rep("clean"), rep("clean"), rep("missing")), "accepted")

    def test_regulatory_internal_not_agreement(self):
        self.assertNotEqual(resolve(rep("regulatory"), rep("internal")), "excluded")

    def test_empty_evidence_allowed_for_clean_and_uncertain(self):
        self.assertEqual(resolve(rep("clean", ""), rep("clean", "")), "accepted")
        self.assertEqual(resolve(rep("uncertain", ""), rep("uncertain", "")), "quarantine")

    def test_extra_keys_tolerated(self):
        a = rep("clean")
        a["confidence"] = 0.9
        self.assertEqual(resolve(a, rep("clean")), "accepted")

    def test_no_mutation(self):
        a, b, c = rep("clean"), rep("missing"), rep("missing")
        a["x"] = [1]
        before = copy.deepcopy((a, b, c))
        resolve(a, b, c)
        self.assertEqual((a, b, c), before)


class ValidationTests(unittest.TestCase):
    def bad(self, report, position=0):
        reports = [rep("clean"), rep("clean")]
        reports[position] = report
        with self.assertRaises(ValueError):
            resolve(*reports)

    def test_non_dict(self):
        for v in (None, "clean", [], 1):
            self.bad(v)
            self.bad(v, 1)

    def test_missing_keys(self):
        for k in ("verdict", "evidence", "reason"):
            r = rep("clean")
            del r[k]
            self.bad(r)

    def test_bad_verdict(self):
        for v in ("Clean", "ok", "", None, 1, ["clean"]):
            self.bad(rep("clean") | {"verdict": v})

    def test_blank_reason(self):
        for v in ("", "   ", "\n", None, 3):
            self.bad(rep("clean") | {"reason": v})

    def test_evidence_must_be_string(self):
        for v in (None, 3, ["x"]):
            self.bad(rep("clean") | {"evidence": v})
            self.bad(rep("uncertain") | {"evidence": v})

    def test_blank_evidence_rejected_for_findings(self):
        for verdict in ("regulatory", "internal", "missing"):
            for ev in ("", "  \t"):
                self.bad(rep(verdict, ev))

    def test_third_validated(self):
        with self.assertRaises(ValueError):
            resolve(rep("clean"), rep("clean"), {"verdict": "bogus"})
        with self.assertRaises(ValueError):
            resolve(rep("clean"), rep("missing"), "nope")


class NoIOTests(unittest.TestCase):
    def test_module_has_no_io_imports(self):
        for name in ("os", "sys", "subprocess", "socket", "requests", "pathlib"):
            self.assertFalse(hasattr(audit_consensus, name), name)


if __name__ == "__main__":
    unittest.main()
