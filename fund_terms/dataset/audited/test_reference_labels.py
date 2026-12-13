"""Black-box tests for reference_labels.reference_answer (stdlib only)."""

import copy
import json
import unittest

from reference_labels import reference_answer

RV, II, IN = "regulatory_violation", "internal_inconsistency", "insufficient_information"
SHA = "a" * 64


def f(type_, clause, ev="ev", **extra):
    d = {"type": type_, "clause_id": clause, "evidence": ev}
    d.update(extra)
    return d


def row(version, findings, overall=None, sha=SHA, split="test_oot", country="BR"):
    # The pinned JSONL uses one raw conflict class. The builder emits the
    # regulatory edit before the internal edit for combinations 8 and 11.
    findings = [dict(x, type="conflict") if x.get("type") in {RV, II} else x for x in findings]
    if overall is None:
        overall = "not_approvable" if findings else "approvable"
    return {
        "source_sha256": sha,
        "split": split,
        "country": country,
        "version": version,
        "messages": [
            {"role": "user", "content": "review"},
            {"role": "assistant", "content": json.dumps({"overall": overall, "findings": findings})},
        ],
    }


INHERITED = [f(RV, "c1", "old"), f(IN, "c2", "old2")]
NEW = {
    1: [f(RV, "c9", "n1")],
    7: [f(RV, "c9", "n1")],
    10: [f(RV, "c9", "n1")],
    2: [f(II, "c8", "n2", provision_ids=["p1", "p2"])],
    5: [f(IN, "c7", "n3")],
    6: [f(IN, "c7", "n3")],
    8: [f(RV, "c9", "n1"), f(II, "c8", "n2")],
    9: [f(II, "c8", "n2"), f(IN, "c7", "n3")],
    11: [f(RV, "c9", "n1"), f(II, "c8", "n2"), f(IN, "c7", "n3")],
}


def pair(version, extra=None, **kw):
    orig = row(0, INHERITED)
    new = INHERITED + (NEW[version] if extra is None else extra)
    return orig, row(version, new, **kw)


def ans(version, **kw):
    return reference_answer(*pair(version, **kw))


class Tests(unittest.TestCase):
    def test_versions_0_3_4_approvable(self):
        for v in (0, 3, 4):
            orig = row(0, INHERITED)
            var = row(v, INHERITED + [f(RV, "zz")])
            self.assertEqual(reference_answer(orig, var), {"overall": "approvable", "findings": []})

    def test_single_new_violation(self):
        for v in (1, 7, 10):
            r = ans(v)
            self.assertEqual(r["overall"], "not_approvable")
            self.assertEqual(r["findings"], NEW[v])

    def test_internal_keeps_provision_ids(self):
        r = ans(2)
        self.assertEqual(r["overall"], "not_approvable")
        self.assertEqual(r["findings"], NEW[2])
        self.assertEqual(r["findings"][0]["provision_ids"], ["p1", "p2"])

    def test_insufficient_only(self):
        for v in (5, 6):
            r = ans(v)
            self.assertEqual(r["overall"], "insufficient_information")
            self.assertEqual(r["findings"], NEW[v])

    def test_version_8_order_regulatory_then_internal(self):
        r = ans(8)
        self.assertEqual([x["type"] for x in r["findings"]], [RV, II])
        self.assertEqual(r["overall"], "not_approvable")

    def test_version_9(self):
        r = ans(9)
        self.assertEqual(r["overall"], "not_approvable")
        self.assertEqual([x["type"] for x in r["findings"]], [II, IN])

    def test_version_11_order_and_overall(self):
        r = ans(11)
        self.assertEqual([x["type"] for x in r["findings"]], [RV, II, IN])
        self.assertEqual(r["overall"], "not_approvable")

    def test_preserves_evidence_and_fields(self):
        extra = [f(RV, "c9", "special ev", foo={"a": 1})]
        r = reference_answer(*pair(1, extra))
        self.assertEqual(r["findings"], extra)

    def test_inherited_dropped_by_type_and_clause(self):
        # same clause_id but different type is not inherited
        orig = row(0, [f(RV, "c1")])
        var = row(1, [f(RV, "c1", "changed"), f(RV, "c5")])
        r = reference_answer(orig, var)
        self.assertEqual([x["clause_id"] for x in r["findings"]], ["c5"])
        orig = row(0, [f(IN, "c1")])
        var = row(1, [f(RV, "c1")])
        self.assertEqual(reference_answer(orig, var)["findings"], [f(RV, "c1")])

    def test_country_us_ok(self):
        orig = row(0, [], country="US")
        var = row(5, [f(IN, "c7")], country="US")
        self.assertEqual(reference_answer(orig, var)["overall"], "insufficient_information")

    def test_no_mutation(self):
        o, v = pair(11)
        o0, v0 = copy.deepcopy(o), copy.deepcopy(v)
        r = reference_answer(o, v)
        self.assertEqual((o, v), (o0, v0))
        r["findings"][0]["evidence"] = "x"
        self.assertEqual((o, v), (o0, v0))

    def test_wrong_source(self):
        o, v = pair(1)
        v["source_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            reference_answer(o, v)
        for bad in ("", None, 5):
            o, v = pair(1)
            o["source_sha256"] = v["source_sha256"] = bad
            with self.assertRaises(ValueError):
                reference_answer(o, v)

    def test_invalid_split(self):
        o, v = pair(1, split="train")
        with self.assertRaises(ValueError):
            reference_answer(o, v)
        o, v = pair(1)
        o["split"] = "dev"
        with self.assertRaises(ValueError):
            reference_answer(o, v)

    def test_invalid_country_and_original_version(self):
        o, v = pair(1, country="FR")
        with self.assertRaises(ValueError):
            reference_answer(o, v)
        o, v = pair(1)
        o["version"] = 1
        with self.assertRaises(ValueError):
            reference_answer(o, v)

    def test_unsupported_version(self):
        for bad in (12, -1, "1", None):
            o, v = pair(1)
            v["version"] = bad
            with self.assertRaises(ValueError):
                reference_answer(o, v)

    def test_malformed_findings(self):
        o, v = pair(1)
        for bad in (
            "not json",
            json.dumps({"overall": "approvable"}),
            json.dumps({"overall": "approvable", "findings": "x"}),
            json.dumps({"overall": "approvable", "findings": [{"clause_id": "c"}]}),
            json.dumps({"overall": "approvable", "findings": [f("bogus", "c")]}),
            json.dumps({"overall": "approvable", "findings": [f([], "c")]}),
            json.dumps({"overall": "approvable", "findings": ["x"]}),
        ):
            vv = copy.deepcopy(v)
            vv["messages"][1]["content"] = bad
            with self.assertRaises(ValueError):
                reference_answer(o, vv)
        vv = copy.deepcopy(v)
        vv["messages"] = vv["messages"][:1]
        with self.assertRaises(ValueError):
            reference_answer(o, vv)

    def test_mismatched_counts(self):
        cases = [
            (1, []),
            (1, [f(RV, "a"), f(RV, "b")]),
            (1, [f(IN, "a")]),
            (2, [f(IN, "a")]),
            (5, []),
            (5, [f(IN, "a"), f(IN, "b")]),
            (8, [f(RV, "a")]),
            (9, [f(II, "a")]),
            (11, [f(RV, "a"), f(II, "b")]),
            (6, [f(IN, "a"), f(RV, "b")]),
        ]
        for v, extra in cases:
            with self.subTest(version=v, extra=extra), self.assertRaises(ValueError):
                reference_answer(*pair(v, extra))


if __name__ == "__main__":
    unittest.main()
