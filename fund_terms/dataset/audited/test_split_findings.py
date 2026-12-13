import copy
import json
import unittest

from split_findings import convert

PROMPTS = {"BR": "NOVO PROMPT BR\n", "US": "NEW US PROMPT\n"}
MARKERS = {"BR": "[CONTEXTO REGULATÓRIO]", "US": "[REGULATORY CONTEXT]"}


def make_row(
    country="BR", findings=None, overall="ok", suffix=" texto ção\n[X]\n[CONTEXTO REGULATÓRIO] again", extra=None
):
    if findings is None:
        findings = []
    assistant = {"overall": overall, "findings": findings}
    if extra:
        assistant.update(extra)
    return {
        "country": country,
        "id": "r1",
        "messages": [
            {"role": "user", "content": "old prefix\n" + MARKERS[country] + suffix},
            {"role": "assistant", "content": json.dumps(assistant, ensure_ascii=False)},
        ],
    }


def findings_of(row):
    return json.loads(row["messages"][1]["content"])["findings"]


class ConvertTests(unittest.TestCase):
    def test_replaces_prefix_br_preserves_suffix(self):
        row = make_row("BR")
        suffix = row["messages"][0]["content"].split(MARKERS["BR"], 1)[1]
        out = convert(row, PROMPTS)
        self.assertEqual(out["messages"][0]["content"], PROMPTS["BR"] + MARKERS["BR"] + suffix)

    def test_replaces_prefix_us(self):
        row = make_row("US", suffix="\nfoo")
        out = convert(row, PROMPTS)
        self.assertEqual(out["messages"][0]["content"], PROMPTS["US"] + MARKERS["US"] + "\nfoo")

    def test_uses_first_marker(self):
        row = make_row("BR", suffix="a" + MARKERS["BR"] + "b")
        out = convert(row, PROMPTS)
        self.assertEqual(out["messages"][0]["content"], PROMPTS["BR"] + MARKERS["BR"] + "a" + MARKERS["BR"] + "b")

    def test_conflict_with_provisions_becomes_regulatory_violation(self):
        f = [{"type": "conflict", "provision_ids": ["a", "b"], "evidence": "e"}]
        out = convert(make_row(findings=f), PROMPTS)
        self.assertEqual(findings_of(out)[0]["type"], "regulatory_violation")

    def test_conflict_with_empty_list_becomes_internal_inconsistency(self):
        f = [{"type": "conflict", "provision_ids": [], "evidence": "e"}]
        out = convert(make_row(findings=f), PROMPTS)
        self.assertEqual(findings_of(out)[0]["type"], "internal_inconsistency")

    def test_insufficient_information_unchanged(self):
        f = [{"type": "insufficient_information", "provision_ids": [], "evidence": "e"}]
        out = convert(make_row(findings=f), PROMPTS)
        self.assertEqual(findings_of(out), f)

    def test_preserves_other_fields_overall_order_and_evidence(self):
        f = [
            {"type": "conflict", "provision_ids": ["a"], "evidence": "ção", "extra": {"k": [1, 2]}},
            {"type": "insufficient_information", "note": "n"},
            {"type": "conflict", "provision_ids": [], "evidence": "x"},
        ]
        out = convert(make_row(findings=f, overall="fail", extra={"other": 5}), PROMPTS)
        data = json.loads(out["messages"][1]["content"])
        self.assertEqual(data["overall"], "fail")
        self.assertEqual(data["other"], 5)
        exp = copy.deepcopy(f)
        exp[0]["type"] = "regulatory_violation"
        exp[2]["type"] = "internal_inconsistency"
        self.assertEqual(data["findings"], exp)
        self.assertEqual(out["country"], "BR")
        self.assertEqual(out["id"], "r1")

    def test_serialization_ensure_ascii_false_default_separators(self):
        f = [{"type": "conflict", "provision_ids": ["a"], "evidence": "ção"}]
        out = convert(make_row(findings=f, overall="ação"), PROMPTS)
        expected = json.dumps(
            {
                "overall": "ação",
                "findings": [{"type": "regulatory_violation", "provision_ids": ["a"], "evidence": "ção"}],
            },
            ensure_ascii=False,
        )
        self.assertEqual(out["messages"][1]["content"], expected)
        self.assertIn("ção", out["messages"][1]["content"])

    def test_does_not_mutate_input(self):
        f = [{"type": "conflict", "provision_ids": ["a"], "evidence": "e"}]
        row = make_row(findings=f)
        snap = copy.deepcopy(row)
        prompts = copy.deepcopy(PROMPTS)
        out = convert(row, prompts)
        self.assertEqual(row, snap)
        self.assertEqual(prompts, PROMPTS)
        self.assertIsNot(out, row)

    def test_unknown_type_raises(self):
        f = [{"type": "weird", "evidence": "e"}]
        with self.assertRaises(ValueError):
            convert(make_row(findings=f), PROMPTS)

    def test_malformed_conflict_citations_raise(self):
        bad = [
            {"type": "conflict", "evidence": "e"},
            {"type": "conflict", "provision_ids": None},
            {"type": "conflict", "provision_ids": "a"},
            {"type": "conflict", "provision_ids": ["a", ""]},
            {"type": "conflict", "provision_ids": ["a", "  "]},
            {"type": "conflict", "provision_ids": ["a", 1]},
        ]
        for finding in bad:
            with self.subTest(finding=finding), self.assertRaises(ValueError):
                convert(make_row(findings=[finding]), PROMPTS)

    def test_missing_marker_raises(self):
        row = make_row("BR")
        row["messages"][0]["content"] = "no marker here"
        with self.assertRaises(ValueError):
            convert(row, PROMPTS)

    def test_wrong_country_marker_raises(self):
        row = make_row("BR")
        row["messages"][0]["content"] = "p " + MARKERS["US"] + " x"
        with self.assertRaises(ValueError):
            convert(row, PROMPTS)


if __name__ == "__main__":
    unittest.main()
