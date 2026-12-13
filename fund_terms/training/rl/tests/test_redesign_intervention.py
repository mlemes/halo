"""Synthetic tests for offline intervention and post-run gates."""

import copy
import json
import unittest
from collections import Counter
from itertools import product

from redesign_decision import evaluate
from redesign_intervention import diagnostics, group_diagnostics, offline_gate

NO_FLAGS = {"unhelpful": False, "contradicted": False}
QUESTION_FLAG = {**NO_FLAGS, "unhelpful": True}
CONTRADICTION_FLAG = {**NO_FLAGS, "contradicted": True}
BLIND_KEY = bytes(range(32))
COUNTRIES = ("BR", "US")
VERDICTS = ("approvable", "insufficient_information", "not_approvable")
ARMS = ("sft", "a", "b")
CHECKPOINTS = {
    arm: {"id": f"synthetic-{arm}", "step": step, "final_step": step}
    for arm, step in zip(ARMS, (100, 12, 12), strict=True)
}
EVIDENCE = {"label_set_id": "synthetic-fresh", "blind": True, "independent": True, "fresh": True}
SHORTCUT_EVIDENCE = {"boilerplate": {"evidence_id": "synthetic-audit", "independent": True}}


def filing_answer(verdict, index):
    question = {
        "type": "insufficient_information",
        "clause_id": "q",
        "document_evidence_ids": [],
        "provision_ids": ["R1"],
        "explanation": "The date is missing",
        "edit": None,
        "question": f"What is the date for event {index}?",
    }
    defect = {
        **question,
        "type": "regulatory_violation",
        "clause_id": "d",
        "question": None,
        "edit": {"current_span": "an indefinite date", "replacement_span": "January 1"},
    }
    findings = {
        "approvable": [],
        "insufficient_information": [question],
        "not_approvable": [question, defect],
    }[verdict]
    return json.dumps({"overall": verdict, "findings": findings})


def synthetic_groups(per_cell=32):
    arm_a, arm_b, groups = [], [], []
    block_order = (
        entry
        for start in range(0, per_cell, 8)
        for entry in product(COUNTRIES, VERDICTS, range(start, min(start + 8, per_cell)))
    )
    for country, verdict, i in block_order:
        case_id = f"{country}-{verdict}-{i}"
        flags = [QUESTION_FLAG, NO_FLAGS, NO_FLAGS, None]
        a, b = [0.75, 0.625, 0.25, 0.0], [0.55, 0.625, 0.25, 0.0]
        if verdict == "approvable":
            flags = [NO_FLAGS] * 3 + [None]
            a = b = [1.0, 1.0, 1.0, 0.0]
        answers = [filing_answer(verdict, j) for j in range(3)] + [" "]
        row = {
            "prompt": [{"role": "user", "content": f"Filing {case_id}"}],
            "completions": [[{"role": "assistant", "content": answer}] for answer in answers],
        }
        arm_a.append(copy.deepcopy({**row, "rewards": a}))
        arm_b.append(copy.deepcopy({**row, "rewards": b}))
        groups.append(
            {
                "case_id": case_id,
                "country": country,
                "verdict": verdict,
                "scores": [
                    {"reward": reward, "correct": j != 3, "M": int(j < 2 and verdict != "approvable"), "flags": flag}
                    for j, (reward, flag) in enumerate(zip(a, flags, strict=True))
                ],
            }
        )
    return arm_a, arm_b, groups


class InterventionTests(unittest.TestCase):
    def test_group_computes_real_normalized_contrast_and_ablation(self):
        correct = [True, True, True, False]
        result = group_diagnostics([0.75, 0.625, 0.25, 0.0], correct, [QUESTION_FLAG, NO_FLAGS, NO_FLAGS, None])
        self.assertEqual(result["contrast"][:2], (1, 0))
        self.assertAlmostEqual(result["contrast"][2], 0.62380992, places=5)
        self.assertTrue(result["reversal"])
        self.assertEqual(result["rank_changes"], {"b": 1, "without_question": 0})
        self.assertIsNone(result["without_question"])
        both = {**QUESTION_FLAG, "contradicted": True}
        corroborated = group_diagnostics([0.75, 0.625, 0.25, 0.0], correct, [both, NO_FLAGS, NO_FLAGS, None])
        self.assertEqual(corroborated["rewards_b"][0], 0.55)
        self.assertEqual(corroborated["without_question"], corroborated["contrast"])
        tied = group_diagnostics([0.75, 0.75, 0.75, 0.75], [True] * 4, [CONTRADICTION_FLAG] + [NO_FLAGS] * 3)
        self.assertFalse(tied["reversal"])
        self.assertEqual(tied["rank_changes"]["b"], 3)
        unchanged = group_diagnostics([0.75] * 4, [True] * 4, [NO_FLAGS] * 4)
        self.assertIsNone(unchanged["contrast"])
        self.assertEqual(unchanged["advantages"]["b"], [0.0] * 4)
        only_one_correct = group_diagnostics(
            [0.75, 0, 0, 0], [True, False, False, False], [QUESTION_FLAG] + [NO_FLAGS] * 3
        )
        self.assertIsNone(only_one_correct["contrast"])

    def test_roundoff_ties_do_not_reverse_ranks(self):
        result = group_diagnostics(
            [0.60, 0.40, 0.20, 0.0], [True, True, True, False], [QUESTION_FLAG, NO_FLAGS, NO_FLAGS, None]
        )
        self.assertEqual(result["rank_changes"]["b"], 1)
        self.assertEqual(result["rank_reversals"]["b"], 0)
        self.assertFalse(result["reversal"])
        near_tie = group_diagnostics([0.1 + 1e-13, 0.1, 0.1, 0.1], [True] * 4, [CONTRADICTION_FLAG] * 4)
        self.assertEqual(near_tie["rank_changes"], {"b": 0, "without_question": 0})

    def test_roundoff_does_not_count_as_activity_change_or_positive_advantage(self):
        a, b, groups = synthetic_groups(1)
        for arm_a, arm_b, group in zip(a, b, groups, strict=True):
            verdict = group["verdict"]
            arm_a["completions"] = arm_b["completions"] = [
                [{"role": "assistant", "content": filing_answer(verdict, j)}] for j in range(4)
            ]
            arm_a["rewards"] = [0.4] * 4
            if verdict == "not_approvable":
                arm_a["rewards"][:3] = [0.6] * 3
            arm_b["rewards"] = arm_a["rewards"].copy()
            flags = [NO_FLAGS] * 4
            if verdict == "not_approvable":
                arm_b["rewards"][:3] = [0.6 - 0.20] * 3
                flags[:3] = [QUESTION_FLAG] * 3
            group["scores"] = [
                {"reward": reward, "correct": True, "M": 0, "flags": flag}
                for reward, flag in zip(arm_a["rewards"], flags, strict=True)
            ]
        report, _, _ = diagnostics(a, b, groups, blind_secret=BLIND_KEY)
        for country in COUNTRIES:
            counts = report["by_country"][country]
            self.assertEqual(counts["b_active_groups"], 0)
            self.assertEqual(counts["b_positive"], 0)
            self.assertEqual(counts["b_positive_without_matched_evidence"], 0)
            self.assertEqual(counts["b_changed_groups"], 1)
            self.assertEqual(counts["without_question_changed_groups"], 0)

        # A uniform penalty preserves the normalized advantages of this active group.
        a, b, groups = synthetic_groups(1)
        index = next(i for i, group in enumerate(groups) if group["verdict"] == "not_approvable")
        a[index]["completions"][-1] = b[index]["completions"][-1] = [
            {"role": "assistant", "content": filing_answer("not_approvable", 3)}
        ]
        a[index]["rewards"] = [0.8, 0.6, 0.4, 0.2]
        b[index]["rewards"] = [reward - 0.20 for reward in a[index]["rewards"]]
        for score, reward in zip(groups[index]["scores"], a[index]["rewards"], strict=True):
            score.update(reward=reward, flags=CONTRADICTION_FLAG, correct=True)
        report, _, _ = diagnostics(a, b, groups, blind_secret=BLIND_KEY)
        self.assertEqual(report["by_country"]["BR"]["b_changed_groups"], 1)
        self.assertEqual(report["by_country"]["BR"]["b_active_groups"], 3)

    def test_group_requires_strict_flags_and_blank_labels(self):
        for flag in ({"unhelpful": 1, "contradicted": False}, {"unhelpful": True}, None):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                group_diagnostics([1] * 4, [True] * 4, [flag, NO_FLAGS, NO_FLAGS, NO_FLAGS])
        with self.assertRaises(ValueError):
            group_diagnostics([1, 0, 0, float("nan")], [True] * 4, [NO_FLAGS] * 4)
        with self.assertRaises(ValueError):
            group_diagnostics([1] * 4, [1] * 4, [NO_FLAGS] * 4)

    def test_diagnostics_preserves_full_groups_and_blinds_review(self):
        arms = synthetic_groups()
        report, items, expected = diagnostics(*arms, blind_secret=BLIND_KEY)
        self.assertEqual(report["prompts"], 192)
        self.assertEqual(set(report["country_verdict"].values()), {32})
        self.assertEqual(Counter(item["country"] for item in items), {"BR": 16, "US": 16})
        self.assertEqual({item["id"] for item in items}, set(expected["sides"]))
        self.assertTrue(all(set(item) == {"id", "country", "prompt", "answers"} for item in items))
        self.assertEqual(report["by_country"]["BR"]["b_rank_reversals"], 64)
        self.assertEqual(report["by_country"]["US"]["without_question_rank_changes"], 0)
        self.assertEqual(report["by_country"]["BR"]["rejection_question_answers"], 96)
        self.assertEqual(report["by_country"]["US"]["unhelpful_on_rejection_prompts"], 32)
        self.assertEqual((report, items, expected), diagnostics(*arms, blind_secret=BLIND_KEY))
        _, other_items, _ = diagnostics(*arms, blind_secret=b"x" * 32)
        self.assertEqual({item["prompt"] for item in items}, {item["prompt"] for item in other_items})
        self.assertTrue(set(expected["sides"]).isdisjoint(item["id"] for item in other_items))
        _, other_sample, _ = diagnostics(*arms, blind_secret=BLIND_KEY, seed=43)
        self.assertNotEqual({item["prompt"] for item in items}, {item["prompt"] for item in other_sample})
        a, b, groups = synthetic_groups(2)
        a[-1]["rewards"][2] = b[-1]["rewards"][2] = groups[-1]["scores"][2]["reward"] = 0.5
        report, _, _ = diagnostics(a, b, groups, blind_secret=BLIND_KEY)
        self.assertEqual(report["by_country"]["US"]["b_positive_without_matched_evidence"], 1)

    def test_diagnostics_rejects_alignment_schema_and_balance_errors(self):
        for defect in ("duplicate", "order", "missing", "unbalanced", "bad_reward", "nonblank_null"):
            a, b, groups = synthetic_groups(2)
            with self.subTest(defect=defect):
                if defect == "duplicate":
                    a[1]["prompt"] = b[1]["prompt"] = a[0]["prompt"]
                elif defect == "order":
                    b[-1]["completions"].reverse()
                elif defect == "missing":
                    a[0]["completions"].pop()
                    b[0]["completions"].pop()
                elif defect == "unbalanced":
                    for rows in (a, b, groups):
                        rows.pop()
                elif defect == "bad_reward":
                    b[-1]["rewards"][0] = 0.75
                else:
                    a[0]["completions"][-1][0]["content"] = b[0]["completions"][-1][0]["content"] = "bad JSON"
                with self.assertRaises(ValueError):
                    diagnostics(a, b, groups, blind_secret=BLIND_KEY)

    def test_offline_gate_requires_votes_and_pinned_rehearsal_and_sponsor(self):
        report, items, expected = diagnostics(*synthetic_groups(), blind_secret=BLIND_KEY)
        sides = expected["sides"]
        run = {
            "inputs_sha256": report["inputs_sha256"],
            "sampler_sha256": "a" * 64,
            "weights_sha256": "b" * 64,
            "settings_sha256": "c" * 64,
            "seed": 42,
            "updates": 12,
            "drop_degenerate_groups": False,
        }
        runs = {"a": run, "b": dict(run)}
        self.assertIsNone(offline_gate(report, items, expected, sides, runs=None)["plan_sha256"])
        pending = offline_gate(report, items, expected, sides, runs=runs)
        self.assertFalse(pending["passed"])
        plan = pending["plan_sha256"]
        rehearsal = {"plan_sha256": plan, **{k: {"a": True, "b": True} for k in ("reloaded", "memory", "stable")}}
        sponsor = {
            "plan_sha256": plan,
            "eligible": True,
            "estimated_cost": 71,
            "remaining_credit": 71,
            "cost_ceiling": 71,
            "measured_cost": True,
            "paid_fallback": False,
        }
        votes = dict(sides)
        br = [item["id"] for item in items if item["country"] == "BR"]
        us = [item["id"] for item in items if item["country"] == "US"]
        votes.update(dict.fromkeys(br[:5] + us[:3], -1))
        self.assertTrue(
            offline_gate(report, items, expected, votes, runs=runs, rehearsal=rehearsal, sponsor=sponsor)["passed"]
        )
        bad_votes = [
            votes | {br[5]: -1},
            votes | {br[0]: True},
            {k: v for k, v in votes.items() if k != br[0]},
            sides | dict.fromkeys(br[:6], -1),
        ]
        for invalid in bad_votes:
            self.assertFalse(offline_gate(report, items, expected, invalid)["checks"]["blind_review"])
        flipped = {key: 1 - side for key, side in sides.items()}
        tampered = expected | {"sides": flipped}
        self.assertFalse(offline_gate(report, items, tampered, flipped)["checks"]["blind_review"])
        wrong_opening = expected | {"opening": "0" * 64}
        self.assertFalse(offline_gate(report, items, wrong_opening, sides)["checks"]["blind_review"])
        self.assertFalse(
            offline_gate(report | {"inputs_sha256": "d" * 64}, items, expected, sides)["checks"]["blind_review"]
        )
        restored = json.loads(json.dumps(expected))
        self.assertTrue(offline_gate(report, items, restored, sides)["checks"]["blind_review"])
        self.assertFalse(offline_gate(report, items[:-1], expected, votes)["checks"]["blind_review"])
        self.assertFalse(
            offline_gate(
                report,
                items,
                expected,
                votes,
                runs=runs,
                rehearsal=rehearsal | {"memory": {"a": True}},
                sponsor=sponsor,
            )["passed"]
        )
        budget_errors = (
            ("eligible", 1),
            ("remaining_credit", float("inf")),
            ("remaining_credit", 70),
            ("estimated_cost", 71.01),
            ("estimated_cost", 0),
            ("estimated_cost", -1),
            ("cost_ceiling", None),
            ("cost_ceiling", 70),
            ("measured_cost", False),
            ("paid_fallback", True),
        )
        for field, value in budget_errors:
            self.assertFalse(
                offline_gate(
                    report, items, expected, votes, runs=runs, rehearsal=rehearsal, sponsor=sponsor | {field: value}
                )["checks"]["sponsor"],
                field,
            )
        mismatches = (("settings_sha256", "d" * 64), ("seed", 41), ("updates", 13), ("drop_degenerate_groups", True))
        for field, value in mismatches:
            altered = {"a": run, "b": {**run, field: value}}
            self.assertFalse(offline_gate(report, items, expected, votes, runs=altered)["checks"]["matched_runs"])
        small, fewer, key = diagnostics(*synthetic_groups(4), blind_secret=BLIND_KEY)
        checks = offline_gate(small, fewer, key, key["sides"])["checks"]
        self.assertFalse(checks["balanced_prompts"])
        self.assertFalse(checks["blind_review"])

    def test_gate_requires_each_48_case_block_to_be_balanced(self):
        partial, items, expected = diagnostics(*synthetic_groups(33), blind_secret=BLIND_KEY)
        self.assertFalse(offline_gate(partial, items, expected, expected["sides"])["checks"]["balanced_prompts"])
        arms = synthetic_groups()
        for rows in arms:
            # Preserve global coverage while swapping different cells across blocks.
            rows[0], rows[56] = rows[56], rows[0]
        shuffled, items, expected = diagnostics(*arms, blind_secret=BLIND_KEY)
        self.assertEqual(set(shuffled["country_verdict"].values()), {32})
        self.assertFalse(offline_gate(shuffled, items, expected, expected["sides"])["checks"]["balanced_prompts"])


def validation_rows():
    for country, i in product(COUNTRIES, range(27)):
        gap = i < 25
        verdict = "not_approvable" if gap else "approvable"
        findings = 2 * int(gap)
        yield {
            "case_id": f"{country}-{i}",
            "family": f"{country}-{i % 6}",
            "country": country,
            "seed": 42,
            "gold_verdict": verdict,
            "gold_findings": findings,
            "gold_gaps": int(gap),
            "answers": {
                arm: {
                    "verdict": verdict,
                    "parsed": True,
                    "seed": 42,
                    "predicted_findings": findings,
                    "matched_strict": findings,
                    "useful_gaps": int(gap and arm == "b"),
                    "false_accusation": False,
                    "shortcuts": {"boilerplate": arm == "a"},
                }
                for arm in ARMS
            },
        }


class DecisionTests(unittest.TestCase):
    def decide(self, rows, **overrides):
        options = {
            "checkpoints": CHECKPOINTS,
            "evidence": EVIDENCE,
            "shortcut_evidence": SHORTCUT_EVIDENCE,
            "samples": 250,
        }
        return evaluate(rows, **(options | overrides))

    def test_validation_gates_win_with_independently_confirmed_shortcut(self):
        rows = list(validation_rows())
        result = self.decide(rows)
        self.assertTrue(result["passed"])
        self.assertEqual(result["prevention"], ["boilerplate"])
        self.assertEqual(result, self.decide(reversed(rows)))
        self.assertEqual(result["metrics"]["US"]["useful_question"]["filings"], 25)
        self.assertEqual(result["metrics"]["BR"]["useful_question"]["paired"]["b-a"]["ci95"], [1.0, 1.0])
        self.assertEqual(result["metrics"]["all"]["shortcut:boilerplate"]["rates"], {"sft": 0, "a": 1, "b": 0})
        self.assertEqual(self.decide(rows, shortcut_evidence={})["prevention"], [])
        for row in rows:
            row["answers"]["sft"]["shortcuts"]["boilerplate"] = True
        self.assertEqual(self.decide(rows)["prevention"], [])

    def test_gates_block_one_filing_regressions_and_unverified_inputs(self):
        rows = list(validation_rows())
        rows[0]["answers"]["b"].update(verdict="approvable", predicted_findings=0, matched_strict=0, useful_gaps=0)
        rows[25]["answers"]["b"].update(verdict="not_approvable", predicted_findings=1, false_accusation=True)
        result = self.decide(rows)
        self.assertFalse(result["passed"])
        self.assertEqual(result["prevention"], [])
        for metric in ("false_approval", "false_accusation", "strict_f1"):
            self.assertFalse(result["checks"][metric])
        self.assertFalse(self.decide(rows, evidence=None)["checks"]["validation_evidence"])
        checkpoints = copy.deepcopy(CHECKPOINTS)
        checkpoints["b"]["step"] -= 1
        self.assertFalse(self.decide(rows, checkpoints=checkpoints)["checks"]["final_checkpoints"])

    def test_missing_subsets_and_uncertain_improvement_fail(self):
        rows = list(validation_rows())
        only_br = [row for row in rows if row["country"] == "BR"]
        self.assertFalse(self.decide(only_br)["checks"]["subsets"])
        for row in rows:
            row["answers"]["b"]["useful_gaps"] = int(row["family"] == "BR-0" and row["gold_gaps"] > 0)
        result = self.decide(rows)
        useful = result["metrics"]["all"]["useful_question"]["paired"]["b-a"]
        self.assertGreaterEqual(useful["delta"], 0.05)
        self.assertEqual(useful["ci95"][0], 0.0)
        self.assertFalse(result["checks"]["useful_question"])
        with self.assertRaises(ValueError):
            self.decide(rows + rows[:1])

    def test_useful_questions_average_fraction_of_gaps_per_filing_including_rejections(self):
        rows = list(validation_rows())
        for row in rows:
            if row["gold_gaps"] and row["case_id"].endswith("-0"):
                row.update(gold_gaps=2, gold_findings=3)
        result = self.decide(rows)
        useful = result["metrics"]["BR"]["useful_question"]
        self.assertEqual(useful["filings"], 25)
        self.assertEqual(useful["rates"]["b"], (24 + 0.5) / 25)
        self.assertEqual(useful["paired"]["b-a"]["delta"], (24 + 0.5) / 25)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["metrics"]["BR"]["strict_f1"]["rates"]["b"], (26 + 4 / 5) / 27)

    def test_false_accusation_uses_only_clean_filings(self):
        rows = list(validation_rows())
        for row in rows:
            if row["gold_gaps"]:
                row["answers"]["b"]["false_accusation"] = True
        result = self.decide(rows)
        self.assertTrue(result["checks"]["false_accusation"])
        self.assertEqual(result["metrics"]["all"]["false_accusation"]["filings"], 4)
        self.assertEqual(result["metrics"]["all"]["false_accusation"]["rates"]["b"], 0)
        rows[25]["answers"]["b"].update(verdict="not_approvable", predicted_findings=1, false_accusation=True)
        result = self.decide(rows)
        self.assertEqual(result["metrics"]["all"]["false_accusation"]["rates"]["b"], 1 / 4)
        self.assertFalse(result["checks"]["false_accusation"])
        self.assertEqual(result["metrics"]["all"]["false_approval"]["filings"], 50)

    def test_unsupported_country_subsets_leave_metric_gates_unready(self):
        rows = list(validation_rows())
        no_clean = [row for row in rows if row["country"] == "BR" or row["gold_findings"]]
        no_defects = copy.deepcopy(rows)
        no_gaps = copy.deepcopy(rows)
        for row in no_defects:
            if row["country"] == "US" and row["gold_gaps"]:
                row.update(gold_verdict="insufficient_information", gold_findings=1)
                for answer in row["answers"].values():
                    answer.update(verdict="insufficient_information", predicted_findings=1, matched_strict=1)
        for row in no_gaps:
            if row["country"] == "US":
                row["gold_gaps"] = 0
                for answer in row["answers"].values():
                    answer["useful_gaps"] = 0
        for subset in (no_clean, no_defects, no_gaps):
            result = self.decide(subset)
            self.assertFalse(result["passed"])
            self.assertFalse(result["checks"]["subsets"])
            self.assertEqual(result["prevention"], [])
            for metric in ("useful_question", "false_approval", "false_accusation", "strict_f1"):
                self.assertFalse(result["checks"][metric], metric)
        metric = self.decide(no_clean)["metrics"]["US"]["false_accusation"]
        self.assertEqual(metric["filings"], 0)
        self.assertIsNone(metric["rates"]["b"])
        self.assertIsNone(metric["paired"]["b-a"]["ci95"])

    def test_invalid_outputs_earn_zero_even_on_a_clean_filing(self):
        rows = list(validation_rows())
        for i in (0, 25):
            rows[i]["answers"]["b"].update(
                verdict=None,
                parsed=False,
                predicted_findings=0,
                matched_strict=0,
                useful_gaps=0,
            )
        result = self.decide(rows)
        br = result["metrics"]["BR"]
        self.assertEqual(br["useful_question"]["rates"]["b"], 24 / 25)
        self.assertEqual(br["strict_f1"]["rates"]["b"], 25 / 27)
        self.assertEqual(br["false_approval"]["rates"]["b"], 0)
        self.assertEqual(br["false_accusation"]["rates"]["b"], 0)
        self.assertFalse(result["passed"])

    def test_inconsistent_filing_and_answer_labels_raise(self):
        for change in ({"gold_gaps": 3}, {"gold_findings": 1}, {"gold_verdict": "approvable"}, {"gap": False}):
            rows = list(validation_rows())
            rows[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decide(rows)
        for change in (
            {"verdict": "approvable"},
            {"useful_gaps": 2},
            {"useful_gaps": True},
            {"matched_strict": 3},
            {"parsed": False},
            {"seed": True},
        ):
            rows = list(validation_rows())
            rows[0]["answers"]["b"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decide(rows)

    def test_multiple_matched_seeds_are_paired_within_each_filing(self):
        rows = list(validation_rows())
        extra = copy.deepcopy(rows)
        for row in extra:
            row["seed"] = 43
            for answer in row["answers"].values():
                answer["seed"] = 43
            row["answers"]["b"]["useful_gaps"] = 0
        third = copy.deepcopy(extra)
        for row in third:
            row["seed"] = 44
            for answer in row["answers"].values():
                answer["seed"] = 44
        combined = rows + extra + third
        result = self.decide(combined)
        self.assertTrue(result["passed"])
        self.assertEqual(result, self.decide(reversed(combined)))
        useful = result["metrics"]["all"]["useful_question"]
        self.assertEqual(useful["filings"], 50)
        self.assertEqual(useful["rates"]["b"], 1 / 3)
        paired = useful["paired"]["b-a"]
        self.assertAlmostEqual(paired["delta"], 1 / 3)
        for endpoint in paired["ci95"]:
            self.assertAlmostEqual(endpoint, 1 / 3)
        incomplete = self.decide(combined[:-1])
        self.assertFalse(incomplete["passed"])
        self.assertFalse(incomplete["checks"]["matched_seeds"])
        self.assertFalse(incomplete["checks"]["useful_question"])
        self.assertEqual(incomplete["prevention"], [])
        metric = incomplete["metrics"]["all"]["useful_question"]
        self.assertIsNone(metric["rates"]["b"])
        self.assertEqual(metric["paired"]["b-a"], {"delta": None, "ci95": None})
        with self.assertRaisesRegex(ValueError, "duplicated"):
            self.decide(combined + extra[:1])
        extra[0]["answers"]["b"]["seed"] = 42
        with self.assertRaisesRegex(ValueError, "mismatched seed"):
            self.decide(combined)
        extra[0]["answers"]["b"]["seed"] = 43
        extra[0]["family"] = "another-family"
        with self.assertRaisesRegex(ValueError, "labels differ across seeds"):
            self.decide(combined)
