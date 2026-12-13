# SPDX-License-Identifier: Apache-2.0
"""Synthetic tests for the opt-in audit and scorer."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import audited_rl
import audited_score
import redesign
import redesign_score

from fund_terms.results import signal_v6

SPAN = "The management fee is 8% per year."
LIMIT = "Fees may not exceed 2% per year."
FILING = "The manager is Alpha Partners."
PROMPT = (
    f"[REGULATORY CONTEXT]\n[r-fee] {LIMIT}\n"
    "[r-other] Appoint an independent auditor.\n"
    "[r-custody] The manager must identify the appointed custodian.\n"
    f"[DOCUMENT]\n[c-1] {SPAN}\n[c-2] {FILING}\n"
    "\nReview date: 2026-06-01"
)
APPROVAL = {"overall": "approvable", "findings": []}
MISSING = "insufficient_information"


def repair(**overrides):
    return {
        "type": "regulatory_violation",
        "clause_id": "c-1",
        "document_evidence_ids": ["c-1"],
        "provision_ids": ["r-fee"],
        "explanation": "The fee exceeds the limit.",
        "edit": {"current_span": SPAN, "replacement_span": "The management fee is 2% per year."},
        "question": None,
        **overrides,
    }


def question(text="Who is the custodian appointed by the manager?", **overrides):
    return {
        "type": MISSING,
        "clause_id": "hidden",
        "document_evidence_ids": ["alias"],
        "provision_ids": ["r-custody"],
        "explanation": "The identity is missing.",
        "edit": None,
        "question": text,
        **overrides,
    }


def response(*findings):
    verdict = "not_approvable" if any(f["type"] != MISSING for f in findings) else MISSING
    return {"overall": verdict, "findings": list(findings)} if findings else APPROVAL


def score(ref, *preds, prompt=PROMPT, **kwargs):
    return redesign_score.task_score(prompt, response(*ref), json.dumps(response(*preds)), **kwargs)


class ScoreTests(unittest.TestCase):
    def test_no_verdict_points_and_no_false_approval(self):
        ref = question()
        wrong = question("What is the weather in Boston?")
        self.assertEqual(score([ref], wrong)["reward"], 0.0)
        self.assertTrue(score([ref], wrong)["correct"])
        self.assertFalse(score([ref])["correct"])
        self.assertEqual(score([ref])["reward"], 0.0)
        self.assertEqual(score([])["reward"], 1.0)
        self.assertFalse(redesign_score.task_score(PROMPT, response(ref), "  ")["valid"])

    def test_per_reference_variants_used_for_location_and_action(self):
        ref = question()
        paraphrase = question("Identify the safekeeping institution responsible for assets.")
        key = redesign_score.reference_identity(PROMPT, response(ref), 0)
        self.assertEqual(score([ref], paraphrase)["reward"], 0.0)
        variants = {key: [paraphrase["question"]]}
        self.assertEqual(score([ref], paraphrase, variants=variants)["U"], 1)
        self.assertEqual(score([ref], paraphrase, variants=variants, prompt=PROMPT + "\n")["U"], 0)
        bad_cite = dict(paraphrase, provision_ids=["r-other"])
        self.assertEqual(score([ref], bad_cite, variants=variants)["reward"], 0.0)
        no_evidence = dict(paraphrase, document_evidence_ids=[])
        self.assertEqual(score([ref], no_evidence, variants=variants)["reward"], 0.2)

    def test_wrong_party_date_and_copied_terms_earn_no_action(self):
        ref = question("Who serves as custodian for Alpha Partners on 2026-06-01?")
        variant = "Identify the asset safekeeping institution for Alpha Partners as of 2026-06-01."
        variants = {redesign_score.reference_identity(PROMPT, response(ref), 0): [variant]}
        self.assertEqual(score([ref], question(variant), variants=variants)["U"], 1)
        for wrong in (
            variant.replace("Alpha Partners", "Beta Partners"),
            variant.replace("2026-06-01", "2024-06-01"),
            "Who can sell holdings of the custodian for Alpha Partners on 2026-06-01?",
        ):
            with self.subTest(wrong=wrong):
                baseline = score([ref], question(wrong))
                self.assertEqual(baseline["U"], 0)
                self.assertEqual(score([ref], question(wrong), variants=variants), baseline)

    def test_approved_brief_question_still_requires_matching_rules_and_evidence(self):
        ref = question()
        brief = question("Who is the custodian?")
        key = redesign_score.reference_identity(PROMPT, response(ref), 0)
        variants = {key: [brief["question"]]}
        self.assertEqual(score([ref], brief)["reward"], 0.0)
        self.assertEqual(score([ref], brief, variants=variants)["U"], 1)
        for overrides in (
            {"provision_ids": []},
            {"provision_ids": ["r-other"]},
            {"document_evidence_ids": []},
            {"document_evidence_ids": ["c-2"]},
            {"clause_id": "c-2"},
            {"question": "Who is the former custodian?"},
        ):
            with self.subTest(overrides=overrides):
                pred = dict(brief, **overrides)
                self.assertEqual(score([ref], pred, variants=variants), score([ref], pred))
        no_provision = dict(ref, provision_ids=[])
        key = redesign_score.reference_identity(PROMPT, response(no_provision), 0)
        self.assertEqual(
            score([no_provision], dict(brief, provision_ids=[]), variants={key: [brief["question"]]})["reward"], 0.0
        )

    def test_exact_approved_repair_and_duplicate_denominator(self):
        ref = repair()
        text = "An annual management fee of two percent applies."
        pred = repair(edit={"current_span": SPAN, "replacement_span": text})
        key = redesign_score.reference_identity(PROMPT, response(ref), 0)
        self.assertEqual(score([ref], pred)["reward"], 0.6)
        result = score([ref], pred, pred, variants={key: [text]})
        self.assertEqual((result["L"], result["M"], result["U"], result["reward"]), (1, 1, 1, 2 / 3))
        other_clause = dict(pred, clause_id="c-2")
        self.assertEqual(score([ref], other_clause, variants={key: [text]})["reward"], 0)

    def test_false_filing_attribution_even_if_found_in_rule_or_repair(self):
        ref = repair()
        for quote in (LIMIT, ref["edit"]["replacement_span"]):
            pred = repair(explanation=f"The filing states “{quote}”")
            result = score([ref], pred, ref)
            self.assertEqual(result["reward"], 2 / 3)
            self.assertEqual(result["review_flags"][0]["reason"], "quote_absent_from_filing")

    def test_false_rule_attribution_even_if_found_elsewhere(self):
        ref = repair()
        examples = (
            (f'The rule states "{FILING}"', "quote_absent_from_cited_rule"),
            ('Rule r-fee says "Appoint an independent auditor."', "quote_absent_from_cited_rule"),
            ('Rule r-other says "Appoint an independent auditor."', "rule_not_cited_or_supplied"),
            (f'Rule r-unknown says "{LIMIT}"', "rule_not_cited_or_supplied"),
        )
        for explanation, reason in examples:
            with self.subTest(explanation=explanation):
                result = score([ref], repair(explanation=explanation))
                self.assertEqual(result["reward"], 0.0)
                self.assertEqual(result["review_flags"][0]["reason"], reason)
        self.assertEqual(score([ref], repair(explanation=f"Rule [r-fee] states «{LIMIT}»"))["reward"], 1.0)

    def test_chained_quotes_keep_their_attribution(self):
        ref = repair()
        explanation = f'The filing says "{FILING}" and "{LIMIT}"'
        result = score([ref], repair(explanation=explanation))
        self.assertEqual(result["reward"], 0.0)
        (issue,) = result["review_flags"]
        self.assertEqual(issue["reason"], "quote_absent_from_filing")

    def test_inline_subsection_cannot_borrow_its_siblings_text(self):
        prompt = PROMPT.replace(LIMIT, f"(A) {LIMIT} (B) Capital can be returned on request.")
        ref = repair(provision_ids=["r-fee-A"])
        pred = dict(ref, explanation="The provision states “Capital can be returned on request.”")
        self.assertEqual(score([ref], pred, prompt=prompt)["reward"], 0)
        self.assertEqual(
            score([ref], dict(ref, explanation=f"The provision states “{LIMIT}”"), prompt=prompt)["reward"], 1
        )

    def test_nested_roman_siblings_and_parent_boundary(self):
        first = "Use an annual rate."
        second = "Disclose the adjustment."
        next_parent = "Capital can be returned on request."
        prompt = PROMPT.replace(LIMIT, f"(a) {LIMIT} (i) {first} (ii) {second} (b) {next_parent}")
        for provision, quote, reward in (
            ("r-fee-a-i", first, 1),
            ("r-fee-a-i", second, 0),
            ("r-fee-a-ii", second, 1),
            ("r-fee-a", first, 1),
            ("r-fee-a", second, 1),
            ("r-fee-a", next_parent, 0),
        ):
            with self.subTest(provision=provision, quote=quote):
                ref = repair(provision_ids=[provision])
                pred = dict(ref, explanation=f'The provision states "{quote}"')
                self.assertEqual(score([ref], pred, prompt=prompt)["reward"], reward)

        unclear = PROMPT.replace(LIMIT, f"(h) {LIMIT} (i) {first} (ii) {second} (j) {next_parent}")
        ref = repair(provision_ids=["r-fee-h"])
        pred = dict(ref, explanation=f'The provision states "{first}"')
        (issue,) = score([ref], pred, prompt=unclear)["review_flags"]
        self.assertEqual(issue["status"], "ambiguous")

    def test_portuguese_question_and_source_classification(self):
        prompt = (
            "[CONTEXTO REGULATÓRIO]\n[r-custody] A gestora deve identificar o custodiante.\n"
            "[DOCUMENTO]\nA gestora é a Alfa.\n\nData de revisão: 2026-06-01"
        )
        ref = question("Qual custodiante a gestora deve identificar?")
        false = question("O documento diz «A gestora deve identificar o custodiante.» Quem é o custodiante?")
        result = score([ref], false, prompt=prompt)
        self.assertEqual(result["reward"], 0.0)
        self.assertEqual(result["review_flags"][0]["field"], "question")
        self.assertEqual(result["review_flags"][0]["status"], "false_attribution")
        self.assertEqual(score([ref], ref, prompt=prompt)["U"], 1)
        rule = dict(ref, explanation="A norma prevê «A gestora deve identificar o custodiante.»")
        self.assertEqual(score([ref], rule, prompt=prompt)["U"], 1)

    def test_review_flags_for_ambiguity_and_exempt_proposals(self):
        ref = repair()
        for explanation in (
            'Proposed wording: "The rate is 2%."',
            'The filing should state "The rate is 2%."',
            'The replacement should read "The rate is 2%."',
            'In summary, the rule caps the fee at "two percent".',
        ):
            with self.subTest(explanation=explanation):
                self.assertEqual(score([ref], repair(explanation=explanation))["reward"], 1.0)
        ambiguous = repair(explanation=f"Can you explain “{FILING}”?")
        first = score([ref], ambiguous)
        self.assertEqual(first["reward"], 0.0)
        (flag,) = first["review_flags"]
        self.assertEqual(flag["status"], "ambiguous")
        redesign_score.validate_quote_decision(PROMPT, ambiguous, flag, "filing")
        with self.assertRaises(ValueError):
            redesign_score.validate_quote_decision(PROMPT, ambiguous, flag, "rule:r-fee")
        self.assertEqual(score([ref], ambiguous, quote_decisions={flag["id"]: "filing"})["reward"], 1)
        self.assertEqual(score([ref], ambiguous, quote_decisions={flag["id"]: "unsupported"})["reward"], 0)
        with self.assertRaises(ValueError):
            score([ref], ambiguous, quote_decisions={flag["id"]: "rule:r-fee"})

    def test_bare_summary_and_replacement_nouns_do_not_exempt_attribution(self):
        ref = repair()
        for explanation in (
            'According to the Prospectus Summary, "invented"',
            'Conforme a cláusula de substituição do gestor, "inventado"',
            'According to the filing, the fee could be "invented".',
            'The filing could contain "invented".',
        ):
            with self.subTest(explanation=explanation):
                result = score([ref], repair(explanation=explanation))
                self.assertEqual(result["reward"], 0)
                self.assertEqual(result["review_flags"][0]["reason"], "quote_absent_from_filing")

    def test_date_metadata_is_not_filing_text_and_wrong_rule_date_is_reviewed(self):
        ref = repair()
        for footer in ("Review date", "Data de revisão"):
            with self.subTest(footer=footer):
                prompt = PROMPT.replace("\n\nReview date", f"\n{footer}")
                answer = repair(explanation=f'The filing contains "{footer}: 2026-06-01"')
                self.assertEqual(score([ref], answer, prompt=prompt)["review_flags"][0]["status"], "false_attribution")
        answer = repair(explanation=f'The provision in force on 2025-01-01 states "{LIMIT}"')
        self.assertEqual(score([ref], answer)["review_flags"][0]["status"], "ambiguous")
        bad_span = {"current_span": LIMIT, "replacement_span": "Fees are waived."}
        self.assertEqual(score([ref], repair(edit=bad_span))["review_flags"][0]["field"], "current_span")

    def test_article_heading_and_duplicate_dated_rules(self):
        ref = repair()
        heading = "Art. 5 Only independent auditors may be appointed."
        result = score(
            [ref],
            repair(explanation=f'The rule states "{heading}"'),
            prompt=PROMPT.replace(LIMIT, f"{LIMIT}\n{heading}"),
        )
        self.assertEqual(result["reward"], 0)
        self.assertEqual(result["review_flags"][0]["reason"], "quote_absent_from_cited_rule")
        self.assertEqual(score([ref], repair(explanation=f'Art. [r-fee] states "{LIMIT}"'))["reward"], 1)
        newer = "Fees may not exceed 3% per year."
        shared = "The rate resets annually."
        prompt = PROMPT.replace(
            LIMIT, f"Effective 2025-06-01\n{LIMIT} {shared}\n[r-fee] Effective 2026-06-01\n{newer} {shared}"
        )
        for quote in (LIMIT, newer):
            with self.subTest(quote=quote):
                pred = repair(explanation=f'Rule [r-fee] states "{quote}"')
                result = score([ref], pred, prompt=prompt)
                self.assertEqual(result["reward"], 0)
                (issue,) = result["review_flags"]
                self.assertEqual(issue["status"], "ambiguous")
                with self.assertRaises(ValueError):
                    redesign_score.validate_quote_decision(prompt, pred, issue, "rule:r-fee")
        pred = repair(explanation=f'Rule [r-fee] states "{shared}"')
        (issue,) = score([ref], pred, prompt=prompt)["review_flags"]
        self.assertEqual(score([ref], pred, prompt=prompt, quote_decisions={issue["id"]: "rule:r-fee"})["reward"], 1)

    def test_review_cannot_restore_a_false_attribution(self):
        ref = repair()
        pred = repair(explanation=f'The filing states "{LIMIT}"')
        (flag,) = score([ref], pred)["review_flags"]
        self.assertEqual(score([ref], pred, quote_decisions={flag["id"]: "nonliteral"})["reward"], 0.0)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        ref = question()
        self.alt = question("Identify the safekeeping institution responsible for assets.")
        gold = response(ref)
        answers = [json.dumps(response(self.alt)), json.dumps(gold), json.dumps(APPROVAL), ""]
        scores = [audited_score.task_score(PROMPT, gold, answer) for answer in answers]
        group = redesign.Group("case", "US", PROMPT, gold, answers, scores)
        zero_only = replace(
            group, answers=[answers[0], *answers[2:], ""], old_scores=[scores[0], *scores[2:], scores[3]]
        )
        self.groups = [group]
        self.audit_groups = [
            group,
            *(replace(group, case_id=f"positive-{i}") for i in range(25)),
            *(replace(zero_only, case_id=f"zero-{i}") for i in range(155)),
        ]
        self.identity = {"synthetic": "pin"}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "audit"
        self.audit_sha = redesign.create_audit(self.out, self.audit_groups, self.identity)["audit_sha256"]
        self.checked = redesign.verify_audit(self.out, self.audit_sha, self.audit_groups, self.identity)
        self.context = redesign.review_context(self.checked)

    def votes(self, name):
        return [
            {"audit_sha256": self.audit_sha, "reviewer": name, "languages": ["en", "pt"], "independent": True},
            *[
                {
                    "id": item["id"],
                    "answer_sha256": item["answer_sha256"],
                    "quality": "good",
                    "findings": [
                        {
                            "label": "equivalent_question",
                            "quotes": {},
                            "reference": {key: item["references"][0][key] for key in ("index", "sha256")},
                        }
                    ],
                }
                for item in self.context.values()
            ],
        ]

    def test_exact_blind_fields_complete_cohort_and_no_overwrite(self):
        blind, _ = audited_rl._parse_jsonl(self.out / "review/blind.jsonl")
        private, _ = audited_rl._parse_jsonl(self.out / "private/key.jsonl")
        self.assertTrue(all(set(row) == {"id", "country", "prompt", "answer"} for row in blind))
        self.assertTrue(all(set(row) == {"id", "case_id", "slot", "reward"} for row in private))
        self.assertEqual({row["slot"]: row["reward"] for row in private if row["case_id"] == "case"}, {0: 0.0, 1: 1.0})
        with self.assertRaises(FileExistsError):
            redesign.create_audit(self.out, self.audit_groups, self.identity)
        with self.assertRaisesRegex(ValueError, "digest"):
            redesign.verify_audit(self.out, "0" * 64, self.audit_groups, self.identity)
        with self.assertRaisesRegex(ValueError, "identity"):
            redesign.verify_audit(self.out, self.audit_sha, self.audit_groups, {"synthetic": "changed"})
        path = self.out / "review/blind.jsonl"
        path.write_bytes(path.read_bytes().replace(b"custodian", b"counsel"))
        with self.assertRaisesRegex(ValueError, "digest"):
            redesign.verify_audit(self.out, self.audit_sha, self.audit_groups, self.identity)

    def test_verified_labels_freeze_literal_action_and_replay_all_four(self):
        variants, reviews = redesign.adjudicate(self.audit_sha, self.checked, self.votes("a"), self.votes("b"))
        frozen = variants["case"]
        self.assertEqual(list(frozen.values()), [[self.alt["question"]]])
        captures = []

        def capture(scores):
            captures.append([s["reward"] for s in scores])
            return True

        report = redesign.replay(self.groups, capture, variants, reviews)
        self.assertEqual(captures, [[1.0, 1.0, 0.0, 0.0]])
        self.assertTrue(report["blocked"])
        self.assertEqual(report["by_country"]["US"]["false_approvals"], 1)
        self.assertEqual(report["by_country_verdict"][f"US/{MISSING}"]["correct_pair_ties"], 1)
        self.assertEqual(report["by_country"]["US"]["good_positives"], 1)
        self.assertEqual(report["by_country"]["US"]["old_zero_good"], 1)
        self.assertEqual(report["by_country"]["US"]["old_zero_label:equivalent_question"], 1)
        with self.assertRaisesRegex(ValueError, "missing adjudicated"):
            redesign.replay(self.groups, capture, variants, {})

    def test_missing_duplicate_and_mismatched_judgments_rejected(self):
        a = self.votes("a")
        for mutation, pattern in (
            (lambda v: v.pop(), "missing"),
            (lambda v: v.append(v[1]), "duplicate"),
            (lambda v: v[0].update(reviewer=" A "), "different reviewers"),
            (lambda v: v[0].update(audit_sha256="0" * 64), "exact audit"),
            (lambda v: v[1].update(answer_sha256="0" * 64), "mismatched judgment"),
            (lambda v: v[1]["findings"][0]["reference"].update(sha256="0" * 64), "reference differs"),
        ):
            with self.subTest(pattern=pattern):
                b = self.votes("b")
                mutation(b)
                with self.assertRaisesRegex(ValueError, pattern):
                    redesign.adjudicate(self.audit_sha, self.checked, a, b)

    def test_uncertain_and_divergent_judgments_require_explicit_resolution(self):
        a, b = self.votes("a"), self.votes("b")
        index = next(i for i, row in enumerate(a[1:], 1) if self.checked[row["id"]] == (self.groups[0], 0))
        original = copy.deepcopy(b[index])
        a[index]["quality"] = b[index]["quality"] = "uncertain"
        with self.assertRaisesRegex(ValueError, "unresolved"):
            redesign.adjudicate(self.audit_sha, self.checked, a, b)
        a[index]["quality"] = "bad"
        with self.assertRaisesRegex(ValueError, "unresolved"):
            redesign.adjudicate(self.audit_sha, self.checked, a, b)
        resolution = [self.votes("c")[0], dict(original, reason="The request identifies the same missing party.")]
        variants, _ = redesign.adjudicate(self.audit_sha, self.checked, a, b, resolution)
        self.assertIn("case", variants)
        resolution[1]["reason"] = ""
        with self.assertRaisesRegex(ValueError, "invalid"):
            redesign.adjudicate(self.audit_sha, self.checked, a, b, resolution)

    def test_bad_positive_is_reported_without_changing_numeric_reward(self):
        a, b = self.votes("a"), self.votes("b")
        for votes in (a, b):
            for row in votes[1:]:
                group, slot = self.checked[row["id"]]
                if group.case_id == "case":
                    row["quality"] = "bad"
                    label = "baseless" if slot else "wrong_target"
                    row["findings"][0] = {"label": label, "reference": None, "quotes": {}}
        variants, reviews = redesign.adjudicate(self.audit_sha, self.checked, a, b)
        report = redesign.replay(self.groups, lambda _: False, variants, reviews)
        (group,) = self.groups
        self.assertEqual(redesign.score_slot(group, 0, variants, reviews)["reward"], 0.0)
        self.assertEqual(redesign.score_slot(group, 1, variants, reviews)["reward"], 1.0)
        tally = report["by_country"]["US"]
        self.assertEqual(tally["baseline_errors"], 1)
        self.assertEqual(tally["control_errors"], 1)
        self.assertEqual(tally["lost"], 0)
        self.assertEqual(tally["old_zero_bad"], 1)
        self.assertEqual(tally["old_zero_label:wrong_target"], 1)
        self.assertEqual(tally["review_label:baseless"], 1)
        self.assertEqual(
            report["unresolved_bad_positives"], [{"case_id": "case", "slot": 1, "old_reward": 1.0, "reward": 1.0}]
        )

        for label in ("wrong_target", "baseless", "partial"):
            with self.subTest(label=label):
                diagnostic = {**reviews, ("case", 1): ("bad", {0: (label, None)}, {})}
                self.assertEqual(redesign.score_slot(group, 1, variants, diagnostic)["reward"], 1.0)

    def test_replay_blocks_bad_answer_outranking_good_at_same_verdict(self):
        reviews = {("case", 0): ("good", {}, {}), ("case", 1): ("bad", {}, {})}
        report = redesign.replay(self.groups, lambda _: True, {}, reviews)
        self.assertTrue(report["blocked"])
        self.assertEqual(report["preference_errors"], [{"case_id": "case", "favored": 1, "better": 0}])

    def test_only_verified_quote_dispositions_affect_slot_scoring(self):
        ref = repair()
        pred = repair(explanation=f"Can you explain “{FILING}”?")
        gold, answer = response(ref), json.dumps(response(pred))
        old = audited_score.task_score(PROMPT, gold, answer)
        group = redesign.Group("quote", "US", PROMPT, gold, [answer], [old])
        identifier = "0" * 32
        checked = {identifier: (group, 0)}
        context = redesign.review_context(checked)[identifier]
        (issue,) = context["review_flags"]

        def vote(reviewer, source):
            return [
                {"audit_sha256": self.audit_sha, "reviewer": reviewer, "languages": ["en", "pt"], "independent": True},
                {
                    "id": identifier,
                    "answer_sha256": context["answer_sha256"],
                    "quality": "bad",
                    "findings": [{"label": "partial", "reference": None, "quotes": {issue["id"]: source}}],
                },
            ]

        for source, reward in (("filing", 1.0), ("unsupported", 0.0)):
            variants, reviews = redesign.adjudicate(self.audit_sha, checked, vote("a", source), vote("b", source))
            self.assertEqual(variants, {})
            self.assertEqual(redesign.score_slot(group, 0, variants, reviews)["reward"], reward)
        with self.assertRaisesRegex(ValueError, "verified source"):
            redesign.adjudicate(self.audit_sha, checked, vote("a", "rule:r-fee"), vote("b", "rule:r-fee"))

    def test_original_country_gate_uses_permissive_bound(self):
        answer = json.dumps(APPROVAL)
        groups = []
        for country in ("BR", "US"):
            for i in range(16):
                old = audited_score.task_score(PROMPT, APPROVAL, answer)
                groups.append(redesign.Group(f"{country}-{i}", country, PROMPT, APPROVAL, [answer] * 4, [old] * 4))
        report = redesign.replay(groups, signal_v6.possible, {}, {})
        self.assertFalse(report["blocked"])
        self.assertEqual(report["min_possible_per_country"], 16)
        for country in ("BR", "US"):
            self.assertEqual(report["by_country"][country]["possible"], 16)
            self.assertEqual(report["by_country"][country]["possible_action"], 0)
        self.assertEqual(redesign.replay(groups[:-1], signal_v6.possible, {}, {})["below_minimum"], ["US"])

    def test_actual_pinned_signal_functions_and_legacy_hash(self):
        redesign._verify_pinned_sources()
        self.assertEqual(audited_rl.reward_spec()["audited_score.py"], redesign._PINNED_CODE["audited_score.py"])
        self.assertEqual(
            audited_rl._manifest([], "v6-sft", signal_v6.REVISION, signal_v6.EXPORT)["seeds"], [42, 43, 44, 45]
        )
        self.assertFalse(signal_v6.possible([{"reward": 0.0, "correct": True}] * 4))
        self.assertTrue(signal_v6.possible([{"reward": 1.0, "correct": True}] * 4))

    def test_release_validation_rejects_changed_manifest_and_four_slot_order(self):
        (group,) = self.groups
        train_path = Path(self.tmp.name) / "train.jsonl"
        rollout_path = Path(self.tmp.name) / "rollouts.jsonl"
        manifest_path = rollout_path.with_suffix(".jsonl.manifest.json")
        case = {
            "id": group.case_id,
            "split": "train",
            "country": group.country,
            "messages": [
                {"role": "user", "content": group.prompt},
                {"role": "assistant", "content": json.dumps(group.gold)},
            ],
        }
        (prompt,) = audited_rl._prompts([case])
        rollout = dict(
            prompt,
            model="v6-sft",
            revision=signal_v6.REVISION,
            seeds=list(audited_rl.SEEDS),
            finish_reasons=["stop"] * 4,
            completions=group.answers,
        )
        synthetic_sha = audited_rl._write_jsonl(rollout_path, [rollout])
        manifest = dict(
            audited_rl._manifest([prompt], "v6-sft", signal_v6.REVISION, signal_v6.EXPORT),
            rollouts_sha256=signal_v6.ROLLOUTS,
        )
        audited_rl._write_jsonl(manifest_path, [manifest])

        def parse_with_synthetic_release(path):
            rows, sha = audited_rl._parse_jsonl(path)
            return rows, signal_v6.ROLLOUTS if sha == synthetic_sha else sha

        with (
            patch.object(redesign, "_parse_jsonl", side_effect=parse_with_synthetic_release),
            patch.object(audited_rl, "load_pool", return_value=[case]),
        ):
            groups, _, possible = redesign.load_release(train_path, rollout_path)
            self.assertEqual(groups, self.groups)
            self.assertIs(possible, signal_v6.possible)
            manifest_path.write_text(json.dumps(dict(manifest, temperature=0.9)) + "\n")
            with self.assertRaisesRegex(ValueError, "exact V6"):
                redesign.load_release(train_path, rollout_path)
            rollout_path.write_text(json.dumps(dict(rollout, completions=group.answers[::-1])) + "\n")
            manifest_path.write_text(json.dumps(manifest) + "\n")
            with self.assertRaisesRegex(ValueError, "exact V6"):
                redesign.load_release(train_path, rollout_path)

    def test_cli_adjudicates_and_replays_only_the_frozen_approval(self):
        tmp = Path(self.tmp.name)
        a, b, context, approval, report = (tmp / name for name in ("a", "b", "context", "approval", "report"))
        for path, name in ((a, "a"), (b, "b")):
            audited_rl._write_jsonl(path, self.votes(name))
        common = [
            "--train",
            str(tmp / "train"),
            "--rollouts",
            str(tmp / "rollouts"),
            "--audit",
            str(self.out),
            "--audit-sha256",
            self.audit_sha,
        ]
        with patch.object(redesign, "load_release", return_value=(self.audit_groups, self.identity, lambda _: False)):
            self.assertEqual(redesign.main(["review-context", *common, "--out", str(context)]), 0)
            with redirect_stdout(io.StringIO()) as output:
                status = redesign.main(
                    [
                        "adjudicate",
                        *common,
                        "--review-a",
                        str(a),
                        "--review-b",
                        str(b),
                        "--out",
                        str(approval),
                    ]
                )
            self.assertEqual(status, 0)
            sha = output.getvalue().strip()
            variants, reviews = redesign.load_approval(approval, sha, self.audit_sha, self.checked)
            self.assertEqual(redesign.score_slot(self.groups[0], 0, variants, reviews)["reward"], 1.0)
            with self.assertRaisesRegex(ValueError, "pinned SHA-256"):
                redesign.load_approval(approval, "0" * 64, self.audit_sha, self.checked)
            replay = ["replay", *common, "--approval", str(approval), "--approval-sha256", sha, "--out", str(report)]
            self.assertEqual(redesign.main(replay), 2)
            (diagnostics,) = audited_rl._parse_jsonl(report)[0]
            self.assertEqual(diagnostics["below_minimum"], ["BR", "US"])
            self.assertTrue(diagnostics["blocked"])
            (frozen,), _ = audited_rl._parse_jsonl(approval)
            tampered_approval = tmp / "tampered-approval"
            tampered_sha = audited_rl._write_jsonl(tampered_approval, [dict(frozen, variants={})])
            with self.assertRaisesRegex(ValueError, "variants differ"):
                redesign.load_approval(tampered_approval, tampered_sha, self.audit_sha, self.checked)


if __name__ == "__main__":
    unittest.main()
