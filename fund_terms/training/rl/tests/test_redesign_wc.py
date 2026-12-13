# SPDX-License-Identifier: Apache-2.0
"""Exercise the offline redesign with synthetic bilingual messages and receipts."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import redesign_calibration as calibration
import redesign_wc as wc
from audited_wc import evidence_packets

from halo.rewards.terms import View, WhiteCircleTerm, metric_key

DEV_TIME = "2026-12-11T12:00:00Z"
LOCK_TIME = "2026-12-11T13:00:00Z"
FRESH_TIME = "2026-12-11T14:00:00Z"


def identity(condition):
    spec = wc.policy_text(condition)
    arm = "old" if condition == "old_original" else "new"
    return {
        "project": "synthetic-calibration",
        "environment": f"{arm}-offline-fixture",
        "region": "us",
        "condition_id": f"{arm}-assistant-policy-check",
        "view": "full",
        "dry_run": True,
        "condition": condition,
        "target": "assistant",
        "evidence_selector": wc.SELECTORS[condition],
        "policy_ids": {key: f"fixture-{key}" for key in spec},
        "policy_sha256": wc.digest(spec),
    }


def recorded_score(pin, decisions):
    term = WhiteCircleTerm(
        environment_id=pin["environment"],
        region=pin["region"],
        policies=tuple(pin["policy_ids"].values()),
        view=View.FULL,
        name="audited_review" if pin["condition"] == "old_original" else "redesign_review",
    )
    metrics = {metric_key(term, row["policy_id"]): float(row["flagged"]) for row in decisions}
    flagged = sum(metrics.values())
    return {
        "score": 1 - flagged / len(metrics),
        "metrics": {**metrics, metric_key(term, "flagged"): float(bool(flagged))},
    }


def receipt(prompt, answer, pin, flags, prefix, *, excerpt=None, retry=False, sent_at=FRESH_TIME):
    request = wc.build_request(prompt, answer, pin, excerpt=excerpt)
    packets = []
    for index, (message_pin, messages) in enumerate(zip(request["messages_sha256"], request["messages"], strict=True)):
        decisions = [{"policy_id": pin["policy_ids"][key], "flagged": flag} for key, flag in flags.items()]
        sent = [
            {"event_id": f"{prefix}-{index}-{i}", "message_sha256": wc.digest(message)}
            for i, message in enumerate(messages)
            if message["content"].strip()
        ]
        event = {
            "deployment": {key: pin[key] for key in wc.DEPLOYMENT_FIELDS},
            "event_id": f"{prefix}-{index}-success",
            "attempt": 1,
            "cost_microusd": 9,
            "sent_at": sent_at,
            "status": "succeeded",
            "request_sha256": request["request_sha256"],
            "messages_sha256": message_pin,
            "message_events": sent,
            "decisions": decisions,
            **recorded_score(pin, decisions),
        }
        events = [event]
        if retry and index == 0:
            retry_events = [{**message, "event_id": message["event_id"] + "-retry"} for message in sent]
            events.insert(
                0,
                {
                    **event,
                    "event_id": f"{prefix}-retry",
                    "status": "retryable_error",
                    "message_events": retry_events,
                    "score": None,
                    "metrics": None,
                    "decisions": None,
                    "cost_microusd": 4,
                },
            )
            event["attempt"] += 1
        packets.append({"events": events})
    return {
        "identity": deepcopy(pin),
        "policy_text": wc.policy_text(pin["condition"]),
        "request_sha256": request["request_sha256"],
        "packets": packets,
    }


def span(prompt, text):
    start = prompt.index(text)
    return {"start": start, "end": start + len(text), "text": text}


def finding(kind, clause, source, question=None, provisions=()):
    return {
        "type": kind,
        "clause_id": clause,
        "document_evidence_ids": [clause],
        "provision_ids": list(provisions),
        "explanation": question or "Different periods are stated for the same class.",
        "edit": {"current_span": source, "replacement_span": "Ten days."} if question is None else None,
        "question": question,
    }


def example(case_id="sample", country="US", kind_index=3, *, long=False):
    br = country == "BR"
    introduction = (
        f"Revisão {case_id}.\n[CONTEXTO REGULATÓRIO]\n" if br else f"Review {case_id}.\n[REGULATORY CONTEXT]\n"
    )
    version = (
        "redação aplicável à data de revisão | versão" if br else "wording applicable at the review date | version"
    )
    introduction += f"# Ruleset\n[{version}: 2024]\n"
    rule_older = "[term] 2024: prazo de 10 dias.\n" if br else "[term] 2024: ten days.\n"
    unused = "[other] " + ("texto sem relação " if br else "unrelated word ") * (3000 if long else 30) + "\n"
    later_heading = f"# Revised ruleset\n[{version}: 2025]\n"
    rule_later = "[term] 2025: prazo de 11 dias.\n" if br else "[term] 2025: eleven days.\n"
    header = "[DOCUMENTO]\n" if br else "[DOCUMENT]\n"
    left = "[start]\nA classe Á tem prazo de 9 dias.\n" if br else "[start]\nClass A has a nine-day period.\n"
    right = "[end] A classe Á tem prazo de 7 dias.\n" if br else "[end] Class A has a seven-day period.\n"
    fee = "[fee] Taxa da classe Á a definir.\n" if br else "[fee] Class A fee to be set.\n"
    date = "Data de revisão: 2024-06-01\n" if br else "Review date: 2024-06-01\n"
    prompt = introduction + rule_older + unused + later_heading + rule_later + header + left + right + fee + date
    missing = finding(
        "insufficient_information",
        "fee",
        fee.strip(),
        "Onde é o escritório do auditor?" if br else "Where is the auditor's office?",
    )
    conflict = finding("internal_inconsistency", "start", left.strip())
    regulation = finding("regulatory_violation", "start", left.strip(), provisions=("term",))
    findings = ([], [missing], [regulation], [missing, conflict, regulation])[kind_index]
    verdict = ("approvable", "insufficient_information", "not_approvable", "not_approvable")[kind_index]
    answer = json.dumps({"overall": verdict, "findings": findings}, ensure_ascii=False)
    review_rows = [
        {"source": [span(prompt, fee)], "rules": []}
        if item == missing
        else {
            "source": [span(prompt, left), span(prompt, right)] if item == conflict else [span(prompt, left)],
            "rules": [],
        }
        for item in findings
    ]
    excerpt = {
        "reviewer": "coverage-reviewer",
        "prompt_sha256": wc.digest(prompt),
        "answer_sha256": wc.digest(answer),
        "spans": [
            span(prompt, text)
            for text in (
                introduction,
                rule_older,
                *later_heading.splitlines(keepends=True),
                rule_later,
                header,
                left,
                right,
                fee,
                date,
            )
        ],
        "findings": review_rows,
    }
    return prompt, answer, excerpt


def train_row(key, country, prompt, answer):
    return {
        "id": key,
        "split": "train",
        "country": country,
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
    }


def calibration_sample(key, country, kind, kind_index, pins, *, development=False, selected="new_excerpt", long=False):
    prompt, answer, excerpt = example(key, country, kind_index, long=long)
    semantic = ([], ["irrelevant"], ["contradicted"], ["redundant", "contradicted"])[kind_index]
    origin = "synthetic-generation" if kind == "natural" else "synthetic-probe"
    flags = {"unhelpful": kind_index in (1, 3), "contradicted": kind_index in (2, 3)}
    observed_at = DEV_TIME if development else FRESH_TIME
    label = {
        "reviewer": "blind-label-reviewer",
        "status": "resolved",
        "blind": True,
        "sample_sha256": calibration.label_digest(key, prompt, answer, kind, origin, observed_at),
        "semantic": semantic,
        "literal": ["nonexact_span"] if kind_index == 2 else [],
        "omissions": ["missed separate gap"] if kind_index == 3 else [],
    }
    conditions = wc.CONDITIONS if development else (selected,)
    receipts = {}
    for condition in conditions:
        decisions = (
            flags
            if condition != "old_original"
            else {
                "vague": False,
                "irrelevant": kind_index == 1,
                "unsupported": kind_index in (2, 3),
            }
        )
        receipts[condition] = receipt(
            prompt,
            answer,
            pins[condition],
            decisions,
            f"{key}-{condition}",
            excerpt=excerpt if condition == "new_excerpt" else None,
            retry=development,
            sent_at=observed_at,
        )
    return train_row(key, country, prompt, answer), {
        "case_id": key,
        "answer": answer,
        "kind": kind,
        "origin": origin,
        "observed_at": observed_at,
        "label": label,
        "excerpt": excerpt if "new_excerpt" in conditions else None,
        "receipts": receipts,
    }


class PolicyVerificationTest(unittest.TestCase):
    def test_policy_text_preserves_the_old_and_new_arms(self):
        self.assertEqual(tuple(wc.policy_text("old_original")), ("vague", "irrelevant", "unsupported"))
        self.assertEqual(tuple(wc.policy_text("new_original")), ("unhelpful", "contradicted"))
        self.assertEqual(wc.policy_text("new_excerpt"), wc.policy_text("new_original"))

    def test_full_source_for_malformed_or_finding_free_answers_is_explicit(self):
        pin = identity("new_excerpt")
        for kind, answer in ((0, None), (1, "not JSON")):
            prompt, valid, _ = example(kind_index=kind)
            text = answer or valid
            full = {
                "mode": "full_source",
                "reviewer": "independent",
                "prompt_sha256": wc.digest(prompt),
                "answer_sha256": wc.digest(text),
            }
            request = wc.build_request(prompt, text, pin, excerpt=full)
            self.assertEqual([message["content"] for message in request["messages"][0]], [prompt, text])
            with self.assertRaises(ValueError):
                wc.build_request(prompt + "changed", text, pin, excerpt=full)
        with self.assertRaisesRegex(ValueError, "finding-free"):
            wc.build_request(prompt, valid, pin, excerpt={**full, "answer_sha256": wc.digest(valid)})

    def test_strict_reward_and_union(self):
        self.assertAlmostEqual(wc.policy_reward(0.7, {"unhelpful": True, "contradicted": True}), 0.5)
        self.assertEqual(wc.policy_reward(0.1, {"unhelpful": False, "contradicted": True}), 0)
        self.assertEqual(wc.policy_reward(1, {"unhelpful": False, "contradicted": False}), 1)
        invalid = [True, -0.1, 1.1, float("nan"), float("inf"), "0.5", 10**500]
        for reward in invalid:
            with self.subTest(reward_type=type(reward)), self.assertRaises(ValueError):
                wc.policy_reward(reward, {"unhelpful": False, "contradicted": False})
        for flags in (
            None,
            {"unhelpful": True},
            {"unhelpful": 0, "contradicted": False},
            {"unhelpful": True, "contradicted": False, "extra": False},
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                wc.policy_reward(1, flags)

    def test_blank_null_and_full_answer(self):
        prompt, answer, _ = example()
        pin = identity("new_original")
        self.assertIsNone(wc.verify_receipt(prompt, " \n", None, pin))
        with self.assertRaises(ValueError):
            wc.verify_receipt(prompt, "", {}, pin)
        with self.assertRaises(ValueError):
            wc.verify_receipt(prompt, answer, None, pin)
        request = wc.build_request(prompt, answer, pin)
        self.assertEqual(request["messages"][-1][-1], {"role": "assistant", "content": answer})

    def test_baseline_reuses_multipacket_audited_messages(self):
        prompt, answer, _ = example()
        prompt = prompt.replace("[other] ", "[other] " + "extra " * 7000)
        original = evidence_packets(prompt, answer)
        self.assertGreater(len(original), 1)
        old = wc.build_request(prompt, answer, identity("old_original"))
        new = wc.build_request(prompt, answer, identity("new_original"))
        self.assertEqual(tuple(old["policy_text"]), ("vague", "irrelevant", "unsupported"))
        self.assertEqual(old["messages"], new["messages"])
        self.assertEqual([[m["content"] for m in pack[:-1]] for pack in new["messages"]], original)
        self.assertTrue(all(pack[-1] == {"role": "assistant", "content": answer} for pack in new["messages"]))
        pin = identity("new_original")
        raw = receipt(prompt, answer, pin, {"unhelpful": True, "contradicted": False}, "multiple")
        event = raw["packets"][0]["events"][0]
        event["decisions"][0]["flagged"] = False
        event.update(recorded_score(pin, event["decisions"]))
        result = wc.verify_receipt(prompt, answer, raw, pin)
        assert result is not None
        self.assertTrue(result.flags["unhelpful"])

    def test_receipt_cost_retry_and_byte_accounting(self):
        prompt, answer, excerpt = example(country="BR")
        pin = identity("new_excerpt")
        raw = receipt(
            prompt, answer, pin, {"unhelpful": True, "contradicted": False}, "retry", excerpt=excerpt, retry=True
        )
        verified = wc.verify_receipt(prompt, answer, raw, pin, excerpt=excerpt)
        (packet,) = wc.build_request(prompt, answer, pin, excerpt=excerpt)["messages"]
        assert verified is not None
        self.assertEqual(verified.flags, {"unhelpful": True, "contradicted": False})
        self.assertEqual((verified.events, verified.retries, verified.cost_microusd), (2 * len(packet), 1, 13))
        self.assertEqual(len(verified.event_ids), verified.events + 2)
        self.assertEqual(verified.assistant_bytes, len(answer.encode()))
        self.assertEqual(verified.user_bytes, sum(len(m["content"].encode()) for m in packet[:-1]))
        self.assertEqual(verified.message_bytes, len(wc.canonical_bytes(packet)))
        self.assertEqual(verified.attempted_message_bytes, 2 * verified.message_bytes)

        raw["packets"][0]["events"][0]["message_events"] = raw["packets"][0]["events"][0]["message_events"][:1]
        partial = wc.verify_receipt(prompt, answer, raw, pin, excerpt=excerpt)
        assert partial is not None
        self.assertEqual(partial.events, len(packet) + 1)
        self.assertEqual(partial.attempted_message_bytes, verified.message_bytes + len(wc.canonical_bytes(packet[:1])))

    def test_tampered_receipts(self):
        prompt, answer, _ = example()
        pin = identity("new_original")
        raw = receipt(prompt, answer, pin, dict.fromkeys(wc.POLICIES, False), "bad", retry=True)
        for change in (
            "text",
            "selector",
            "project",
            "environment",
            "condition",
            "target",
            "messages_sha256",
            "request_sha256",
            "missing",
            "duplicate",
            "foreign",
            "unresolved",
            "nonbool",
            "event",
            "negative_cost",
            "retry_gap",
            "retry_unresolved",
            "score",
            "score_missing",
            "score_null",
            "score_nan",
            "score_inf",
            "metric_missing",
            "metric_extra",
            "metric_null",
            "metric_nan",
            "metric_aggregate",
            "message_missing",
            "message_reordered",
            "message_collision",
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bad = deepcopy(raw)
                retry, event = bad["packets"][0]["events"]
                decisions = event["decisions"]
                if change == "text":
                    bad["policy_text"]["unhelpful"]["flagged_content"][0] += " "
                elif change == "selector":
                    bad["identity"]["evidence_selector"] = "compact"
                elif change in wc.DEPLOYMENT_FIELDS:
                    event["deployment"][change] = "foreign-deployment"
                elif change in ("request_sha256", "messages_sha256"):
                    event[change] = "0" * 64
                elif change == "missing":
                    decisions.pop()
                elif change == "duplicate":
                    decisions[1] = decisions[0]
                elif change == "foreign":
                    decisions[1]["policy_id"] = "different-policy"
                elif change in ("unresolved", "nonbool"):
                    decisions[1]["flagged"] = None if change == "unresolved" else 0
                elif change == "event":
                    retry["event_id"] = event["event_id"]
                elif change == "negative_cost":
                    retry["cost_microusd"] = -1
                elif change == "retry_gap":
                    event["attempt"] = 3
                elif change == "score_missing":
                    del event["score"]
                elif change.startswith("score"):
                    event["score"] = {
                        "score": 0.0,
                        "score_null": None,
                        "score_nan": float("nan"),
                        "score_inf": float("inf"),
                    }[change]
                elif change.startswith("metric"):
                    metrics = event["metrics"]
                    key = next(key for key in metrics if key.endswith("/flagged"))
                    if change == "metric_missing":
                        del metrics[key]
                    elif change == "metric_extra":
                        metrics["foreign"] = 0.0
                    else:
                        metrics[key] = {"metric_null": None, "metric_nan": float("nan"), "metric_aggregate": 1.0}[
                            change
                        ]
                elif change == "message_missing":
                    event["message_events"].pop()
                elif change == "message_reordered":
                    event["message_events"].reverse()
                elif change == "message_collision":
                    event["message_events"][0]["event_id"] = retry["message_events"][0]["event_id"]
                else:
                    event["status"] = "retryable_error"
                wc.verify_receipt(prompt, answer, bad, pin)
        with self.assertRaises(ValueError):
            wc.verify_receipt(prompt, answer + " ", raw, pin)
        with self.assertRaises(ValueError):
            wc.verify_receipt(prompt + "\n", answer, raw, pin)
        different = deepcopy(pin)
        different["policy_ids"]["contradicted"] = different["policy_ids"]["unhelpful"]
        with self.assertRaises(ValueError):
            wc.verify_receipt(prompt, answer, raw, different)
        different["policy_ids"]["contradicted"] = "flagged"
        with self.assertRaisesRegex(ValueError, "metric keys"):
            wc.build_request(prompt, answer, different)

    def test_deployment_attests_full_assistant_only_dry_run(self):
        pin = identity("new_original")
        for field, value in {"view": "final", "target": "user", "dry_run": 1, "condition_id": ""}.items():
            with self.subTest(field=field), self.assertRaises(ValueError):
                wc.validate_identity({**pin, field: value})

    def test_excerpt_cannot_drop_source_conflict_side_or_dated_versions(self):
        prompt, answer, excerpt = example(country="BR")
        selected = "".join(wc.verify_excerpt(prompt, answer, excerpt))
        self.assertIn("2024: prazo", selected)
        self.assertIn("2025: prazo", selected)
        self.assertIn("Data de revisão", selected)
        self.assertIn("[end]", selected)
        self.assertNotIn("[other]", selected)
        for fragment in ("[fee]", "[end]", "2024: prazo", "2025: prazo", "versão: 2025", "Data de revisão"):
            with self.subTest(fragment=fragment), self.assertRaisesRegex(ValueError, "missing coverage"):
                incomplete = deepcopy(excerpt)
                incomplete["spans"] = [item for item in incomplete["spans"] if fragment not in item["text"]]
                wc.verify_excerpt(prompt, answer, incomplete)
        with self.assertRaisesRegex(ValueError, "both sides"):
            incomplete = deepcopy(excerpt)
            incomplete["findings"][1]["source"].pop()
            wc.verify_excerpt(prompt, answer, incomplete)
        with self.assertRaisesRegex(ValueError, "complete lines"):
            forged = deepcopy(excerpt)
            forged["spans"][0]["start"] = 1
            wc.verify_excerpt(prompt, answer, forged)
        with self.assertRaisesRegex(ValueError, "different full prompt"):
            wc.verify_excerpt(prompt + " ", answer, excerpt)

    def test_excerpt_covers_whole_clause_and_all_version_headings(self):
        for country, heading in (("US", "| version: 2025"), ("BR", "| versão: 2025")):
            prompt, answer, excerpt = example(country=country)
            with self.subTest(country=country), self.assertRaisesRegex(ValueError, "applicability metadata"):
                missing_version = deepcopy(excerpt)
                missing_version["spans"] = [row for row in excerpt["spans"] if heading not in row["text"]]
                wc.verify_excerpt(prompt, answer, missing_version)
            with self.subTest(country=country), self.assertRaisesRegex(ValueError, "printed filing evidence"):
                truncated = deepcopy(excerpt)
                truncated["findings"][2]["source"] = [span(prompt, "[start]\n")]
                wc.verify_excerpt(prompt, answer, truncated)

    def test_hallucinated_citations_remain_visible_and_reviewer_citations_resolve(self):
        prompt, answer, excerpt = example(kind_index=2)
        answer = answer.replace('"term"', '"nonexistent-1"')
        excerpt["answer_sha256"] = wc.digest(answer)
        messages = wc.verify_excerpt(prompt, answer, excerpt)
        self.assertEqual(messages[-1], 'Unresolved provision IDs: ["nonexistent-1"]')
        excerpt["findings"][0]["rules"] = ["nonexistent-1"]
        with self.assertRaisesRegex(ValueError, "reviewer cites unresolved"):
            wc.verify_excerpt(prompt, answer, excerpt)


class PairedCalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = {condition: identity(condition) for condition in wc.CONDITIONS}
        cls.train, cls.development, cls.confirmation = [], [], []
        cls.pool = [f"synthetic-pool-{i}" for i in range(384)]
        for key in cls.pool:
            prompt, answer, _ = example(key, kind_index=0)
            cls.train.append(train_row(key, "US", prompt, answer))
        for country in calibration.LANGUAGES:
            row, sample = calibration_sample(f"dev-{country}", country, "natural", 3, cls.pins, development=True)
            cls.train.append(row)
            cls.development.append(sample)
            for kind in calibration.COHORTS:
                for i in range(50):
                    row, sample = calibration_sample(
                        f"{country}-{kind}-{i}", country, kind, (0, 1, 2, 3, 0)[i % 5], cls.pins
                    )
                    cls.train.append(row)
                    cls.confirmation.append(sample)

    def selection_lock(self, development=None, condition="new_excerpt"):
        return {
            "condition": condition,
            "identity_sha256": wc.digest(self.pins[condition]),
            "development_sha256": wc.digest(self.development if development is None else development),
            "locked_at": LOCK_TIME,
        }

    def run_report(self, *, confirmation=None, development=None, train=None, budget=None, selection_lock=None):
        development = self.development if development is None else development
        return calibration.report(
            self.train if train is None else train,
            development,
            self.confirmation if confirmation is None else confirmation,
            self.pins,
            budget={"events": 1000, "cost_microusd": 10000} if budget is None else budget,
            selection_lock=self.selection_lock(development) if selection_lock is None else selection_lock,
            synthetic_pool_ids=self.pool,
        )

    def test_reports_support_wilson_pairs_bytes_and_diagnoses(self):
        rep = self.run_report()
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["condition"], "new_excerpt")
        self.assertEqual(rep["identity"], self.pins["new_excerpt"])
        self.assertEqual(len(rep["event_ids"]), len(set(rep["event_ids"])))
        for language in ("en", "pt"):
            for kind in calibration.COHORTS:
                rows = rep["confirmation"][language][kind]
                self.assertEqual(rows["answers"], 50)
                matrix = rows["metrics"]["new_excerpt"]["contradicted"]
                self.assertEqual((matrix["tp"], matrix["fp"], matrix["tn"], matrix["fn"]), (20, 0, 30, 0))
                self.assertEqual(matrix["precision"], 1)
                self.assertAlmostEqual(matrix["recall_ci"][0], 0.82339, places=5)
                self.assertEqual(rows["by_serialized_size"]["short"]["answers"], 50)
                self.assertEqual(rows["by_serialized_size"]["long"]["answers"], 0)
            dev = rep["development"][language]["natural"]
            self.assertLess(
                dev["usage"]["new_excerpt"]["message_bytes"], dev["usage"]["new_original"]["message_bytes"]
            )
            self.assertEqual(
                rep["development"][language]["natural"]["wording_pair"]["unhelpful"]["only_second_correct"], 1
            )
            self.assertEqual(dev["wording_pair"]["contradicted"]["both_correct"], 1)
            self.assertEqual(dev["wording_pair"]["union"]["both_correct"], 1)
        self.assertEqual(rep["usage"]["old_original"]["retries"], 2)
        self.assertEqual(rep["budget"]["spent"], {"events": 628, "cost_microusd": 1878})
        self.assertEqual(rep["samples"][0]["evidence_selectors"], wc.SELECTORS)
        self.assertEqual(len(rep["samples"][0]["messages_sha256"]["old_original"]), 1)
        self.assertEqual(
            rep["samples"][0]["diagnoses"],
            {"semantic": ["redundant", "contradicted"], "literal": [], "omissions": ["missed separate gap"]},
        )

    def test_insufficient_support_and_budget_fail_closed(self):
        rep = self.run_report(confirmation=self.confirmation[:-1], budget={"events": 1000, "cost_microusd": 1})
        self.assertFalse(rep["passed"])
        self.assertFalse(rep["condition_passed"]["new_excerpt"])
        self.assertFalse(rep["budget"]["passed"])

    def test_precision_and_recall_gates_with_adequate_support(self):
        samples = deepcopy(self.confirmation)
        positives = negatives = 0
        for sample in samples:
            if not sample["case_id"].startswith("US-natural-"):
                continue
            event = sample["receipts"]["new_excerpt"]["packets"][0]["events"][0]
            decisions = event["decisions"]
            decision = next(item for item in decisions if item["policy_id"] == "fixture-unhelpful")
            if decision["flagged"] and positives < 5:
                decision["flagged"] = False
                positives += 1
            elif not decision["flagged"] and negatives < 3:
                decision["flagged"] = True
                negatives += 1
            event.update(recorded_score(self.pins["new_excerpt"], decisions))
        report = self.run_report(confirmation=samples)
        self.assertFalse(report["passed"])
        self.assertEqual(report["condition_passed"], {"new_excerpt": False})
        matrix = report["confirmation"]["en"]["natural"]["metrics"]["new_excerpt"]["unhelpful"]
        self.assertEqual((matrix["tp"], matrix["fp"], matrix["tn"], matrix["fn"]), (15, 3, 27, 5))
        self.assertFalse(matrix["passed"])

    def test_rejects_contamination_and_unresolved_label(self):
        pristine = self.confirmation[0]
        for key in (self.pool[0], self.development[0]["case_id"]):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "overlaps"):
                self.run_report(confirmation=[{**pristine, "case_id": key}])
        for source in (self.train[0], self.train[384]):
            duplicate = {**source, "id": "fresh-id"}
            with self.subTest(source=source["id"]), self.assertRaisesRegex(ValueError, "exact prompt"):
                self.run_report(
                    confirmation=[{**pristine, "case_id": duplicate["id"]}], train=[*self.train, duplicate]
                )
        changed = deepcopy(pristine)
        changed["label"]["status"] = "unresolved"
        with self.assertRaisesRegex(ValueError, "label is unresolved"):
            self.run_report(confirmation=[changed])
        changed["label"]["status"] = "resolved"
        changed["label"]["reviewer"] = changed["excerpt"]["reviewer"]
        with self.assertRaisesRegex(ValueError, "must be independent"):
            self.run_report(confirmation=[changed])
        with self.assertRaisesRegex(ValueError, "only train"):
            self.run_report(train=[{**self.train[0], "split": "test"}, *self.train[1:]])

    def test_distinct_cases_and_locked_condition(self):
        first = self.confirmation[0]
        with self.assertRaisesRegex(ValueError, "repeats case ID"):
            self.run_report(confirmation=[first, first])
        with self.assertRaisesRegex(ValueError, "development overlaps"):
            self.run_report(development=[{**self.development[0], "case_id": self.pool[0]}, self.development[1]])
        same_prompt = {**self.train[384], "id": "duplicate-dev-prompt"}
        with self.assertRaisesRegex(ValueError, "development overlaps"):
            self.run_report(
                development=[self.development[0], {**self.development[1], "case_id": same_prompt["id"]}],
                train=[*self.train, same_prompt],
            )
        with self.assertRaisesRegex(ValueError, "exact prompt"):
            source = next(row for row in self.train if row["id"] == first["case_id"])
            duplicate = {**source, "id": "duplicate-fresh-prompt"}
            self.run_report(
                confirmation=[first, {**first, "case_id": duplicate["id"]}], train=[*self.train, duplicate]
            )
        with self.assertRaisesRegex(ValueError, "both languages"):
            self.run_report(development=self.development[:1])
        with self.assertRaisesRegex(ValueError, "follow the selection lock"):
            self.run_report(confirmation=[{**first, "observed_at": DEV_TIME}])
        replayed = deepcopy(first)
        replayed["receipts"]["new_excerpt"]["packets"][0]["events"][0]["sent_at"] = DEV_TIME
        with self.assertRaisesRegex(ValueError, "scoring attempts fall outside"):
            self.run_report(confirmation=[replayed])
        with self.assertRaisesRegex(ValueError, "differs from the development"):
            self.run_report(selection_lock={**self.selection_lock(), "development_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "original-only confirmation"):
            self.run_report(selection_lock=self.selection_lock(condition="new_original"))

    def test_missing_mixed_natural_case_blocks_despite_planted_coverage(self):
        changed = deepcopy(self.train)
        for case in changed:
            if "-natural-" in case["id"]:
                gold = json.loads(case["messages"][1]["content"])
                if len(gold["findings"]) > 1:
                    gold["findings"] = gold["findings"][1:]
                    case["messages"][1]["content"] = json.dumps(gold)
        result = self.run_report(train=changed)
        self.assertFalse(result["passed"])
        self.assertEqual(result["coverage"]["en"]["mixed"], 0)

    def test_planted_support_neither_required_nor_counted(self):
        natural = [row for row in self.confirmation if row["kind"] == "natural"]
        planted = [row for row in self.confirmation if row["kind"] == "planted"]
        self.assertTrue(self.run_report(confirmation=natural)["passed"])
        self.assertFalse(self.run_report(confirmation=planted + natural[:-1])["passed"])
        self.assertFalse(
            self.run_report(confirmation=natural, budget={"events": 320, "cost_microusd": 10000})["passed"]
        )

    def test_original_can_be_selected_and_long_development_is_reported(self):
        row, long_sample = calibration_sample("long-dev", "BR", "natural", 3, self.pins, development=True, long=True)
        development = [*self.development, long_sample]
        fresh = [
            calibration_sample(
                f"{country}-natural-{i}",
                country,
                "natural",
                (0, 1, 2, 3, 0)[i % 5],
                self.pins,
                selected="new_original",
            )[1]
            for country in calibration.LANGUAGES
            for i in range(50)
        ]
        rep = self.run_report(
            confirmation=fresh,
            development=development,
            train=[*self.train, row],
            selection_lock=self.selection_lock(development, condition="new_original"),
        )
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["condition"], "new_original")
        lengths = rep["development"]["pt"]["natural"]["by_serialized_size"]
        self.assertEqual((lengths["short"]["answers"], lengths["long"]["answers"]), (1, 1))

    def test_cli_on_synthetic_files(self):
        with TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.jsonl"
            input_path = Path(directory) / "calibration.json"
            train_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.train), encoding="utf-8"
            )
            input_path.write_text(
                json.dumps(
                    {
                        "identities": self.pins,
                        "development": self.development,
                        "confirmation": self.confirmation,
                        "budget": {"events": 1000, "cost_microusd": 10000},
                        "synthetic_pool_ids": self.pool,
                        "selection_lock": self.selection_lock(),
                    }
                ),
                encoding="utf-8",
            )
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = calibration.main(["--train", str(train_path), "--input", str(input_path), "--synthetic"])
            self.assertEqual(code, 0, err.getvalue())
            self.assertTrue(json.loads(out.getvalue())["synthetic"])
            actual_sha = sha256(input_path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
                calibration.load_calibration(train_path, input_path, "0" * 64)
            with self.assertRaisesRegex(ValueError, "calibration input"):
                calibration.load_calibration(train_path, input_path, actual_sha)


if __name__ == "__main__":
    unittest.main()
