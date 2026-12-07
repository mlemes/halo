"""End-to-end tests with two synthetic filings and a fake OpenRouter client.

Run:  python3 -m unittest discover -s tests
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest

from casegen import assemble, common, prompts, rules, run_generation, splits, validate

BR_MARKDOWN = "\n".join(
    [
        "# Regulamento do Fundo Teste",
        "",
        "Cláusula 1. A taxa de administração é de 1% ao ano.",
        "",
        "Cláusula 2. O prazo de cotização para resgate é de D+1.",
        "",
        "Cláusula 3. O Fundo pode aplicar em cotas de outros fundos de investimento.",
        "",
        "Cláusula 4. O resgate é pago em D+2 após a cotização.",
        "",
        "Cláusula 5. A assembleia de cotistas se reúne anualmente.",
        "",
        "Cláusula 6. A gestão da carteira é exercida pelo gestor contratado.",
    ]
)

US_MARKDOWN = "\n".join(
    [
        "# Prospectus",
        "",
        "The Fund makes repurchase offers at periodic intervals.",
        "",
        "The repurchase offer amount is 5% of outstanding shares.",
        "",
        "The repurchase pricing date is 10 days after the repurchase request deadline.",
        "",
        "The Fund pays repurchases within 7 days.",
        "",
        "The board of directors sets the repurchase request deadline.",
        "",
        "The Fund computes its net asset value weekly.",
    ]
)


def _finding(ftype, clause, provisions, explanation, edit=None, question=None, introduced=False):
    return {
        "type": ftype,
        "clause_id": clause,
        "document_evidence_ids": [clause],
        "provision_ids": provisions,
        "explanation": explanation,
        "edit": edit,
        "question": question,
        "introduced_by_edit": introduced,
    }


def _gold(findings):
    if not findings:
        overall = "approvable"
    elif any(finding["type"] == "conflict" for finding in findings):
        overall = "not_approvable"
    else:
        overall = "insufficient_information"
    return {"overall": overall, "findings": findings}


def _version(index, name, edit, gold, clauses, provisions, interacts=None):
    return {
        "case_id": "SHA-" + str(index),
        "version": name,
        "edit_applied": edit,
        "gold": gold,
        "touches": {"clause_ids": clauses, "provision_ids": provisions},
        "interacts_with": interacts or [],
        "needs_expert_review": False,
        "ambiguity_note": None,
    }


def _response(sha, split, country, category, family, review_date, spec):
    versions = []
    for index, (name, span, new_span, findings, clauses, provisions) in enumerate(spec):
        edit = None
        if span is not None:
            edit = {"page": None, "original_span": span, "new_span": new_span}
        versions.append(_version(index, name, edit, _gold(findings), clauses, provisions))
    for version in versions:
        version["case_id"] = version["case_id"].replace("SHA", sha)
    baseline = versions[0]["gold"]["findings"]
    return {
        "source_sha256": sha,
        "split": split,
        "country": country,
        "category": category,
        "fund_family_id": family,
        "review_date": review_date,
        "baseline_findings": baseline,
        "versions": versions,
        "new_rule_cases": [],
        "skipped": [],
    }


BR_SPEC = [
    ("original", None, None, [], [], []),
    (
        "viola_norma",
        "A taxa de administração é de 1% ao ano.",
        "A taxa de administração é de 3% ao ano.",
        [_finding("conflict", "cl-1", ["cvm175-pg-art5-par7"], "A taxa excede o limite do regulamento.",
                  {"current_span": "3% ao ano", "replacement_span": "1% ao ano"}, introduced=True)],
        ["cl-1"], ["cvm175-pg-art5-par7"],
    ),
    (
        "contradiz_documento",
        "O prazo de cotização para resgate é de D+1.",
        "O prazo de cotização para resgate é de D+5.",
        [_finding("conflict", "cl-2", ["cvm175-pg-art5-par1"], "O prazo contradiz outra cláusula do fundo.",
                  {"current_span": "D+5", "replacement_span": "D+1"}, introduced=True)],
        ["cl-2"], ["cvm175-pg-art5-par1"],
    ),
    (
        "reescrita_inofensiva",
        "O Fundo pode aplicar em cotas de outros fundos de investimento.",
        "O Fundo pode investir em cotas de outros fundos de investimento.",
        [], ["cl-3"], [],
    ),
    (
        "falso_alarme",
        "O resgate é pago em D+2 após a cotização.",
        "O resgate é pago em até D+2 após a cotização.",
        [], ["cl-4"], [],
    ),
    (
        "falta_documento",
        "A assembleia de cotistas se reúne anualmente.",
        "A assembleia de cotistas se reúne anualmente, conforme o apêndice não fornecido.",
        [_finding("insufficient_information", "cl-5", ["cvm175-pg-art5-par2"], "Falta o apêndice citado.",
                  question="Qual é o teor do apêndice não fornecido?", introduced=True)],
        ["cl-5"], ["cvm175-pg-art5-par2"],
    ),
    (
        "falta_fato",
        "A gestão da carteira é exercida pelo gestor contratado.",
        "A gestão da carteira é exercida por prestador não indicado neste documento.",
        [_finding("insufficient_information", "cl-6", ["cvm175-pg-art6"], "Falta identificar o prestador.",
                  question="Quem exerce a gestão da carteira?", introduced=True)],
        ["cl-6"], ["cvm175-pg-art6"],
    ),
]

US_SPEC = [
    ("original", None, None, [], [], []),
    (
        "viola_norma",
        "The Fund makes repurchase offers at periodic intervals.",
        "The Fund makes repurchase offers whenever it chooses.",
        [_finding("conflict", "u-1", ["sec-23c-3-a-3"], "The offer is not at periodic intervals.",
                  {"current_span": "whenever it chooses", "replacement_span": "at periodic intervals"}, introduced=True)],
        ["u-1"], ["sec-23c-3-a-3"],
    ),
    (
        "contradiz_documento",
        "The repurchase offer amount is 5% of outstanding shares.",
        "The repurchase offer amount is 50% of outstanding shares.",
        [_finding("conflict", "u-2", ["sec-23c-3-b-1"], "The offer amount contradicts the stated policy.",
                  {"current_span": "50%", "replacement_span": "5%"}, introduced=True)],
        ["u-2"], ["sec-23c-3-b-1"],
    ),
    (
        "reescrita_inofensiva",
        "The repurchase pricing date is 10 days after the repurchase request deadline.",
        "The repurchase pricing date is ten days after the repurchase request deadline.",
        [], ["u-3"], [],
    ),
    (
        "falso_alarme",
        "The Fund pays repurchases within 7 days.",
        "The Fund pays repurchases within seven days.",
        [], ["u-4"], [],
    ),
    (
        "falta_documento",
        "The board of directors sets the repurchase request deadline.",
        "The board of directors sets the repurchase request deadline under a policy not provided.",
        [_finding("insufficient_information", "u-5", ["sec-23c-3-b-4-i"], "The policy is missing.",
                  question="What is the repurchase request deadline policy?", introduced=True)],
        ["u-5"], ["sec-23c-3-b-4-i"],
    ),
    (
        "falta_fato",
        "The Fund computes its net asset value weekly.",
        "The Fund computes its net asset value at the discretion of the adviser.",
        [_finding("insufficient_information", "u-6", ["sec-23c-3-b-7-i"], "The frequency is not stated.",
                  question="How often is net asset value computed?", introduced=True)],
        ["u-6"], ["sec-23c-3-b-7-i"],
    ),
]


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="casegen-test-")
        self.inputs = os.path.join(self.tmp, "inputs")
        self.out = os.path.join(self.tmp, "out")
        os.makedirs(os.path.join(self.inputs, "release"))
        shutil.copytree(common.ROOT / "inputs" / "rules", os.path.join(self.inputs, "rules"))
        self.br_sha = common.sha256_text(BR_MARKDOWN)
        self.us_sha = common.sha256_text(US_MARKDOWN)
        self.filings = [
            self._filing(self.br_sha, "BR", "pt", "Renda Fixa", "Regulamento", "br-1.docx", BR_MARKDOWN),
            self._filing(self.us_sha, "US", "en", "Credit", "424B3", "us-1.htm", US_MARKDOWN),
        ]
        self._write_jsonl(os.path.join(self.inputs, "release", "filings.jsonl"), self.filings)
        meta = {
            self.br_sha: {"fund_id": "12345678000199", "filed_on": "2026-01-15", "src": "test"},
            self.us_sha: {"fund_id": "0001234567", "filed_on": "2025-06-01", "src": "test"},
        }
        with open(os.path.join(self.inputs, "release", "filing-meta.json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle)
        self._old_env = dict(os.environ)
        os.environ["CASEGEN_INPUTS"] = self.inputs
        os.environ["CASEGEN_OUT"] = self.out
        os.environ.pop("OPENROUTER_API_KEY", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._old_env)
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _filing(sha, country, language, category, document_type, source_id, markdown):
        return {
            "source_id": source_id,
            "source_sha256": sha,
            "country": country,
            "language": language,
            "category": category,
            "document_type": document_type,
            "source_format": "docx",
            "source_url": "https://example.invalid/" + source_id,
            "reuse_terms": None,
            "markdown_name": source_id + ".md",
            "markdown_sha256": sha,
            "markdown": markdown,
        }

    @staticmethod
    def _write_jsonl(path, rows):
        with open(path, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _fake_client(self, body):
        blob = json.dumps(body)
        if self.br_sha in blob:
            canned = _response(
                self.br_sha, "train", "BR", "Renda Fixa", "12345678000199", "2026-01-15", BR_SPEC
            )
        elif self.us_sha in blob:
            canned = _response(
                self.us_sha, "train", "US", "Credit", "0001234567", "2025-06-01", US_SPEC
            )
        else:
            raise AssertionError("fake client received an unknown filing")
        content = json.dumps(canned)
        payload = {
            "choices": [{"message": {"content": content}}],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
        }
        return {
            "status": 200,
            "text": json.dumps(payload),
            "started_at": "2026-12-06T00:00:00+00:00",
            "finished_at": "2026-12-06T00:00:01+00:00",
        }

    def test_end_to_end(self):
        rules.main([])
        splits.main([])

        # dry run writes one request file per selected filing
        run_generation.main(["--dry-run", "--limit", "2"])
        requests = os.listdir(os.path.join(self.out, "requests"))
        self.assertEqual(len(requests), 2)
        body = json.loads(open(os.path.join(self.out, "requests", requests[0]), encoding="utf-8").read())
        self.assertEqual(body["provider"]["only"], ["OpenAI"])
        self.assertEqual(body["max_tokens"], 20000)

        # generation with the fake client
        run_generation.main(["--limit", "2"], client=self._fake_client)
        receipts = os.listdir(os.path.join(self.out, "receipts"))
        self.assertEqual(len(receipts), 2)
        usage_lines = open(os.path.join(self.out, "usage.jsonl"), encoding="utf-8").read().splitlines()
        self.assertEqual(len(usage_lines), 2)

        # validation accepts both
        validate.main([])
        validation_rows = common.read_jsonl(os.path.join(self.out, "validation.jsonl"))
        self.assertEqual(len(validation_rows), 2)
        self.assertTrue(all(row["accepted"] for row in validation_rows), validation_rows)
        rejected = json.load(open(os.path.join(self.out, "rejected.json"), encoding="utf-8"))
        self.assertEqual(rejected["rejected"], [])

        # assembly: 12 cases per train filing
        assemble.main([])
        train = common.read_jsonl(os.path.join(self.out, "dataset", "train.jsonl"))
        self.assertEqual(len(train), 24)
        for sha in (self.br_sha, self.us_sha):
            rows = [row for row in train if row["source_sha256"] == sha]
            self.assertEqual(len(rows), 12)
            self.assertEqual([row["version"] for row in rows], list(range(12)))
            for row in rows:
                self.assertEqual([m["role"] for m in row["messages"]], ["user", "assistant"])
                self.assertNotIn("original_span", row["messages"][0]["content"])
                answer = json.loads(row["messages"][1]["content"])
                self.assertIn(answer["overall"], ("approvable", "not_approvable", "insufficient_information"))
                self.assertNotIn("introduced_by_edit", json.dumps(answer))
        # combination 11 merges two conflicts and one missing-information finding
        combo = [row for row in train if row["source_sha256"] == self.br_sha and row["version"] == 11][0]
        answer = json.loads(combo["messages"][1]["content"])
        self.assertEqual(len(answer["findings"]), 3)
        self.assertEqual(answer["overall"], "not_approvable")

        # no secrets anywhere
        for root, _dirs, files in os.walk(self.out):
            for name in files:
                text = open(os.path.join(root, name), encoding="utf-8", errors="ignore").read()
                self.assertNotIn("sk-or-", text)
                self.assertNotIn("OPENROUTER_API_KEY", text)

    def test_malformed_response_is_rejected(self):
        rules.main([])
        splits.main([])
        row = {
            "source_sha256": self.br_sha,
            "split": "train",
            "country": "BR",
            "category": "Renda Fixa",
            "family_id": "12345678000199",
            "review_date": "2026-01-15",
            "ruleset_id": "cvm175-fif@2026-03-04",
        }
        provisions = common.load_provisions()
        ruleset_ids = common.ruleset_provision_ids(row["ruleset_id"], provisions)
        good = _response(
            self.br_sha, "train", "BR", "Renda Fixa", "12345678000199", "2026-01-15", BR_SPEC
        )
        self.assertTrue(validate.validate_payload(good, row, BR_MARKDOWN, ruleset_ids, common.all_provision_ids(provisions))["accepted"])

        # duplicated span (occurs twice) and an unknown provision ID
        broken = json.loads(json.dumps(good))
        broken["versions"][1]["edit_applied"]["original_span"] = "Cláusula"
        broken["versions"][1]["gold"]["findings"][0]["provision_ids"] = ["cvm175-pg-art999"]
        outcome = validate.validate_payload(
            broken, row, BR_MARKDOWN, ruleset_ids, common.all_provision_ids(provisions)
        )
        self.assertIn("viola_norma", outcome["dropped_versions"])  # bad single version is dropped, filing kept
        self.assertTrue(any("occurs" in error for error in outcome["errors"]))
        self.assertTrue(any("art999" in error for error in outcome["errors"]))

    def test_retry_rejected_appends_feedback(self):
        rules.main([])
        splits.main([])
        receipts = os.path.join(self.out, "receipts")
        os.makedirs(receipts, exist_ok=True)
        failed = {
            "source_sha256": self.br_sha,
            "split": "train",
            "ruleset_id": "cvm175-fif@2026-03-04",
            "model": "openai/gpt-6-luna",
            "request_hash": "failed",
            "updated_at": "2026-12-06T00:00:00+00:00",
            "attempts": [
                {
                    "n": 1,
                    "http_status": 500,
                    "parsed": False,
                    "response_text": "",
                    "usage": {},
                    "error": "HTTP 500",
                }
            ],
        }
        with open(os.path.join(receipts, self.br_sha + ".json"), "w", encoding="utf-8") as handle:
            json.dump(failed, handle)
        with open(os.path.join(self.out, "rejected.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "rejected": [
                        {
                            "source_sha256": self.br_sha,
                            "split": "train",
                            "model": "openai/gpt-6-luna",
                            "errors": ["viola_norma: original_span occurs 0 times in the document"],
                        }
                    ]
                },
                handle,
            )
        seen = []

        def client(body):
            seen.append(json.dumps(body, ensure_ascii=False))
            return self._fake_client(body)

        run_generation.main(["--retry-rejected"], client=client)
        self.assertEqual(len(seen), 1)
        self.assertIn("Feedback do validador", seen[0])
        retried = json.load(open(os.path.join(receipts, self.br_sha + ".json"), encoding="utf-8"))
        self.assertEqual(len(retried["attempts"]), 2)
        self.assertTrue(retried["attempts"][-1]["parsed"])

    def test_new_rule_case_validation(self):
        rules.main([])
        provisions = common.load_provisions()
        lookup = {ruleset: common.ruleset_provision_ids(ruleset, provisions) for ruleset in {
            info["ruleset_id"] for info in provisions
        }}
        row = {
            "source_sha256": self.br_sha,
            "split": "test_oot",
            "country": "BR",
            "category": "FIDC",
            "family_id": "12345678000199",
            "review_date": "2026-06-01",
            "ruleset_id": "cvm175-fidc@2026-03-05",
        }
        response = _response(
            self.br_sha, "test_oot", "BR", "FIDC", "12345678000199", "2026-06-01", BR_SPEC
        )
        amendment = {
            "provision_id": "cvm175-a2-art2-inc13-ale-e",
            "old_text": "e) o devedor seja sociedade empresária em recuperação judicial ou extrajudicial;",
            "new_text": "e) o devedor seja sociedade empresária em recuperação judicial, extrajudicial ou falimentar;",
            "resolution_label": "Resolução CVM 999/27",
            "in_force_from": "2027-03-01",
            "fictional": True,
        }
        response["new_rule_cases"] = [
            {
                "case_id": self.br_sha + "-nr1",
                "slice": "fictional_amendment",
                "kind": "became_invalid",
                "amendment": amendment,
                "edit_applied": None,
                "review_date": "2027-01-01",
                "gold": _gold(
                    [
                        _finding(
                            "conflict",
                            "cl-1",
                            ["cvm175-a2-art2-inc13-ale-e"],
                            "A cláusula deixou de ser conforme com a nova redação.",
                            {"current_span": "1% ao ano", "replacement_span": "0,5% ao ano"},
                        )
                    ]
                ),
                "gold_under_old_wording": _gold([]),
                "needs_expert_review": True,
                "ambiguity_note": None,
            }
        ]
        outcome = validate.validate_payload(
            response,
            row,
            BR_MARKDOWN,
            lookup[row["ruleset_id"]],
            common.all_provision_ids(provisions),
            ruleset_lookup=lookup,
        )
        self.assertTrue(outcome["accepted"], outcome["errors"])

        broken = json.loads(json.dumps(response))
        broken["new_rule_cases"][0]["amendment"]["new_text"] = amendment["old_text"]
        outcome = validate.validate_payload(
            broken,
            row,
            BR_MARKDOWN,
            lookup[row["ruleset_id"]],
            common.all_provision_ids(provisions),
            ruleset_lookup=lookup,
        )
        self.assertTrue(outcome["dropped_new_rule_cases"])  # bad new-rule case is dropped

        amended, reason = assemble._amend_ruleset(
            common.load_ruleset_text("cvm175-fidc@2026-03-05"), amendment
        )
        self.assertEqual(reason, "")
        self.assertIn("falimentar", amended)

    def test_prompt_order_and_shared_prefix(self):
        rules.main([])
        ruleset = common.load_ruleset_text("cvm175-fif@2026-03-04")
        row = {
            "split": "train",
            "country": "BR",
            "category": "Renda Fixa",
            "review_date": "2026-03-04",
            "family_id": "12345678000199",
            "generator_model": "openai/gpt-6-luna",
        }
        filing = self._filing(self.br_sha, "BR", "pt", "Renda Fixa", "Regulamento", "br-1.docx", BR_MARKDOWN)
        messages = prompts.generator_messages(filing, row, ruleset, "NONE")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Você é um especialista", messages[0]["content"])
        system = messages[0]["content"]
        user = messages[1]["content"]
        # instructions + ruleset form the cached system prefix; filing data follows
        self.assertIn(ruleset, system)
        self.assertLess(system.index("Você é um especialista"), system.index(ruleset))
        self.assertTrue(user.startswith("## Metadados"))
        self.assertLess(user.index("## Metadados"), user.index(BR_MARKDOWN))

    def test_fidc_versions(self):
        rules.main([])
        pre = common.load_ruleset_text("cvm175-fidc@2026-03-04")
        after240 = common.load_ruleset_text("cvm175-fidc@2026-03-05")
        after247 = common.load_ruleset_text("cvm175-fidc@2026-11-01")
        def line(text, provision_id):
            for candidate in text.splitlines():
                if candidate.startswith("[" + provision_id + "]"):
                    return candidate
            return ""

        old_rule = line(pre, "cvm175-a2-art2-inc13-ale-e")
        new_rule = line(after240, "cvm175-a2-art2-inc13-ale-e")
        self.assertIn("devedor ou coobrigado", old_rule)
        self.assertIn("devedor seja sociedade empresária em recuperação", new_rule)
        self.assertNotEqual(old_rule, new_rule)
        self.assertTrue(line(pre, "cvm175-a2-art2-par1-inc1-ale-b"))
        self.assertEqual(line(after240, "cvm175-a2-art2-par1-inc1-ale-b"), "")
        self.assertIn("[cvm175-a2-art31-inc2]", after240)
        self.assertIn("10 (dez) dias úteis", after240)
        self.assertIn("[cvm175-a2-art31-inc3]", after240)
        self.assertNotIn("[cvm175-a2-art31-inc3]", after247)
        self.assertIn("[cvm175-a2-art56-A]", after247)
        self.assertNotIn("[cvm175-a2-art56-A]", after240)


if __name__ == "__main__":
    unittest.main()


class ReviewerPromptSchemaTest(unittest.TestCase):
    def test_reviewer_prompt_shows_answer_schema(self):
        # The prompt must show the answer format; without it an untuned model has to guess the keys.
        for country in ("BR", "US"):
            text = prompts.reviewer_prompt(country, "CTX", "DOC", "2026-01-01")
            for key in ('"overall"', '"findings"', '"type"', '"provision_ids"', '"current_span"', '"replacement_span"', '"question"'):
                self.assertIn(key, text)
            self.assertLess(text.index('"overall"'), text.index("CTX"))
