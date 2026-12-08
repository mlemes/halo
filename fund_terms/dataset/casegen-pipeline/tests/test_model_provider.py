"""Tests for --model/--provider routing, with two synthetic filings and a fake client.

Run:  python3 -m unittest discover -s tests

The synthetic inputs mirror tests/test_pipeline.py: a temporary CASEGEN_INPUTS
tree holding release/filings.jsonl, release/filing-meta.json and a copy of
inputs/rules.  That inputs tree is not in git, so these tests skip cleanly when
it is absent instead of failing.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest

from casegen import common, prompts, rules, run_generation, splits

RULES_INPUTS = common.ROOT / "inputs" / "rules"

BR_MARKDOWN = "\n".join(
    ["# Regulamento do Fundo Teste", ""]
    + [f"Cláusula {index}. O prazo de cotização para resgate é de D+{index}." for index in range(1, 9)]
)

US_MARKDOWN = "\n".join(
    ["# Prospectus", ""]
    + [
        f"The Fund makes repurchase offers at periodic intervals (section {index})."
        for index in range(1, 9)
    ]
)

MODEL = "deepseek/deepseek-v4.1-flash"
PROVIDER = "baseten"


class RoutingTest(unittest.TestCase):
    def setUp(self):
        if not RULES_INPUTS.is_dir():
            self.skipTest(f"{RULES_INPUTS} is not in git; synthetic pipeline inputs are unavailable")
        self.tmp = tempfile.mkdtemp(prefix="casegen-routing-")
        self.inputs = os.path.join(self.tmp, "inputs")
        self.out = os.path.join(self.tmp, "out")
        os.makedirs(os.path.join(self.inputs, "release"))
        shutil.copytree(RULES_INPUTS, os.path.join(self.inputs, "rules"))
        self.br_sha = common.sha256_text(BR_MARKDOWN)
        self.us_sha = common.sha256_text(US_MARKDOWN)
        filings = [
            self._filing(self.br_sha, "BR", "pt", "Renda Fixa", "Regulamento", "br-1.docx", BR_MARKDOWN),
            self._filing(self.us_sha, "US", "en", "Credit", "424B3", "us-1.htm", US_MARKDOWN),
        ]
        self._write_jsonl(os.path.join(self.inputs, "release", "filings.jsonl"), filings)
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
        with contextlib.redirect_stdout(io.StringIO()):
            rules.main([])
            splits.main([])
        self.rows = common.load_splits()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._old_env)
        shutil.rmtree(self.tmp, ignore_errors=True)

    # --- fixtures -----------------------------------------------------------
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

    @staticmethod
    def _fake_client(body):
        payload = {
            "choices": [{"message": {"content": json.dumps({"overall": "approvable", "findings": []})}}],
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

    # --- helpers ------------------------------------------------------------
    def _run_main(self, argv, client=None):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = run_generation.main(argv, client=client)
        return code, out.getvalue()

    def _expected_bodies(self):
        """The bodies the split rows build, i.e. with no routing override."""
        with contextlib.redirect_stdout(io.StringIO()):
            return {
                row["source_sha256"]: body
                for _filing, row, body in prompts.iter_requests()
            }

    def _request_files(self):
        folder = os.path.join(self.out, "requests")
        result = {}
        for name in sorted(os.listdir(folder)):
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                result[name[: -len(".json")]] = json.load(handle)
        return result

    def _receipt(self, sha):
        with open(os.path.join(self.out, "receipts", sha + ".json"), encoding="utf-8") as handle:
            return json.load(handle)

    def _usage(self):
        with open(os.path.join(self.out, "usage.jsonl"), encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    # --- tests --------------------------------------------------------------
    def test_without_flags_bodies_match_the_split_rows(self):
        expected = self._expected_bodies()
        self._run_main(["--dry-run"])
        written = self._request_files()
        self.assertEqual(set(written), set(expected))
        for sha, body in written.items():
            self.assertEqual(body, expected[sha])
            self.assertEqual(body["provider"], {"only": ["OpenAI"], "allow_fallbacks": False})

    def test_model_and_provider_override_request_bodies(self):
        expected = self._expected_bodies()
        self._run_main([
            "--dry-run", "--model", MODEL, "--provider", PROVIDER,
        ])
        written = self._request_files()
        self.assertEqual(set(written), set(expected))
        for sha, body in written.items():
            self.assertEqual(body["model"], MODEL)
            self.assertEqual(body["provider"], {"only": [PROVIDER], "allow_fallbacks": False})
            # everything else stays byte-identical to the unrouted body
            rest = {key: value for key, value in body.items() if key not in ("model", "provider")}
            base_rest = {key: value for key, value in expected[sha].items() if key not in ("model", "provider")}
            self.assertEqual(rest, base_rest)

    def test_provider_alone_only_changes_routing(self):
        expected = self._expected_bodies()
        self._run_main(["--dry-run", "--provider", PROVIDER])
        for sha, body in self._request_files().items():
            self.assertEqual(body["model"], expected[sha]["model"])
            self.assertEqual(body["provider"], {"only": [PROVIDER], "allow_fallbacks": False})

    def test_receipts_and_usage_record_the_override(self):
        code, output = self._run_main(
            ["--limit", "1", "--model", MODEL, "--provider", PROVIDER],
            client=self._fake_client,
        )
        self.assertEqual(code, 0)
        names = os.listdir(os.path.join(self.out, "receipts"))
        self.assertEqual(len(names), 1)
        receipt = self._receipt(names[0][: -len(".json")])
        self.assertEqual(receipt["model"], MODEL)
        self.assertEqual(receipt["provider"], {"only": [PROVIDER], "allow_fallbacks": False})
        usage = self._usage()
        self.assertEqual(len(usage), 1)
        self.assertEqual(usage[0]["model"], MODEL)
        self.assertEqual(usage[0]["cost_usd"], 0.0)  # unknown model: common.PRICES has no entry
        self.assertIn(f"{MODEL}: 1 calls", output)

    def test_receipts_record_provider_without_flags(self):
        self._run_main(["--limit", "1"], client=self._fake_client)
        names = os.listdir(os.path.join(self.out, "receipts"))
        self.assertEqual(len(names), 1)
        receipt = self._receipt(names[0][: -len(".json")])
        self.assertEqual(receipt["provider"], {"only": ["OpenAI"], "allow_fallbacks": False})
        self.assertEqual(receipt["model"], self.rows[receipt["source_sha256"]]["generator_model"])
        self.assertEqual(self._usage()[0]["model"], receipt["model"])

    def test_model_without_provider_fails_before_any_write(self):
        before = {
            os.path.join(root, name) for root, _dirs, files in os.walk(self.out) for name in files
        }
        with self.assertRaises(SystemExit) as raised:
            self._run_main(["--model", MODEL])
        self.assertNotEqual(raised.exception.code, 0)
        after = {
            os.path.join(root, name) for root, _dirs, files in os.walk(self.out) for name in files
        }
        self.assertEqual(after, before)  # no request file, receipt or usage row was written

    def test_no_key_in_output(self):
        self._run_main(["--limit", "1", "--model", MODEL, "--provider", PROVIDER], client=self._fake_client)
        for root, _dirs, files in os.walk(self.out):
            for name in files:
                text = open(os.path.join(root, name), encoding="utf-8", errors="ignore").read()
                self.assertNotIn("sk-or-", text)
                self.assertNotIn("OPENROUTER_API_KEY", text)


if __name__ == "__main__":
    unittest.main()
