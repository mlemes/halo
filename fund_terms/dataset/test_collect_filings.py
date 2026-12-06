import hashlib
import io
import json
import runpy
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from collect_filings import collect_document, replay_source, supplemental_rules, collect_rules
from filing_store import FilingStore, RegulatorRedirect, checked_url
from filing_rules import rules_for
from filing_sources import discover_sec
from datetime import date
from urllib.request import Request


class DatedRuleTests(unittest.TestCase):
    def test_brazilian_pilot_uses_the_original_rule_and_its_commencement(self):
        rules = list(rules_for("BR", "2026-02-13"))
        self.assertEqual(len(rules), 2)
        self.assertTrue(all(r["as_of"] == "2026-02-13" for r in rules))
        self.assertTrue(all(r["expected_sha256"] for r in rules))
        self.assertEqual({r["published_on"] for r in rules}, {"2022-12-28", "2023-03-30"})
        self.assertEqual(list(rules_for("BR", "2022-01-01")), [])

    def test_us_rule_uses_the_filing_date_in_the_actual_source(self):
        first, = rules_for("US", "2019-03-05")
        later, = rules_for("US", "2019-03-08")
        self.assertIn("/2019-03-05/", first["official_url"])
        self.assertIn("/2019-03-08/", later["official_url"])
        self.assertIn("270.23c-3", first["locator"])
        self.assertEqual(first["expected_sha256"],
                         "dbc11d8a3c987c02d7e468c254e7e02c1a4c892f39d38a6017ff7c30b1aa8816")


class Response(io.BytesIO):
    def __init__(self, url, body, content_type):
        super().__init__(body)
        self.url = url
        self.status = 200
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def geturl(self):
        return self.url

    def getcode(self):
        return self.status


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.cnpj = "00.832.435/0001-00"
        self.index = "https://dados.cvm.gov.br/dados/FI/DOC/EVENTUAL/DADOS/eventual_fi_2026.csv"
        base = "https://web.cvm.gov.br/app/fundosweb/fundos/regulamento/obter/por/arquivo/"
        self.rules = base + "fund.pdf"
        self.annex = base + "annex.pdf"
        self.law = "https://conteudo.cvm.gov.br/export/sites/cvm/legislacao/resolucoes/anexos/100/resol175.pdf"
        csv = (
            "CNPJ_FUNDO_CLASSE;DT_RECEB;DT_COMPTC;TP_DOC;NM_ARQ;LINK_ARQ;ID_SUBCLASSE;ID_DOC\n"
            f"{self.cnpj};2026-02-13;2026-02-13;REGUL FDO;fund.pdf;{self.rules};;1\n"
            f"{self.cnpj};2026-02-13;2026-02-13;SGF ANEXO;annex.pdf;{self.annex};;2\n"
            f"{self.cnpj};2026-02-14;2026-02-14;REGUL FDO;later.pdf;{base}later.pdf;;3\n"
        ).encode()
        self.bodies = {
            self.index: (csv, "text/csv"),
            self.rules: (b"%PDF-1.4\noriginal filing\n%%EOF", "application/pdf"),
            self.law: (b"%PDF-1.4\nlegal fixture\n%%EOF", "application/pdf"),
        }
        self.bodies[self.annex] = self.bodies[self.rules]
        self.requests = []

    def fetch(self, request, **kwargs):
        url = request.full_url
        self.requests.append(url)
        if url not in self.bodies:
            raise HTTPError(url, 404, "Not found", Message(), None)
        return Response(url, *self.bodies[url])

    def collect(self, *args):
        script = Path(__file__).with_name("collect_filings.py")
        argv = [str(script), "--start", "2026-02-13", "--end", "2026-02-13",
                "--cnpj", self.cnpj, "--output", str(self.output), *args]
        rule = {"jurisdiction": "BR", "as_of": "2026-02-13", "rule_id": "fixture",
                "official_url": self.law, "locator": "Article 5"}
        with (patch.object(sys, "argv", argv), patch("urllib.request.urlopen", side_effect=self.fetch),
              patch("filing_rules.rules_for", return_value=[rule]),
              redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            try:
                runpy.run_path(str(script), run_name="__main__")
            except SystemExit as exit_status:
                return exit_status.code or 0
        return 0

    def documents(self):
        return json.loads((self.output / "manifest.json").read_text())["documents"]

    def test_resume_repair_and_version_replacements(self):
        self.assertEqual(self.collect(), 0)
        docs = self.documents()
        self.assertEqual({d["official_url"] for d in docs}, {self.rules, self.annex})
        self.assertEqual(len({d["local_path"] for d in docs}), 1)
        old_path = self.output / docs[0]["local_path"]
        original = old_path.read_bytes()
        self.requests.clear()
        self.assertEqual(self.collect(), 0)
        self.assertNotIn(self.rules, self.requests)
        self.assertNotIn(self.annex, self.requests)

        old_path.write_bytes(b"damaged cache file")
        self.assertEqual(self.collect(), 0)
        self.assertEqual(old_path.read_bytes(), original)
        self.bodies[self.rules] = (b"%PDF-1.4\nreplacement\n%%EOF", "application/pdf")
        self.assertEqual(self.collect("--refresh"), 0)
        versions = [d for d in self.documents() if d["official_url"] == self.rules]
        self.assertEqual(len(versions), 2)
        for d in versions:
            self.assertEqual(hashlib.sha256((self.output / d["local_path"]).read_bytes()).hexdigest(), d["sha256"])

    def test_missing_attachment_is_reported_and_can_be_retried(self):
        del self.bodies[self.annex]
        self.assertNotEqual(self.collect(), 0)
        self.assertTrue(any(d["official_url"] == self.annex and d["status"] != "downloaded"
                            for d in self.documents()))
        self.bodies[self.annex] = self.bodies[self.rules]
        self.assertEqual(self.collect(), 0)
        self.assertTrue(any(d["official_url"] == self.annex and d["status"] == "downloaded"
                            for d in self.documents()))


    def test_interruption_preserves_completed_download_for_the_next_run(self):
        real_fetch = self.fetch

        def interrupted(request, **kwargs):
            if request.full_url == self.annex:
                raise KeyboardInterrupt
            return real_fetch(request, **kwargs)

        with patch.object(self, "fetch", interrupted), self.assertRaises(KeyboardInterrupt):
            self.collect()
        self.assertEqual(self.documents()[0]["status"], "downloaded")
        self.requests.clear()
        self.assertEqual(self.collect(), 0)
        self.assertNotIn(self.rules, self.requests)
        self.assertIn(self.annex, self.requests)

    def test_refresh_failure_retries_without_discarding_the_verified_version(self):
        self.assertEqual(self.collect(), 0)
        original = (self.output / self.documents()[0]["local_path"]).read_bytes()
        del self.bodies[self.annex]
        self.assertNotEqual(self.collect("--refresh"), 0)
        versions = [row for row in self.documents() if row["official_url"] == self.annex]
        self.assertEqual({row["status"] for row in versions}, {"failed", "downloaded"})
        self.bodies[self.annex] = (original, "application/pdf")
        self.assertEqual(self.collect(), 0)
        self.assertEqual(len(self.documents()), 2)

    def test_pilot_replay_rejects_changed_bytes_and_preserves_the_pinned_version(self):
        expected = hashlib.sha256(self.bodies[self.rules][0]).hexdigest()
        seed = {"jurisdiction": "BR", "fund_id": self.cnpj, "filing_id": "fund.pdf",
                "filed_on": "2026-02-13", "document_type": "REGUL FDO",
                "official_url": self.rules, "sha256": expected, "index_url": self.index,
                "index_sha256": hashlib.sha256(self.bodies[self.index][0]).hexdigest()}
        path = self.output / "seed.json"
        path.write_text(json.dumps({"documents": [seed]}))
        flags = ("--pilot-manifest", str(path))
        self.assertEqual(self.collect(*flags), 0)
        self.bodies[self.rules] = (b"%PDF-1.4 revised", "application/pdf")
        self.assertNotEqual(self.collect(*flags, "--refresh"), 0)
        original, failed = self.documents()
        self.assertEqual(original["sha256"], expected)
        self.assertEqual(hashlib.sha256((self.output / original["local_path"]).read_bytes()).hexdigest(), expected)
        self.assertIn("SHA-256 mismatch", failed["reason"])


class EdgarTests(unittest.TestCase):
    cik = "0001735964"
    accession = "0001398344-19-004098"
    root = "https://data.sec.gov/submissions/"
    base = "https://www.sec.gov/Archives/edgar/data/1735964/000139834419004098/"

    def test_history_shard_and_repurchase_exhibit_with_missing_attachment(self):
        idx = self.base + self.accession + "-index.htm"
        primary = self.base + "prospectus.htm"
        repurchase = self.base + "offer.htm"
        cols = {"accessionNumber": [self.accession], "form": ["N-2/A"], "filingDate": ["2019-03-05"],
                "primaryDocument": ["prospectus.htm"], "fileNumber": ["333-01234"]}
        shard = f"CIK{self.cik}-submissions-001.json"
        recent = {k: [] for k in cols}
        root = {"cik": int(self.cik), "filings": {"recent": recent, "files": [
            {"name": shard, "filingFrom": "2019-01-01", "filingTo": "2019-03-31"},
            {"name": "unused", "filingFrom": "2025-01-01", "filingTo": "2025-03-31"}]}}
        page = b"""<html><table><tr><th>Description</th><th>Document</th><th>Type</th></tr>
          <tr><td></td><td><a href="prospectus.htm">prospectus.htm</a></td><td>N-2/A</td></tr>
          <tr><td>Repurchase policy</td><td><a href="offer.htm">offer.htm</a></td><td>EX-99</td></tr>
          <tr><td>Tender conditions</td><td>missing.htm</td><td>EX-99.2</td></tr>
          <tr><td>Logo</td><td><a href="logo.png">logo.png</a></td><td>GRAPHIC</td></tr></table></html>"""
        routes = {self.root + f"CIK{self.cik}.json": json.dumps(root).encode(),
                  self.root + shard: json.dumps(cols).encode(), idx: page,
                  primary: b"<html>prospectus</html>", repurchase: b"<html>offer</html>"}
        with tempfile.TemporaryDirectory() as tmp:
            def fetch(url):
                self.assertIn(url, routes)
                return routes[url], url

            store = FilingStore(Path(tmp), {}, fetch)
            with store.locked():
                day = date(2019, 3, 5)
                doc, = discover_sec(store, self.cik, day, day)
                collect_document(store, doc, None)
            docs = store.manifest["documents"]
            self.assertEqual(len(docs), 3)
            parent, offer, missing = docs
            self.assertEqual(parent["filing_id"], self.accession)
            self.assertEqual(parent["other_indexed_files"][0]["name"], "logo.png")
            self.assertEqual(offer["parent_filing_id"], self.accession)
            self.assertEqual(offer["official_url"], repurchase)
            self.assertEqual(missing["status"], "failed")
            self.assertIn("missing", missing["reason"])
            self.assertEqual(len(store.manifest["indexes"]), 3)

    def test_replay_requires_a_pin_and_matching_mirror_path(self):
        url = self.base + "prospectus.htm"
        mirror = url.replace("www.sec.gov", "edgar-mirror.sec-api.io")
        entry = {"official_url": url, "retrieved_from": mirror, "sha256": "a" * 64}
        self.assertEqual(replay_source(entry), (mirror, entry["sha256"]))
        for change in ({"retrieved_from": mirror + ".other"}, {"official_url": mirror},
                       {"sha256": None}, {"retrieved_from": "file:///tmp/test"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay_source({**entry, **change})
        with self.assertRaises(ValueError):
            checked_url("https://www.sec.gov@outside.example/source")
        with self.assertRaises(ValueError):
            RegulatorRedirect().redirect_request(Request(url), None, 302, "", {}, "https://outside.example/source")

    def test_fund_specific_order_is_only_used_when_published_and_effective(self):
        body = b"%PDF-1.7 order"
        url = "https://www.sec.gov/files/test-order.pdf"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rule = {"rule_id": "selected-order", "jurisdiction": "US", "fund_id": self.cik, "official_url": url,
                    "locator": "Order paragraph 3", "expected_sha256": hashlib.sha256(body).hexdigest(),
                    "published_on": "2019-03-06", "effective_on": "2019-03-05", "effective_until": "2019-03-09"}
            path = tmp / "reviewed-orders.json"
            path.write_text(json.dumps([rule]))
            rules, _ = supplemental_rules(path)
            docs = [{"jurisdiction": "US", "fund_id": fund, "filing_id": fund + day, "filed_on": day,
                     "official_url": self.base + "prospectus.htm"} for fund in (self.cik, "151515")
                    for day in ("2019-03-05", "2019-03-08", "2019-03-09")]
            store = FilingStore(tmp, {}, lambda u: (body, u))
            with store.locked(), patch("filing_rules.rules_for", return_value=[]):
                collect_rules(store, docs, rules)
            order, = store.manifest["rules"]
            self.assertEqual(order["as_of"], "2019-03-08")
            self.assertEqual(order["filing_id"], self.cik + "2019-03-08")
            self.assertEqual(order["sha256"], rule["expected_sha256"])


if __name__ == "__main__":
    unittest.main()
