import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balance_documents
import collect_us_topup
import publish_balanced


def _make_record(
    category: str,
    fund_id: str,
    doc_num: int,
    *,
    sha_num: int | None = None,
    **provenance: object,
) -> dict[str, object]:
    digest_id = doc_num if sha_num is None else sha_num
    record: dict[str, object] = {
        "category": category,
        "fund_id": fund_id,
        "sha256": f"{digest_id:064x}",
        "document_id": f"rec-{doc_num:04d}",
        "source_url": f"https://cvm.example/doc/{doc_num:04d}",
        "filing_date": "2026-02-13",
    }
    record.update(provenance)
    return record


class TestSelectBalanced(unittest.TestCase):
    def test_ragged_input_balances_to_target_and_preserves_provenance(self) -> None:
        records = [
            _make_record("fif", "fund-a", 1, page=3),
            _make_record("fif", "fund-b", 2, page=5),
            _make_record("fif", "fund-c", 3, page=7),
            _make_record("fif", "fund-d", 4, page=9),
            _make_record("fidc", "fund-e", 5, page=2),
            _make_record("fidc", "fund-f", 6, page=4),
            _make_record("fidc", "fund-g", 7, page=6),
        ]

        selected = balance_documents.select_balanced(records, ["fif", "fidc"], target=2)

        self.assertIsInstance(selected, list)
        self.assertEqual(len(selected), 4)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fif"), 2)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fidc"), 2)
        self.assertEqual(len({r["sha256"] for r in selected}), 4)

        by_doc = {r["document_id"]: r for r in records}
        for row in selected:
            original = by_doc[row["document_id"]]
            self.assertEqual(row["source_url"], original["source_url"])
            self.assertEqual(row["filing_date"], original["filing_date"])
            self.assertEqual(row["page"], original["page"])

    def test_scarce_category_caps_all_categories(self) -> None:
        records = [
            _make_record("fif", "fund-a", 1),
            _make_record("fif", "fund-b", 2),
            _make_record("fif", "fund-c", 3),
            _make_record("fif", "fund-d", 4),
            _make_record("fidc", "fund-e", 5),
            _make_record("fidc", "fund-f", 6),
        ]

        selected = balance_documents.select_balanced(records, ["fif", "fidc"], target=4)

        self.assertEqual(len(selected), 4)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fif"), 2)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fidc"), 2)
        self.assertEqual(len({r["sha256"] for r in selected}), 4)

    def test_duplicates_collapsed_before_counting(self) -> None:
        dup = _make_record("fif", "fund-a", 1)
        records = [
            dict(dup),
            dict(dup),
            dict(dup),
            _make_record("fif", "fund-b", 2),
            _make_record("fidc", "fund-c", 3),
            _make_record("fidc", "fund-d", 4),
            _make_record("fidc", "fund-e", 5),
        ]

        selected = balance_documents.select_balanced(records, ["fif", "fidc"], target=3)

        self.assertEqual(len(selected), 4)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fif"), 2)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fidc"), 2)
        self.assertEqual(len({r["sha256"] for r in selected}), 4)

    def test_crosslisted_hashes_excluded(self) -> None:
        shared_sha = 999
        records = [
            _make_record("fif", "fund-a", 1, sha_num=shared_sha),
            _make_record("fif", "fund-b", 2),
            _make_record("fidc", "fund-c", 3, sha_num=shared_sha),
            _make_record("fidc", "fund-d", 4),
            _make_record("fidc", "fund-e", 5),
        ]

        selected = balance_documents.select_balanced(records, ["fif", "fidc"], target=2)

        self.assertEqual(len(selected), 2)
        self.assertNotIn(f"{shared_sha:064x}", {r["sha256"] for r in selected})
        self.assertEqual({r["category"] for r in selected}, {"fif", "fidc"})

    def test_crosslisted_accession_with_different_digests_excluded(self) -> None:
        records = [
            _make_record("fif", "fund-a", 1, sha_num=101),
            _make_record("fif", "fund-b", 2),
            _make_record("fif", "fund-c", 3),
            _make_record("fidc", "fund-d", 1, sha_num=202),
            _make_record("fidc", "fund-e", 5),
            _make_record("fidc", "fund-f", 6),
        ]

        selected = balance_documents.select_balanced(records, ["fif", "fidc"], target=2)

        self.assertEqual(len(selected), 4)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fif"), 2)
        self.assertEqual(sum(1 for r in selected if r["category"] == "fidc"), 2)
        self.assertNotIn("rec-0001", {r["document_id"] for r in selected})
        self.assertEqual(len({r["document_id"] for r in selected}), 4)

    def test_crosslisted_exclusion_emptying_category_raises(self) -> None:
        shared_sha = 888
        records = [
            _make_record("fif", "fund-a", 1, sha_num=shared_sha),
            _make_record("fidc", "fund-b", 2, sha_num=shared_sha),
            _make_record("fidc", "fund-c", 3),
        ]

        with self.assertRaises(ValueError):
            balance_documents.select_balanced(records, ["fif", "fidc"], target=1)

    def test_missing_class_raises_value_error(self) -> None:
        records = [
            _make_record("fif", "fund-a", 1),
            _make_record("fif", "fund-b", 2),
        ]

        with self.assertRaises(ValueError):
            balance_documents.select_balanced(records, ["fif", "fidc"], target=1)

    def test_non_positive_target_raises_value_error(self) -> None:
        records = [
            _make_record("fif", "fund-a", 1),
            _make_record("fidc", "fund-b", 2),
        ]

        for bad_target in (0, -1):
            with self.subTest(target=bad_target):
                with self.assertRaises(ValueError):
                    balance_documents.select_balanced(records, ["fif", "fidc"], target=bad_target)

    def test_determinism_independent_of_input_order(self) -> None:
        records = [
            _make_record("fif", "fund-a", 1),
            _make_record("fif", "fund-a", 2),
            _make_record("fif", "fund-b", 3),
            _make_record("fidc", "fund-c", 4),
            _make_record("fidc", "fund-d", 5),
            _make_record("fidc", "fund-d", 6),
        ]
        reordered = [records[4], records[1], records[5], records[0], records[3], records[2]]

        first = balance_documents.select_balanced(records, ["fif", "fidc"], target=2)
        second = balance_documents.select_balanced(list(reversed(records)), ["fif", "fidc"], target=2)
        third = balance_documents.select_balanced(reordered, ["fif", "fidc"], target=2)

        self.assertEqual(first, second)
        self.assertEqual(first, third)

    def test_rotates_funds_before_repeating(self) -> None:
        records = [
            _make_record("fif", "fund-a", 1),
            _make_record("fif", "fund-a", 2),
            _make_record("fif", "fund-a", 3),
            _make_record("fif", "fund-a", 4),
            _make_record("fif", "fund-b", 5),
            _make_record("fif", "fund-c", 6),
            _make_record("fidc", "fund-d", 7),
            _make_record("fidc", "fund-e", 8),
            _make_record("fidc", "fund-f", 9),
            _make_record("fidc", "fund-g", 10),
        ]

        three = balance_documents.select_balanced(records, ["fif", "fidc"], target=3)
        fif_three_funds = {r["fund_id"] for r in three if r["category"] == "fif"}
        self.assertEqual(fif_three_funds, {"fund-a", "fund-b", "fund-c"})

        four = balance_documents.select_balanced(records, ["fif", "fidc"], target=4)
        fif_four = [r for r in four if r["category"] == "fif"]
        self.assertEqual(len(fif_four), 4)
        self.assertEqual({r["fund_id"] for r in fif_four}, {"fund-a", "fund-b", "fund-c"})
        self.assertEqual(len({r["sha256"] for r in fif_four}), 4)


class TestSelectExact(unittest.TestCase):
    @staticmethod
    def _bulk(categories, per_category, start=1):
        records = []
        number = start
        for category in categories:
            for index in range(per_category):
                records.append(_make_record(
                    category, "fund-%s-%d" % (category, index % 3), number,
                    sha_num=number))
                number += 1
        return records

    def test_seven_categories_1000_uses_floor_and_six_increments(self):
        categories = list(balance_documents.BR_CATEGORIES)
        records = self._bulk(categories, 200)

        selected = balance_documents.select_exact(records, categories, 1000)
        counts = Counter(row["category"] for row in selected)

        self.assertEqual(len(selected), 1000)
        self.assertEqual(len({row["sha256"] for row in selected}), 1000)
        self.assertEqual([counts[category] for category in categories],
                         [143] * 6 + [142])
        self.assertEqual(sorted(counts.values()), [142] + [143] * 6)

    def test_seven_categories_1001_is_identical_groups(self):
        categories = list(balance_documents.BR_CATEGORIES)
        records = self._bulk(categories, 200)

        selected = balance_documents.select_exact(records, categories, 1001)
        counts = Counter(row["category"] for row in selected)

        self.assertEqual(len(selected), 1001)
        self.assertEqual([counts[category] for category in categories],
                         [143] * 7)

    def test_eight_categories_1000_is_equal_groups(self):
        categories = list(balance_documents.US_CATEGORIES)
        records = self._bulk(categories, 200)

        selected = balance_documents.select_exact(records, categories, 1000)
        counts = Counter(row["category"] for row in selected)

        self.assertEqual(len(selected), 1000)
        self.assertEqual([counts[category] for category in categories],
                         [125] * 8)

    def test_exact_selection_is_deterministic(self):
        categories = list(balance_documents.US_CATEGORIES)
        records = self._bulk(categories, 60)

        first = balance_documents.select_exact(records, categories, 401)
        second = balance_documents.select_exact(list(reversed(records)), categories, 401)

        self.assertEqual(first, second)

    def test_exact_selection_rejects_shortage(self):
        categories = list(balance_documents.BR_CATEGORIES)
        records = self._bulk(categories, 5)

        with self.assertRaisesRegex(ValueError, "short by 35"):
            balance_documents.select_exact(records, categories, 70)

    def test_small_total_allows_empty_categories(self):
        records = [_make_record("a", "fund", 1)]
        self.assertEqual(balance_documents.select_exact(records, ["a", "b"], 1), records)
        with self.assertRaisesRegex(ValueError, "'b' has 0"):
            balance_documents.select_exact(records + [_make_record("a", "fund", 2)],
                                           ["a", "b"], 2)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _make_batch(root: Path, br_per_category: int = 1,
                us_per_category: int = 1, expanded: bool = False) -> None:
    br_categories = (balance_documents.EXPANDED_BR_CATEGORIES if expanded
                     else balance_documents.BR_CATEGORIES)
    us_categories = (balance_documents.EXPANDED_US_CATEGORIES if expanded
                     else balance_documents.US_CATEGORIES)
    br_classes, br_documents = [], []
    for category_index, category in enumerate(br_categories):
        for index in range(br_per_category):
            payload = ("BR/%s/%d" % (category, index)).encode("utf-8")
            sha = hashlib.sha256(payload).hexdigest()
            local = "objects/%s.pdf" % sha
            _write_bytes(root / "br-diverse" / local, payload)
            url = "https://br.example/%s" % sha
            filing = "BR-%d-%d" % (category_index, index)
            br_documents.append({
                "status": "downloaded", "sha256": sha, "local_path": local,
                "filing_id": filing, "official_url": url, "bytes": len(payload),
                "format": "pdf", "filed_on": "2026-01-01",
            })
            cnpj = "%014d" % (10000000000000 + category_index * 100 + index)
            br_classes.append({
                "stratum": category, "parent_cnpj": cnpj, "cnpj": cnpj,
                "document_sha256": [sha], "official_urls": [url],
                "filed_on": "2026-01-01", "manager": "manager-%d" % category_index,
            })
    _write_bytes(root / "br-diverse" / "manifest.json", json.dumps({
        "version": "test", "selected_classes": br_classes,
        "documents": br_documents, "query": {},
    }).encode("utf-8"))

    us_documents, register_rows = [], []
    for category_index, category in enumerate(us_categories):
        cik = "%010d" % (category_index + 1)
        register_rows.append(
            "<tr><td>%s</td><td>Fund %d</td><td>Interval</td><td>%s</td></tr>"
            % (cik, category_index, category))
        for index in range(us_per_category):
            payload = ("%%PDF-1.4\nUS/%s/%d" % (category, index)).encode("utf-8")
            sha = hashlib.sha256(payload).hexdigest()
            local = "objects/%s.pdf" % sha
            _write_bytes(root / "us" / "filings" / local, payload)
            us_documents.append({
                "status": "downloaded", "cik": cik, "sha256": sha,
                "local_path": local,
                "accessionNumber": "US-%d-%d" % (category_index, index),
                "official_url": "https://us.example/%s" % sha,
                "bytes": len(payload), "format": "pdf", "filed_on": "2026-01-01",
            })
    _write_bytes(root / "us" / "filings" / "manifest.json", json.dumps({
        "documents": us_documents,
    }).encode("utf-8"))
    _write_bytes(root / "sources" / "us-funds.html",
                 ("<table>%s</table>" % "".join(register_rows)).encode("utf-8"))


def _make_extra(root: Path, relative: str, categories, per_category: int,
                label: str, start: int = 10000) -> Path:
    records = []
    number = start
    for category in categories:
        for index in range(per_category):
            payload = ("%%PDF-1.4\nEXTRA/%s/%s/%d" % (label, category, index)).encode("utf-8")
            sha = hashlib.sha256(payload).hexdigest()
            local = (Path(relative).parent / "objects" / (sha + ".pdf")).as_posix()
            _write_bytes(root / local, payload)
            records.append({
                "category": category,
                "fund_id": "extra-%s-%d" % (label, number),
                "document_id": "%s-%06d" % (label, number),
                "sha256": sha,
                "local_path": local,
                "bytes": len(payload),
                "format": "pdf",
                "official_url": "https://extra.example/%s" % sha,
            })
            number += 1
    path = root / relative
    _write_bytes(path, json.dumps({"records": records}).encode("utf-8"))
    return path


def _tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file()}


class TestExactRelease(unittest.TestCase):
    def test_exact_eight_groups_with_multiple_supplements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "output"
            _make_batch(batch)
            first = _make_extra(batch, "supp-a/manifest.json",
                                balance_documents.US_CATEGORIES, 1, "a")
            second = _make_extra(batch, "supp-b/manifest.json",
                                 balance_documents.US_CATEGORIES, 1, "b", start=20000)

            manifest = balance_documents.build_release(
                batch, output, 120, us_extras=[first, second], us_total=24)

            self.assertEqual(manifest["mode"], "exact")
            self.assertEqual(manifest["exact_totals"], {"US": 24})
            self.assertEqual(manifest["totals"], {"US": 24})
            self.assertEqual(set(manifest["countries"]), {"US"})
            self.assertNotIn("BR", manifest["countries"])
            self.assertEqual(len(manifest["documents"]), 24)
            self.assertEqual(manifest["countries"]["US"]["counts"],
                             {category: 3 for category in balance_documents.US_CATEGORIES})
            self.assertEqual(manifest["category_quotas"]["US"],
                             {category: 3 for category in balance_documents.US_CATEGORIES})
            self.assertEqual(len(manifest["sources"]["US"]["extras"]), 2)

    def test_partial_br_exact_uses_only_seven_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "output"
            _make_batch(batch, br_per_category=2)

            manifest = balance_documents.build_release(
                batch, output, 120, br_total=14)

            self.assertEqual(manifest["exact_totals"], {"BR": 14})
            self.assertEqual(set(manifest["countries"]), {"BR"})
            self.assertEqual(manifest["countries"]["BR"]["counts"],
                             {category: 2 for category in balance_documents.BR_CATEGORIES})
            self.assertFalse((output / "US").exists())

    def test_shortage_leaves_previous_release_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "output"
            _make_batch(batch, br_per_category=2)

            legacy = balance_documents.build_release(batch, output, 1)
            self.assertNotIn("mode", legacy)
            before = _tree(output)

            with self.assertRaisesRegex(ValueError, "BR: .*short by"):
                balance_documents.build_release(batch, output, 120, br_total=1000)

            self.assertEqual(_tree(output), before)


class TestExpandedTaxonomy(unittest.TestCase):
    @staticmethod
    def _bulk(categories, per_category, start=1):
        records = []
        number = start
        for category in categories:
            for index in range(per_category):
                records.append(_make_record(
                    category, "fund-%s-%d" % (category, index % 3), number,
                    sha_num=number))
                number += 1
        return records

    def test_both_countries_1000_is_125_in_all_eight_groups(self):
        for categories in (balance_documents.EXPANDED_BR_CATEGORIES,
                           balance_documents.EXPANDED_US_CATEGORIES):
            with self.subTest(categories=categories):
                records = self._bulk(categories, 130)
                selected = balance_documents.select_exact(records, categories, 1000)
                counts = Counter(row["category"] for row in selected)
                self.assertEqual(len(categories), 8)
                self.assertEqual([counts[category] for category in categories],
                                 [125] * 8)
                self.assertEqual(len({row["sha256"] for row in selected}), 1000)
                self.assertEqual(len({row["document_id"] for row in selected}), 1000)

    def test_expanded_build_1000_each_and_manifest_edition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "output"
            _make_batch(batch, br_per_category=125, us_per_category=125,
                        expanded=True)
            manifest = balance_documents.build_release(
                batch, output, 1000, br_total=1000, us_total=1000,
                expanded_categories=True)
            self.assertEqual(manifest["exact_totals"], {"BR": 1000, "US": 1000})
            self.assertEqual(manifest["taxonomy_edition"],
                             balance_documents.TAXONOMY_EDITION_EXPANDED)
            self.assertTrue(manifest["taxonomy"]["expanded"])
            self.assertIn("ETF", manifest["categories"]["BR"])
            self.assertIn("Alternative Funds of Funds", manifest["categories"]["US"])
            self.assertNotIn("Fund of Hedge Funds", manifest["categories"]["US"])
            for country, categories in (
                    ("BR", balance_documents.EXPANDED_BR_CATEGORIES),
                    ("US", balance_documents.EXPANDED_US_CATEGORIES)):
                counts = manifest["countries"][country]["counts"]
                self.assertEqual(counts, {category: 125 for category in categories})
            self.assertEqual(len({row["document_id"] for row in manifest["documents"]}),
                             2000)
            self.assertNotIn(str(root), json.dumps(manifest))

    def test_etf_extra_is_ingested_with_class_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "output"
            _make_batch(batch, expanded=True)
            extra = root / "etf.json"
            payload = b"ETF official raw record"
            sha = hashlib.sha256(payload).hexdigest()
            _write_bytes(batch / "etf" / (sha + ".pdf"), payload)
            _write_bytes(extra, json.dumps({"records": [{
                "category": "ETF", "class_id": "12345678000199",
                "parent_cnpj": "12345678000199", "document_id": "ETF-1",
                "sha256": sha, "local_path": "etf/" + sha + ".pdf",
                "filed_on": "2026-01-02", "format": "pdf",
                "official_url": "https://cvm.example/etf",
            }]}).encode("utf-8"))
            manifest = balance_documents.build_release(
                batch, output, 120, br_extras=[extra], br_total=8,
                expanded_categories=True)
            etf = [row for row in manifest["documents"] if row["category"] == "ETF"]
            self.assertEqual(len(etf), 1)
            self.assertEqual(etf[0]["class_id"], "12345678000199")
            self.assertEqual(etf[0]["source"], "extra")

    def test_expanded_shortfall_names_missing_etf(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "batch"
            _make_batch(batch, br_per_category=2)
            with self.assertRaisesRegex(ValueError, "'ETF'.*has 0"):
                balance_documents.build_release(
                    batch, root / "out", br_total=14, expanded_categories=True)
            # The legacy seven-group edition still accepts the same batch.
            manifest = balance_documents.build_release(batch, root / "legacy", 1)
            self.assertEqual(manifest["categories"]["BR"],
                             list(balance_documents.BR_CATEGORIES))


class TestUsStrategyMap(unittest.TestCase):
    @staticmethod
    def _rule(cik="0000000001", category="Alternative Funds of Funds",
              start="2026-01-01", through=None):
        return {"cik": cik, "category": category, "from": start,
                "through": through, "proof_url": "https://sec.example/proof"}

    def test_reclassifies_once_before_deduplication(self):
        records = [
            _make_record("Multistrategy", "0000000001", 1, filing_date="2026-02-01"),
            _make_record("Alternative Funds of Funds", "0000000001", 1,
                         filing_date="2026-02-01"),
            _make_record("Alternative Funds of Funds", "0000000002", 2,
                         filing_date="2026-02-01"),
        ]
        mapping = {"version": 1, "rules": [
            self._rule(through="2026-02-01")]}
        mapped = balance_documents.apply_us_strategy_map(
            records, mapping, balance_documents.EXPANDED_US_CATEGORIES)
        self.assertEqual([row["category"] for row in mapped],
                         ["Alternative Funds of Funds"] * 3)
        self.assertEqual(len({row["document_id"] for row in mapped}), 2)
        twice = balance_documents.apply_us_strategy_map(
            mapped, mapping, balance_documents.EXPANDED_US_CATEGORIES)
        self.assertEqual(mapped, twice)

    def test_inclusive_bounds_and_historical_name_alias(self):
        records = [
            _make_record("Multistrategy", "0000000001", 1,
                         filing_date="2026-01-01"),
            _make_record("Multistrategy", "0000000001", 2,
                         filing_date="2026-01-31"),
            _make_record("Multistrategy", "0000000001", 3,
                         filing_date="2026-02-01"),
        ]
        mapping = {"rules": [self._rule(start="2026-01-01",
                                        through="2026-01-31")]}
        mapped = balance_documents.apply_us_strategy_map(
            records, mapping, balance_documents.EXPANDED_US_CATEGORIES)
        self.assertEqual([row["category"] for row in mapped],
                         ["Alternative Funds of Funds"] * 2 + ["Multistrategy"])
        historical = [_make_record("Fund of Hedge Funds", "0000000001", 4,
                                   filing_date="2026-02-01")]
        aliased = balance_documents.apply_us_strategy_map(
            historical, {"rules": []}, balance_documents.EXPANDED_US_CATEGORIES)
        self.assertEqual(aliased[0]["category"], "Alternative Funds of Funds")

    def test_invalid_and_contradictory_rules_are_rejected(self):
        bad_rules = [
            self._rule(cik="123"),
            self._rule(category="Unknown"),
            self._rule(start="2026-02-30"),
            dict(self._rule(), proof_url="http://sec.example/proof"),
            dict(self._rule(), through="2025-12-31"),
        ]
        for rule in bad_rules:
            with self.subTest(rule=rule):
                with self.assertRaises(ValueError):
                    balance_documents.validate_us_strategy_map(
                        {"rules": [rule]},
                        balance_documents.EXPANDED_US_CATEGORIES)
        overlap = {"rules": [
            self._rule(category="Credit", start="2026-01-01", through="2026-02-01"),
            self._rule(category="Equity", start="2026-02-01", through="2026-03-01"),
        ]}
        with self.assertRaisesRegex(ValueError, "contradictory overlapping"):
            balance_documents.validate_us_strategy_map(
                overlap, balance_documents.EXPANDED_US_CATEGORIES)

    def test_build_applies_map_to_extra_without_doubles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "output"
            _make_batch(batch, expanded=True)
            baseline_path = batch / "us/filings/manifest.json"
            baseline = json.loads(baseline_path.read_text())
            for document in baseline["documents"]:
                if document["cik"] == "0000000008":
                    document["filed_on"] = "2018-03-01"
            baseline_path.write_text(json.dumps(baseline))
            extra = _make_extra(batch, "supp/manifest.json",
                                ["Multistrategy"], 1, "map")
            extra_data = json.loads(extra.read_text(encoding="utf-8"))
            extra_data["records"][0]["fund_id"] = "0000000008"
            extra_data["records"][0]["filed_on"] = "2018-03-01"
            extra.write_text(json.dumps(extra_data), encoding="utf-8")
            mapping_path = root / "strategy-map.json"
            mapping_path.write_text(json.dumps({"version": 1, "rules": [{
                "cik": "0000000008", "category": "Alternative Funds of Funds",
                "from": "2018-01-01", "through": None,
                "proof_url": "https://sec.example/proof",
            }]}), encoding="utf-8")
            manifest = balance_documents.build_release(
                batch, output, 120, us_extras=[extra], us_total=8,
                expanded_categories=True, us_strategy_map=mapping_path)
            self.assertEqual(manifest["us_strategy_map"]["version"], 1)
            self.assertEqual(manifest["us_strategy_map"]["rule_count"], 1)
            self.assertNotIn(str(root), json.dumps(manifest))
            availability = manifest["availability"]["US"]
            self.assertEqual(availability["Alternative Funds of Funds"], 2)
            self.assertEqual(availability["Multistrategy"], 1)
            categories = Counter(row["category"] for row in manifest["documents"])
            self.assertEqual(categories["Alternative Funds of Funds"], 1)
            self.assertEqual(categories["Multistrategy"], 1)
            accessions = Counter(row["document_id"] for row in manifest["documents"])
            self.assertTrue(all(value == 1 for value in accessions.values()))
            mapped = [row for row in manifest["documents"] if row["fund_id"] == "0000000008"]
            self.assertTrue(mapped)
            self.assertTrue(all(row["register_category"] == "Alternative Funds of Funds" for row in mapped))
            self.assertTrue(any(row["filed_on"] == "2018-03-01" for row in mapped))
            publish_balanced.validate(output)

    def test_collector_and_selector_share_validation(self):
        actual = Path(__file__).with_name("us_interval_strategy_evidence.json")
        self.assertEqual(collect_us_topup.load_us_strategy_map(actual)["rules"],
                         balance_documents.load_us_strategy_map(actual)["rules"])
        base = self._rule(category="Credit", start="2010-01-01", through="2020-01-01")
        for data, valid in [
            ({"version": 2, "rules": [base, dict(base, **{"from": "2015-01-01"})]}, True),
            ({"version": 2, "rules": [base, dict(base, category="Equity", **{"from": "2020-01-01"})]}, False),
            ({"version": True, "rules": []}, False),
            ({"version": "2", "rules": []}, False),
            ([], False),
        ]:
            with self.subTest(data=data), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "map.json"
                path.write_text(json.dumps(data))
                for loader in (lambda: balance_documents.load_us_strategy_map(path),
                               lambda: collect_us_topup.load_us_strategy_map(path)):
                    if valid:
                        loader()
                    else:
                        with self.assertRaises((ValueError, collect_us_topup.TopupError)):
                            loader()


if __name__ == "__main__":
    unittest.main()
