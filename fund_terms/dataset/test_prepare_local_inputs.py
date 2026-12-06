import hashlib
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balance_documents
import prepare_local_inputs
import publish_balanced


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _make_us_batch(root: Path, register_categories=None) -> None:
    categories = register_categories or balance_documents.EXPANDED_US_CATEGORIES
    rows = []
    for index, category in enumerate(categories, 1):
        rows.append("<tr><td>%s</td><td>Fund %d</td><td>Interval</td><td>%s</td></tr>"
                    % ("%010d" % index, index, category))
    _write_bytes(root / "us" / "filings" / "manifest.json",
                 json.dumps({"documents": []}).encode("utf-8"))
    _write_bytes(root / "sources" / "us-funds.html",
                 ("<table>%s</table>" % "".join(rows)).encode("utf-8"))


def _add_extra(root: Path, relative: str, records) -> Path:
    path = root / relative
    rows = []
    for index, record in enumerate(records):
        payload = record.pop("payload", ("payload-%d" % index).encode("utf-8"))
        sha = hashlib.sha256(payload).hexdigest()
        local = (path.parent / "objects" / (sha + ".pdf")).relative_to(root).as_posix()
        _write_bytes(root / local, payload)
        row = {
            "category": record["category"],
            "fund_id": record.get("fund_id", "fund-%d" % index),
            "document_id": record.get("document_id", "doc-%d" % index),
            "sha256": sha,
            "local_path": local,
            "bytes": len(payload),
            "format": "pdf",
            "official_url": "https://sec.example/%s" % sha,
            "filed_on": record.get("filed_on", "2026-01-01"),
        }
        row.update({key: value for key, value in record.items() if key != "payload"})
        rows.append(row)
    _write_bytes(path, json.dumps({"records": rows}).encode("utf-8"))
    return path


def _bulk_records(counts):
    records = []
    for category, count in counts.items():
        for index in range(count):
            records.append({
                "category": category,
                "fund_id": "fund-%s-%d" % (category, index % 4),
                "document_id": "%s-%04d" % (category, index),
                "filed_on": "2026-01-01",
            })
    return records


class TestWorkingSelection(unittest.TestCase):
    def test_per_category_cap_does_not_let_other_shrink_the_rest(self):
        categories = balance_documents.EXPANDED_US_CATEGORIES
        records = []
        for category in categories:
            count = 4 if category == "Other" else 6
            records.extend({"category": category,
                            "fund_id": "fund-%s" % category,
                            "document_id": "%s-%d" % (category, index),
                            "sha256": "%064x" % (len(records) + 1)}
                           for index in range(count))

        selected, prepared, quotas, ambiguous = (
            prepare_local_inputs.select_working_inputs(records, categories,
                                                       target=4))

        self.assertEqual(quotas["Other"], 4)
        self.assertEqual([quotas[category] for category in categories],
                         [4] * len(categories))
        self.assertEqual(len(selected), 4 * len(categories))
        self.assertEqual(ambiguous, set())

    def test_short_category_contributes_only_available_originals(self):
        categories = balance_documents.EXPANDED_US_CATEGORIES
        records = []
        for category in categories:
            count = 2 if category == "Other" else 5
            records.extend({"category": category,
                            "fund_id": "fund-%s" % category,
                            "document_id": "%s-%d" % (category, index),
                            "sha256": "%064x" % (len(records) + 1)}
                           for index in range(count))

        selected, _, quotas, _ = prepare_local_inputs.select_working_inputs(
            records, categories, target=4)
        self.assertEqual(quotas["Other"], 2)
        self.assertEqual(len(selected), (len(categories) - 1) * 4 + 2)

    def test_conflicts_are_excluded_before_selection(self):
        shared_sha = "%064x" % 99
        records = [
            {"category": "Credit", "fund_id": "a", "document_id": "a-1",
             "sha256": shared_sha},
            {"category": "Equity", "fund_id": "b", "document_id": "b-1",
             "sha256": shared_sha},
            {"category": "Credit", "fund_id": "c", "document_id": "same",
             "sha256": "%064x" % 100},
            {"category": "Equity", "fund_id": "d", "document_id": "same",
             "sha256": "%064x" % 101},
        ]
        selected, prepared, quotas, ambiguous = (
            prepare_local_inputs.select_working_inputs(
                records, ["Credit", "Equity"], target=1))
        self.assertEqual(selected, [])
        self.assertEqual(quotas, {"Credit": 0, "Equity": 0})
        self.assertIn(shared_sha, ambiguous)


class TestPrepareLocalInputs(unittest.TestCase):
    def test_stages_928_hardlinked_working_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "local-input"
            _make_us_batch(batch)
            counts = {category: 125
                      for category in balance_documents.EXPANDED_US_CATEGORIES}
            counts["Other"] = 53
            extra = _add_extra(batch, "working/extra/manifest.json",
                               _bulk_records(counts))

            manifest = prepare_local_inputs.prepare_local_inputs(
                batch, output, us_extras=[extra])

            self.assertEqual(manifest["schema"], "balanced-document-release")
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["mode"], "working-provisional")
            self.assertFalse(manifest["release_eligible"])
            self.assertEqual(manifest["target"], 125)
            self.assertEqual(manifest["target_per_category"], 125)
            self.assertEqual(manifest["full_target"], 1000)
            self.assertEqual(manifest["totals"], {"US": 928})
            self.assertEqual(manifest["remaining"]["US"]["Other"], 72)
            self.assertEqual(manifest["remaining_total"], 72)
            self.assertEqual(len(manifest["documents"]), 928)
            self.assertEqual(
                Counter(row["category"] for row in manifest["documents"]),
                counts)
            self.assertEqual(
                len({row["sha256"] for row in manifest["documents"]}), 928)
            self.assertEqual(
                len({row["document_id"] for row in manifest["documents"]}), 928)
            self.assertEqual(
                len({row["output_path"] for row in manifest["documents"]}), 928)
            for document in manifest["documents"]:
                source = batch / document["local_path"]
                staged = output / document["output_path"]
                self.assertTrue(staged.is_file())
                self.assertEqual(staged.stat().st_ino, source.stat().st_ino)
                self.assertEqual(staged.stat().st_dev, source.stat().st_dev)
                self.assertEqual(
                    hashlib.sha256(staged.read_bytes()).hexdigest(),
                    document["sha256"])
                self.assertEqual(staged.stat().st_size, document["bytes"])

            with self.assertRaises(ValueError):
                publish_balanced.validate(output)

    def test_strategy_map_reassigns_before_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "local-input"
            _make_us_batch(batch)
            extra = _add_extra(batch, "working/extra/manifest.json", [
                {"category": "Multistrategy", "fund_id": "0000000008",
                 "document_id": "mapped", "filed_on": "2026-01-01"},
                {"category": "Alternative Funds of Funds",
                 "fund_id": "0000000009", "document_id": "already-alt",
                 "filed_on": "2026-01-01"},
            ])
            strategy_map = root / "strategy-map.json"
            strategy_map.write_text(json.dumps({"version": 1, "rules": [{
                "cik": "0000000008",
                "category": "Alternative Funds of Funds",
                "from": "2026-01-01", "through": None,
                "proof_url": "https://sec.example/proof",
            }]}), encoding="utf-8")

            manifest = prepare_local_inputs.prepare_local_inputs(
                batch, output, target=2, us_extras=[extra],
                us_strategy_map=strategy_map)

            self.assertEqual(manifest["counts"]["US"][
                "Alternative Funds of Funds"], 2)
            self.assertEqual(manifest["counts"]["US"]["Multistrategy"], 0)
            self.assertEqual(manifest["us_strategy_map"]["rule_count"], 1)
            self.assertTrue(all(row["category"] ==
                                "Alternative Funds of Funds"
                                for row in manifest["documents"]))

    def test_sha_mismatch_fails_without_leaving_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "local-input"
            _make_us_batch(batch)
            extra = _add_extra(batch, "working/extra/manifest.json", [
                {"category": "Credit", "fund_id": "a",
                 "document_id": "credit-1", "payload": b"original"},
            ])
            data = json.loads(extra.read_text(encoding="utf-8"))
            source = batch / data["records"][0]["local_path"]
            source.write_bytes(b"tampered")

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                prepare_local_inputs.prepare_local_inputs(
                    batch, output, target=1, us_extras=[extra])
            self.assertFalse(output.exists())

    def test_identical_rerun_is_retained_and_different_output_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch, output = root / "batch", root / "local-input"
            _make_us_batch(batch)
            extra = _add_extra(batch, "working/extra/manifest.json", [
                {"category": "Credit", "fund_id": "a",
                 "document_id": "credit-1"}])

            first = prepare_local_inputs.prepare_local_inputs(
                batch, output, target=1, us_extras=[extra])
            second = prepare_local_inputs.prepare_local_inputs(
                batch, output, target=1, us_extras=[extra])
            self.assertEqual(first, second)

            with self.assertRaisesRegex(ValueError, "different or incomplete"):
                prepare_local_inputs.prepare_local_inputs(
                    batch, output, target=2, us_extras=[extra])


if __name__ == "__main__":
    unittest.main()
