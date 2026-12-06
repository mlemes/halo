import argparse
import copy
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

if find_spec("pyarrow") is None:
    raise unittest.SkipTest("PyArrow is installed in the optional Markdown publisher environment")

import pyarrow as pa
import pyarrow.parquet as pq

import publish_markdown as publisher


class FakeHub:
    """Keep independent snapshots for the parent and created commit."""

    def __init__(self, scratch):
        self.head = "1" * 40
        self.commits = []
        self.reads = []
        self.scratch = scratch
        self.snapshots = {self.head: {"README.md": b"existing card", "fund-terms-review/pilot.json": b"pilot"}}
        for name in (*publisher.REG_FILES, publisher.REG_NOTICE):
            self.snapshots[self.head][publisher.REG_PREFIX + name] = (publisher.REG_LOCAL / name).read_bytes()

    def info(self, revision=None):
        revision = revision or self.head
        return SimpleNamespace(sha=revision, private=True,
                               siblings=[SimpleNamespace(rfilename=name) for name in self.snapshots[revision]])

    def download(self, revision, name):
        self.reads.append((revision, name))
        target = self.scratch / str(len(self.reads))
        target.write_bytes(self.snapshots[revision][name])
        return target

    def commit(self, head, changes):
        if head != self.head:
            raise RuntimeError("parent changed")
        self.commits.append((head, list(changes)))
        self.head = "2" * 40
        self.snapshots[self.head] = self.snapshots[head] | {name: path.read_bytes() for name, path in changes.items()}
        return self.head


class MarkdownReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.active = self.root / "active"
        filings = self.active / "filings"
        filings.mkdir(parents=True)
        self.package = self.root / "package"
        self.expected = copy.deepcopy(publisher.DEFAULT_COUNTS)
        self.status = {"schema": "incremental-filing-markdown-v1", "status": "incomplete",
                       "ready": 15, "incomplete": 1, "filings": []}
        self.qa = {"schema": "markdown-attrition-audit-v2", "triage_only": True, "records": [],
                   "counts": {"pass": 15, "waiting": 1, "read_errors": 0, "ready_audited": 15, "flagged": 0}}
        for country, info in self.expected.items():
            info["categories"] = dict.fromkeys(info["categories"], 1)
            info["ready"] = 7 if country == "BR" else 8
            documents = []
            for index, category in enumerate(info["categories"]):
                br = country == "BR"
                source_id = f"DOC_REGUL_{index}.pdf" if br else f"0001104659-25-{index:06}"
                sha = publisher.digest(f"synthetic-original-{country}-{index}".encode())
                key = f"{country}:{sha}"
                official = (f"https://web.cvm.gov.br/filings/{source_id}" if br
                            else f"https://www.sec.gov/Archives/{source_id}.htm")
                documents.append({
                    "country": country, "document_id": source_id, "filing_id": source_id, "sha256": sha,
                    "category": category, "format": "pdf" if br else "htm", "official_url": official,
                    "local_path": "/private/cache/source", "form": None if br else "N-2",
                })
                if br and index == 7:
                    self.status["filings"].append({"key": key, "status": "incomplete", "reason": "/private/cache/draft"})
                    continue
                if br and index == 0:
                    source_id = official
                raw = (f"<!-- {country} | {source_id} | {sha} -->\n\n"
                       + "Ações 🇧🇷 | Value\r\n| 1.234,56 | 00.00 |\r\n" * 4000 + "  ").encode()
                safe_id = source_id.replace("://", "_").replace("/", "_")
                markdown_name = f"{country.lower()}-{safe_id}-{sha[:12]}.md"
                (filings / markdown_name).write_bytes(raw)
                self.status["filings"].append({"key": key, "status": "ready", "source_id": source_id,
                                               "source_sha256": sha, "pages": [{"status": "ready"}],
                                               "markdown": f"filings/{markdown_name}", "markdown_sha256": publisher.digest(raw)})
                self.qa["records"].append({"source_id": source_id, "source_sha256": sha, "country": country,
                                           "status": "pass", "reasons": []})
            (self.root / f"{country}.json").write_bytes(publisher.json_bytes({"documents": documents}))
        self.args = argparse.Namespace(
            active=self.active, qa=self.root / "qa-report.json", qa_seal=self.root / "qa-report.status.sha256",
            expect_counts=self.root / "expected.json", br_manifest=self.root / "BR.json", us_manifest=self.root / "US.json",
        )
        self.args.expect_counts.write_bytes(publisher.json_bytes(self.expected))
        self.seal()

    def seal(self):
        raw, qa_raw = publisher.json_bytes(self.status), publisher.json_bytes(self.qa)
        self.args.expect_status_sha256 = publisher.digest(raw)
        self.args.expect_qa_sha256 = publisher.digest(qa_raw)
        (self.active / "status.json").write_bytes(raw)
        self.args.qa.write_bytes(qa_raw)
        self.args.qa_seal.write_text(f"{self.args.expect_status_sha256}  status.json\n")

    def test_lossless_deterministic_package(self):
        release = publisher.load_release(self.args)
        content_sha = publisher.pack(self.package, release)
        self.assertEqual(content_sha, publisher.verify(self.package, release))
        self.assertEqual(content_sha, publisher.pack(self.root / "repacked", release))
        inventory = (self.package / "inventory.jsonl").read_bytes()
        held = [row for line in inventory.splitlines() if (row := json.loads(line))["status"] == "held"]
        self.assertEqual(len(held), 1)
        self.assertIsNone(held[0]["markdown_name"])
        self.assertNotIn(b"/private/cache", inventory)
        for country, filename in publisher.PARTITIONS.items():
            rows = pq.read_table(self.package / filename).to_pylist()
            self.assertEqual(len(rows), self.expected[country]["ready"])
            for row in rows:
                raw = row["markdown"].encode()
                self.assertEqual(raw, (self.active / "filings" / row["markdown_name"]).read_bytes())
                self.assertEqual(publisher.digest(raw), row["markdown_sha256"])

    def test_retired_held_originals_stay_in_inventory_with_pointer(self):
        active = json.loads(self.args.br_manifest.read_bytes())["documents"]
        substitute = active[0]["sha256"]
        retired = {"documents": [{
            "country": "BR", "document_id": "DOC_REGUL_OLD.pdf", "sha256": publisher.digest(b"retired-original"),
            "category": "Cambial", "format": "pdf", "official_url": "https://web.cvm.gov.br/filings/DOC_REGUL_OLD.pdf",
            "substitute_sha256": substitute, "holds_evidence": "fund-terms-review/repairs/x/held-filings.jsonl"}]}
        self.args.retired = self.root / "retired.json"
        self.args.retired.write_bytes(publisher.json_bytes(retired))
        release = publisher.load_release(self.args)
        publisher.pack(self.package, release)
        rows = [json.loads(line) for line in (self.package / "inventory.jsonl").read_bytes().splitlines()]
        old = [r for r in rows if r["status"] == "retired_held"]
        self.assertEqual(len(old), 1)
        self.assertEqual(old[0]["substitute_source_sha256"], substitute)
        self.assertIsNone(old[0]["markdown_name"])
        retired["documents"][0]["substitute_sha256"] = "0" * 64
        self.args.retired.write_bytes(publisher.json_bytes(retired))
        with self.assertRaisesRegex(ValueError, "retired"):
            publisher.load_release(self.args)

    def test_refuses_stale_status_bad_seal_wrong_counts_and_wrong_qa_mapping(self):
        self.args.expect_status_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "approved hash"):
            publisher.load_release(self.args)
        self.seal()
        self.args.qa_seal.write_text(f"{'0' * 64}  status.json\n")
        with self.assertRaisesRegex(ValueError, "QA seal"):
            publisher.load_release(self.args)
        self.seal()
        approved_counts, self.args.expect_counts = self.args.expect_counts, None
        with self.assertRaisesRegex(ValueError, "category counts"):
            publisher.load_release(self.args)
        self.args.expect_counts = approved_counts
        self.qa["records"][0]["source_id"] = "unrelated"
        self.seal()
        with self.assertRaisesRegex(ValueError, "QA coverage"):
            publisher.load_release(self.args)

    def test_verify_refuses_parquet_content_even_with_recomputed_manifest(self):
        release = publisher.load_release(self.args)
        publisher.pack(self.package, release)
        path = self.package / publisher.PARTITIONS["US"]
        rows = pq.read_table(path).to_pylist()
        rows[0]["markdown"] += "modified"
        pq.write_table(pa.Table.from_pylist(rows, schema=publisher.ARROW_SCHEMA), path)
        (self.package / "manifest.json").write_bytes(publisher.manifest(self.package, release))
        with self.assertRaisesRegex(ValueError, "row differs"):
            publisher.verify(self.package, release)

    def test_rejects_unsealed_file_and_wrong_header_even_with_matching_file_hash(self):
        item = self.status["filings"][0]
        path = self.active / item["markdown"]
        raw = path.read_bytes().replace(b"<!-- BR", b"<!-- US", 1)
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "Markdown contents or hash"):
            publisher.pack(self.package, publisher.load_release(self.args))
        item["markdown_sha256"] = publisher.digest(raw)
        self.seal()
        with self.assertRaisesRegex(ValueError, "Markdown contents or hash"):
            publisher.pack(self.package, publisher.load_release(self.args))
        self.assertFalse(self.package.exists())

    def test_atomic_pinned_publish_and_noop_retry(self):
        release = publisher.load_release(self.args)
        publisher.pack(self.package, release)
        hub = FakeHub(self.root)
        before = hub.head
        first = publisher.publish(hub, self.package, release)
        self.assertEqual(hub.commits, [(before, [f"{publisher.PREFIX}/{first['manifest_sha256']}/{name}"
                                                 for name in publisher.FILES])])
        self.assertTrue(first["private"])
        self.assertEqual(first["revision"], hub.head)
        self.assertTrue(all(f"/resolve/{hub.head}/" in url for url in first["download"].values()))
        self.assertTrue(all((hub.head, name) in hub.reads for name in hub.commits[0][1]))
        self.assertEqual(first["regulatory"]["files"]["routing/train.jsonl"]["rows"], 355)
        self.assertEqual(first["regulatory"]["files"]["amendments/review.jsonl"]["status"], "verified")
        second = publisher.publish(hub, self.package, release)
        self.assertEqual(second["revision"], first["revision"])
        self.assertEqual(len(hub.commits), 1)
        self.assertEqual(hub.snapshots[hub.head]["README.md"], b"existing card")
        self.assertEqual(hub.snapshots[hub.head]["fund-terms-review/pilot.json"], b"pilot")

    def test_opt_in_routing_restore_never_adds_amendment_drafts(self):
        release = publisher.load_release(self.args)
        publisher.pack(self.package, release)
        hub = FakeHub(self.root)
        for name in ("routing/dev.jsonl", publisher.REG_NOTICE, "amendments/review.jsonl"):
            del hub.snapshots[hub.head][publisher.REG_PREFIX + name]
        result = publisher.publish(hub, self.package, release, restore_routing=True)
        restored = {name for name in hub.commits[0][1] if name.startswith(publisher.REG_PREFIX)}
        self.assertEqual(restored, {"regulatory-alerts/routing/dev.jsonl", "regulatory-alerts/BBRC-NOTICE.txt"})
        self.assertEqual(result["regulatory"]["files"]["routing/dev.jsonl"]["status"], "verified")
        self.assertEqual(result["regulatory"]["files"]["amendments/review.jsonl"]["status"], "missing")

    def test_refuses_active_pointer_changed_before_push(self):
        original = self.active
        self.args.active = self.root / "active-pointer"
        self.args.active.symlink_to(original)
        release = publisher.load_release(self.args)
        publisher.pack(self.package, release)
        self.args.active.unlink()
        self.args.active.symlink_to(self.root)
        hub = FakeHub(self.root)
        with self.assertRaisesRegex(ValueError, "sealed inputs changed"):
            publisher.publish(hub, self.package, release)
        self.assertEqual(hub.commits, [])

    def test_hub_metadata_requires_private_exact_revision(self):
        hub = publisher.Hub.__new__(publisher.Hub)
        revision = "1" * 40
        dataset_info = Mock(side_effect=[
            SimpleNamespace(private=False, sha=revision),
            SimpleNamespace(private=True, sha="2" * 40),
            SimpleNamespace(private=True, sha=revision),
        ])
        hub.api = SimpleNamespace(dataset_info=dataset_info)
        with self.assertRaisesRegex(ValueError, "private pinned"):
            hub.info()
        with self.assertRaisesRegex(ValueError, "private pinned"):
            hub.info(revision)
        self.assertEqual(hub.info(revision).sha, revision)
        dataset_info.assert_called_with(publisher.REPO, revision=revision, token=True)

    def test_pinned_readback_refuses_different_bytes(self):
        release = publisher.load_release(self.args)
        publisher.pack(self.package, release)
        hub = FakeHub(self.root)
        original_commit = hub.commit

        def corrupted_commit(parent, changes):
            revision = original_commit(parent, changes)
            destination = next(name for name in changes if name.endswith(".parquet"))
            hub.snapshots[revision][destination] += b"corruption"
            return revision

        hub.commit = corrupted_commit
        with self.assertRaisesRegex(ValueError, "pinned Fund Terms file hash or size differs"):
            publisher.publish(hub, self.package, release)


if __name__ == "__main__":
    unittest.main()
