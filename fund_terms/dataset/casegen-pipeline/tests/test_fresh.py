# Offline tests for casegen.fresh. Assumed API: check(only, hist, assembled=False), main(argv); ValueError on mismatch.
import json
import os
import tempfile
import unittest
from pathlib import Path

from casegen import common, fresh

OLD, OLD2, NEW, NEW2 = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)


def wj(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))


class FreshTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.env = {"CASEGEN_INPUTS": str(self.d / "in"), "CASEGEN_OUT": str(self.d / "out")}
        os.environ.update(self.env)
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in self.env])
        self.only, self.hist = self.d / "only.txt", self.d / "hist.txt"
        self.only.write_text(f"{NEW}\n{NEW2}\n")
        self.hist.write_text(f"{OLD}\n{OLD2}\n")
        ids = (OLD, OLD2, NEW, NEW2)
        self.filings = [{"source_sha256": s} for s in ids]
        self.meta = {s: {"fund_id": "f" + s[:2], "filed_on": "2026-06-05"} for s in ids}
        self.splits = [
            {"source_sha256": OLD, "split": "train", "family_id": "F1", "template_group": "T1"},
            {"source_sha256": NEW, "split": "test_oot", "family_id": "F2", "template_group": "T2"},
            {"source_sha256": NEW2, "split": "test_oot", "family_id": "F3", "template_group": "T3"},
        ]  # OLD2 legitimately excluded (oversized)
        self.cases = [
            {"id": "c1", "source_sha256": NEW, "fund_family_id": "F2"},
            {"id": "c2", "source_sha256": NEW2, "fund_family_id": "F3"},
        ]
        self.write()

    def write(self):
        wj(self.d / "in/release/filings.jsonl", self.filings)
        (self.d / "in/release/filing-meta.json").write_text(json.dumps(self.meta))
        wj(common.out_dir() / "splits.jsonl", self.splits)
        wj(common.out_dir() / "dataset/test.jsonl", self.cases)

    def bad(self, assembled=False):
        self.write()
        with self.assertRaises(ValueError):
            fresh.check(self.only, self.hist, assembled=assembled)

    def test_valid_passes_including_assembled(self):
        fresh.check(self.only, self.hist)
        fresh.check(self.only, self.hist, assembled=True)
        self.assertEqual(fresh.main(["--only", str(self.only), "--historical", str(self.hist), "--assembled"]), 0)

    def test_bad_id_files(self):
        for text in ("", "\n", NEW + "\n" + NEW + "\n", NEW.upper() + "\n", "abc\n", OLD + "\n"):
            self.only.write_text(text)
            self.bad()
        self.only.write_text(f"{NEW}\n{NEW2}\n")
        self.hist.write_text("")
        self.bad()

    def test_unlisted_new_filing_rejected(self):
        self.filings.append({"source_sha256": "e" * 64})
        self.meta["e" * 64] = {"fund_id": "fe", "filed_on": "2026-06-06"}
        self.bad()

    def test_missing_or_duplicate_filing_rejected(self):
        self.filings.append({"source_sha256": NEW})
        self.bad()
        self.filings = self.filings[:-2]
        self.bad()

    def test_invalid_metadata_rejected(self):
        del self.meta[NEW]
        self.bad()
        self.meta[NEW] = {"fund_id": "", "filed_on": "2026-06-05"}
        self.bad()

    def test_fresh_split_rows(self):
        row = self.splits.pop(1)
        self.bad()  # missing
        self.splits.insert(1, dict(row, split="train"))
        self.bad()
        self.splits[1] = row
        self.splits.append(dict(row))
        self.bad()  # duplicate row

    def test_invalid_family_or_template(self):
        for key in ("family_id", "template_group"):
            for value in ("", None):
                self.splits[1][key] = value
                self.bad()
            self.splits[1][key] = "ok"

    def test_missing_historical_key_is_an_integrity_error(self):
        del self.splits[0]["template_group"]
        self.bad()

    def test_shared_family_or_template_with_old_rows_rejected(self):
        self.splits[1]["family_id"] = "F1"
        self.bad()
        self.splits[1].update(family_id="F2", template_group="T1")
        self.bad()

    def test_assembled_failures(self):
        c1, c2 = self.cases
        for cases in (
            [],
            [c1],
            [c1, c2, dict(c1, id="c3", source_sha256=OLD)],
            [c1, c2, dict(c1)],
            [c1, dict(c2, fund_family_id="F9")],
        ):
            self.cases = cases
            self.bad(assembled=True)


if __name__ == "__main__":
    unittest.main()
