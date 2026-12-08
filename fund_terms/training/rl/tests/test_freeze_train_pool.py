"""The pre-RL audit may exclude train cases only on their reference reward."""

import json
import sys

import freeze_train_pool as freeze
import pytest


def test_release_hash_and_order_are_reproducible(tmp_path, monkeypatch, clean_case, missing_case, conflict_case):
    invalid = {**conflict_case, "id": "bad-span", "messages": [dict(m) for m in conflict_case["messages"]]}
    invalid["messages"][0]["content"] = "This document lacks the cited text."
    src = tmp_path / "train.jsonl"
    src.write_text("".join(json.dumps(c) + "\n" for c in [invalid, conflict_case, missing_case, clean_case]))
    out = tmp_path / "pool.txt"
    monkeypatch.setattr(sys, "argv", ["freeze_train_pool.py", str(src), str(out)])
    with pytest.raises(SystemExit):
        freeze.main()
    assert not out.exists()
    monkeypatch.setattr(freeze, "TRAIN_SHA256", freeze.file_sha256(src))
    freeze.main()
    assert out.read_text().splitlines() == [clean_case["id"], conflict_case["id"], missing_case["id"]]


def test_held_out_split_is_rejected(clean_case):
    with pytest.raises(ValueError, match="unexpected split"):
        freeze.inspect_case(json.dumps({**clean_case, "split": "test_oot"}))
