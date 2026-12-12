# SPDX-License-Identifier: Apache-2.0
"""`param_check.compare` must fit the small CPU container: native-dtype comparison, one shard at a time."""
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[1] / "param_check.py").read_text(encoding="utf-8")
CODE = "\n".join(line.split("#", 1)[0] for line in SOURCE.splitlines())


def test_the_comparison_does_not_upcast_a_whole_tensor():
    assert "old.float()" not in CODE and "new.float()" not in CODE
    # a dtype difference casts only one side, and only then
    assert "if old.dtype == new.dtype:" in CODE
    assert "old.to(new.dtype)" in CODE and "new.to(old.dtype)" in CODE
    assert "torch.equal(old, new)" in CODE


def test_no_shard_handle_is_kept_across_the_comparison():
    assert "handles" not in CODE
    assert CODE.count("with safe_open(") == 2  # _index's key listing and the per-tensor read
