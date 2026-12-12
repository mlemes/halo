# SPDX-License-Identifier: Apache-2.0
"""`param_check.compare` must fit the small CPU container: native-dtype comparison, promoted dtype mismatches via
`torch.result_type`, and keys grouped by shard with at most one open handle per side."""
import json
import math
import sys
import types
from pathlib import Path

import pytest

RL_DIR = Path(__file__).resolve().parents[1]
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import param_check  # noqa: E402

SOURCE = (RL_DIR / "param_check.py").read_text(encoding="utf-8")
CODE = "\n".join(line.split("#", 1)[0] for line in SOURCE.splitlines())


def test_the_comparison_does_not_upcast_a_whole_tensor():
    assert "old.float()" not in CODE and "new.float()" not in CODE
    assert "if old.dtype == new.dtype:" in CODE
    assert "torch.equal(old, new)" in CODE
    assert "torch.result_type(old, new)" in CODE
    assert "old.to(common)" in CODE and "new.to(common)" in CODE


def test_no_unbounded_handles_dict_is_kept_across_the_comparison():
    assert "handles" not in CODE
    assert "_ShardReader" in CODE


class _FakeTensor:
    def __init__(self, values, dtype="bfloat16"):
        self.values = tuple(values)
        self.dtype = dtype
        self.shape = (len(self.values),)
        self.to_calls = []

    def is_floating_point(self):
        return self.dtype in ("float16", "bfloat16", "float32")

    def to(self, dtype):
        self.to_calls.append(dtype)
        if dtype == self.dtype:
            return self
        return _FakeTensor(self.values, dtype=dtype)

    def all(self):
        return all(self.values)


def _install_fake_torch_and_safetensors(monkeypatch, shard_data):
    """Install lightweight pure-Python torch + safetensors stubs that track open handles and dtype promotions."""
    torch_mod = types.ModuleType("torch")

    def result_type(a, b):
        if a.dtype == b.dtype:
            return a.dtype
        # fp16 + bf16 promotes to fp32 (no lossy fp16<->bf16 cast)
        return "float32"

    def equal(a, b):
        assert a.dtype == b.dtype, f"equal called on mismatched dtypes {a.dtype} vs {b.dtype}"
        return a.shape == b.shape and a.values == b.values

    def isfinite(t):
        return _FakeTensor([math.isfinite(v) for v in t.values], dtype="bool")

    torch_mod.result_type = result_type
    torch_mod.equal = equal
    torch_mod.isfinite = isfinite

    stats = {"opens": [], "open_now": 0, "max_open": 0}

    class _Handle:
        def __init__(self, path):
            self._path = str(path)
            self._closed = False

        def keys(self):
            return list(shard_data[self._path].keys())

        def get_tensor(self, key):
            assert not self._closed
            return shard_data[self._path][key]

        def __enter__(self):
            stats["opens"].append(self._path)
            stats["open_now"] += 1
            stats["max_open"] = max(stats["max_open"], stats["open_now"])
            return self

        def __exit__(self, *exc):
            self._closed = True
            stats["open_now"] -= 1

    st_mod = types.ModuleType("safetensors")
    st_mod.safe_open = lambda path, framework="pt": _Handle(path)

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "safetensors", st_mod)
    return stats


def _write_sharded(root: Path, shards: dict[str, dict[str, _FakeTensor]], store: dict):
    root.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for shard_name, tensors in shards.items():
        shard_path = root / shard_name
        shard_path.write_bytes(b"fake")
        store[str(shard_path)] = tensors
        for key in tensors:
            weight_map[key] = shard_name
    (root / param_check.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def test_compare_promotes_mismatched_dtypes_and_caches_one_handle_per_shard(tmp_path, monkeypatch):
    store = {}
    base_dir = tmp_path / "base"
    trained_dir = tmp_path / "trained"
    # Deliberately interleave alphabetical keys across 2 shards to verify shard grouping!
    _write_sharded(
        base_dir,
        {
            "shard-1.safetensors": {
                "a_same": _FakeTensor([1.0, 2.0], "bfloat16"),
                "c_fp16_diff": _FakeTensor([1.001, 2.0], "float16"),
                "e_bf16_large": _FakeTensor([70000.0], "bfloat16"),
            },
            "shard-2.safetensors": {
                "b_same": _FakeTensor([3.0], "bfloat16"),
                "d_same_mismatch": _FakeTensor([4.0], "float16"),
                "f_missing": _FakeTensor([5.0], "bfloat16"),
            },
        },
        store,
    )
    _write_sharded(
        trained_dir,
        {
            "shard-1.safetensors": {
                "a_same": _FakeTensor([1.0, 2.0], "bfloat16"),
                "c_fp16_diff": _FakeTensor([1.0, 2.0], "bfloat16"),
                "e_bf16_large": _FakeTensor([70000.0], "float16"),
            },
            "shard-2.safetensors": {
                "b_same": _FakeTensor([3.0], "bfloat16"),
                "d_same_mismatch": _FakeTensor([4.0], "bfloat16"),
            },
        },
        store,
    )
    stats = _install_fake_torch_and_safetensors(monkeypatch, store)
    rep = param_check.compare(base_dir, trained_dir)
    assert rep["checked"] == 6
    assert rep["missing"] == ["f_missing"]
    assert rep["changed"] == 1  # c_fp16_diff: 1.001 (fp16) vs 1.0 (bf16) promoted to fp32 -> detected!
    assert rep["unchanged"] == 4  # a_same, b_same, d_same_mismatch, e_bf16_large
    assert rep["nonfinite"] == []
    # Only 1 open per shard per side: 2 base shards + 2 trained shards = 4 opens (NOT 10!)
    assert len(stats["opens"]) == 4
    assert stats["max_open"] <= 2
    assert stats["open_now"] == 0
    # Same-dtype tensor never called .to()
    assert store[str(base_dir / "shard-1.safetensors")]["a_same"].to_calls == []
    assert store[str(base_dir / "shard-1.safetensors")]["c_fp16_diff"].to_calls == ["float32"]


def test_require_finite_allows_unchanged_but_rejects_nonfinite(tmp_path, monkeypatch):
    store = {}
    base_dir = tmp_path / "base"
    same_dir = tmp_path / "same"
    nan_dir = tmp_path / "nan"
    _write_sharded(base_dir, {"s1.safetensors": {"w": _FakeTensor([1.0], "bfloat16")}}, store)
    _write_sharded(same_dir, {"s1.safetensors": {"w": _FakeTensor([1.0], "bfloat16")}}, store)
    _write_sharded(nan_dir, {"s1.safetensors": {"w": _FakeTensor([float("nan")], "bfloat16")}}, store)
    _install_fake_torch_and_safetensors(monkeypatch, store)

    rep = param_check.require_finite(base_dir, same_dir)
    assert rep["changed"] == 0 and rep["unchanged"] == 1
    with pytest.raises(SystemExit, match="did not change"):
        param_check.require_change(base_dir, same_dir)
    with pytest.raises(SystemExit, match="not finite"):
        param_check.require_finite(base_dir, nan_dir)
