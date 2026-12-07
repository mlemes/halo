# SPDX-License-Identifier: Apache-2.0
"""RELOAD_CHECK accepts an unsharded export (one model.safetensors, no index), as a small model saves it. Found in the
local tiny-model smoke run; release-size exports stay sharded and keep their index check."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

modal_app = pytest.importorskip("modal_app")


def _write_safetensors(path: Path, names: list[str]) -> None:
    header = {name: {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]} for i, name in enumerate(names)}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * (2 * len(names)))


def _run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", modal_app.RELOAD_CHECK, str(root)], capture_output=True, text=True)


def test_single_unsharded_file_passes(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))
    _write_safetensors(tmp_path / "model.safetensors", ["a.weight", "b.weight"])
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1])["tensors"] == 2


def test_no_weights_at_all_fails(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "missing" in (result.stderr + result.stdout)


def test_a_shard_cut_short_after_its_header_fails(tmp_path):
    """The header of a truncated shard is intact; only the payload size against the tensors' offsets shows it."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))
    _write_safetensors(tmp_path / "model.safetensors", ["a.weight", "b.weight"])
    full = (tmp_path / "model.safetensors").read_bytes()
    (tmp_path / "model.safetensors").write_bytes(full[:-2])
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "payload" in (result.stderr + result.stdout)
    (tmp_path / "model.safetensors").write_bytes(full + b"\0\0")  # trailing bytes no tensor owns
    assert _run(tmp_path).returncode != 0


def test_a_tensor_whose_dtype_and_shape_disagree_with_its_offsets_fails(tmp_path):
    """Offsets tile the payload, but a [4] BF16 tensor needs 8 bytes and its span is 2: only safe_open sees it."""
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))
    header = {"a.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 2]}}
    raw = json.dumps(header).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")
    result = _run(tmp_path)
    assert result.returncode != 0
