# SPDX-License-Identifier: Apache-2.0
"""Compare two safetensors checkpoints tensor by tensor: which keys differ, which are missing, which changed shape."""

import json
from pathlib import Path


INDEX_FILE = "model.safetensors.index.json"
WEIGHTS_FILE = "model.safetensors"


def _files(directory) -> list[Path]:
    """The shards of a checkpoint as Halo reads it (``halo/checkpoint/reading.py``): the files the index's
    ``weight_map`` names, else a single ``model.safetensors``; any other ``*.safetensors`` is not part of it. An
    index naming a shard the directory lacks is refused."""
    root = Path(directory)
    if (root / INDEX_FILE).is_file():
        names = sorted(set((json.loads((root / INDEX_FILE).read_text(encoding="utf-8")).get("weight_map") or {}).values()))
        for name in names:
            if not (root / name).is_file():
                raise FileNotFoundError(f"{root / INDEX_FILE} names {name}, which {root} does not contain")
        return [root / name for name in names]
    return [root / WEIGHTS_FILE] if (root / WEIGHTS_FILE).is_file() else []


def _has_weights(directory) -> bool:
    root = Path(directory)
    return (root / INDEX_FILE).is_file() or (root / WEIGHTS_FILE).is_file()


def _index(directory) -> dict[str, Path]:
    """Tensor name -> the shard holding it, from the index's ``weight_map`` when there is one (no shard opened
    to list keys), else from the single weights file."""
    root = Path(directory)
    index: dict[str, Path] = {}
    if (root / INDEX_FILE).is_file():
        weight_map = json.loads((root / INDEX_FILE).read_text(encoding="utf-8")).get("weight_map") or {}
        _files(root)  # refuses a missing shard
        return {key: root / name for key, name in weight_map.items()}
    from safetensors import safe_open

    for shard in _files(root):
        with safe_open(str(shard), framework="pt") as handle:
            for key in handle.keys():
                index[key] = shard
    return index


class _ShardReader:
    """Keep at most one open safetensors shard handle at a time, switching only when the shard path changes."""

    def __init__(self, safe_open_fn):
        self._safe_open = safe_open_fn
        self._path: Path | None = None
        self._ctx = None
        self._handle = None

    def get_tensor(self, path: Path, key: str):
        if path != self._path:
            self.close()
            ctx = self._safe_open(str(path), framework="pt")
            self._handle = ctx.__enter__()
            self._ctx = ctx
            self._path = path
        return self._handle.get_tensor(key)

    def close(self) -> None:
        if self._ctx is not None:
            ctx = self._ctx
            self._ctx = None
            self._handle = None
            self._path = None
            ctx.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def compare(base, trained, *, select=None) -> dict:
    """Report on the tensors of ``base`` (restricted to keys where ``select(key)`` is true) against ``trained``.

    ``missing``: in base, absent from trained. ``shape_mismatch``: same key, another shape. ``nonfinite``: keys of
    trained with a NaN or inf. ``changed``/``unchanged``: counts over comparable keys.

    Keys are grouped by ``(base_shard, trained_shard)`` and at most one shard handle per side stays open at a time,
    so sharded checkpoints are read with minimal FUSE opens without pinning every shard in memory. Same-dtype tensors
    are compared directly with ``torch.equal`` (no ``.float()`` copy); mismatched dtypes are promoted via
    ``torch.result_type`` so equal-width mismatches (such as ``fp16`` vs ``bf16``) never lose precision or overflow."""
    import torch
    from safetensors import safe_open

    base_index, trained_index = _index(base), _index(trained)
    keys = [key for key in sorted(base_index) if select is None or select(key)]
    report = {"checked": len(keys), "changed": 0, "unchanged": 0, "missing": [], "shape_mismatch": [], "nonfinite": []}

    present = []
    for key in keys:
        if key not in trained_index:
            report["missing"].append(key)
        else:
            present.append(key)
    present.sort(key=lambda key: (str(base_index[key]), str(trained_index[key]), key))

    with _ShardReader(safe_open) as base_reader, _ShardReader(safe_open) as trained_reader:
        for key in present:
            old = base_reader.get_tensor(base_index[key], key)
            new = trained_reader.get_tensor(trained_index[key], key)
            if old.shape != new.shape:
                report["shape_mismatch"].append(key)
                continue
            if new.is_floating_point() and not bool(torch.isfinite(new).all()):
                report["nonfinite"].append(key)
            if old.dtype == new.dtype:
                same = torch.equal(old, new)
            else:
                try:
                    common = torch.result_type(old, new)
                except RuntimeError:  # float8 dtypes have no promotion rule; float32 holds every float8 value exactly
                    common = torch.float32
                same = torch.equal(old.to(common), new.to(common))
            if same:
                report["unchanged"] += 1
            else:
                report["changed"] += 1

    report["shape_mismatch"].sort()
    report["nonfinite"].sort()
    report["extra"] = len([key for key in trained_index if key not in base_index and (select is None or select(key))])
    return report


def _validate_report(report: dict, *, require_changed: bool, label: str) -> dict:
    problems = []
    if report["checked"] == 0:
        problems.append("no tensor matched the check")
    if report["missing"]:
        problems.append(f"{len(report['missing'])} missing, e.g. {report['missing'][:3]}")
    if report["shape_mismatch"]:
        problems.append(f"{len(report['shape_mismatch'])} changed shape, e.g. {report['shape_mismatch'][:3]}")
    if report["nonfinite"]:
        problems.append(f"{len(report['nonfinite'])} not finite, e.g. {report['nonfinite'][:3]}")
    if require_changed and not report["changed"]:
        problems.append("no tensor differs from the base: the step did not change the weights")
    if problems:
        raise SystemExit(f"{label}: {'; '.join(problems)}")
    return report


def require_finite(base, trained, *, select=None, label: str = "parameters") -> dict:
    """``SystemExit`` unless every selected base tensor is present with its shape and finite."""
    return _validate_report(compare(base, trained, select=select), require_changed=False, label=label)


def require_change(base, trained, *, select=None, label: str = "parameters") -> dict:
    """``SystemExit`` unless every selected base tensor is present with its shape and finite, and at least one differs."""
    return _validate_report(compare(base, trained, select=select), require_changed=True, label=label)


def latest_checkpoint(output_dir) -> Path | None:
    """The newest ``checkpoint-*`` directory under ``output_dir`` that holds safetensors, else ``output_dir`` itself."""
    root = Path(output_dir)
    candidates = [path for path in root.glob("checkpoint-*") if path.is_dir() and _has_weights(path)]
    if candidates:
        return max(candidates, key=lambda path: int(path.name.rsplit("-", 1)[-1]) if path.name.rsplit("-", 1)[-1].isdigit() else -1)
    return root if _has_weights(root) else None


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("trained")
    parser.add_argument("--contains", help="only keys containing this text (e.g. experts)")
    args = parser.parse_args(argv)
    select = (lambda key: args.contains in key) if args.contains else None
    print(json.dumps(require_change(args.base, args.trained, select=select)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
