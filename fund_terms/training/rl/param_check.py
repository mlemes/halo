# SPDX-License-Identifier: Apache-2.0
"""Compare two safetensors checkpoints tensor by tensor: which keys differ, which are missing, which changed shape."""

import json
from pathlib import Path


def _files(directory) -> list[Path]:
    return sorted(Path(directory).glob("*.safetensors"))


def _index(directory) -> dict[str, Path]:
    """Tensor name -> the shard holding it."""
    index: dict[str, Path] = {}
    from safetensors import safe_open

    for shard in _files(directory):
        with safe_open(str(shard), framework="pt") as handle:
            for key in handle.keys():
                index[key] = shard
    return index


def compare(base, trained, *, select=None) -> dict:
    """Report on the tensors of ``base`` (restricted to keys where ``select(key)`` is true) against ``trained``.

    ``missing``: in base, absent from trained. ``shape_mismatch``: same key, other shape or dtype family.
    ``nonfinite``: keys of trained with a NaN or inf. ``changed``/``unchanged``: counts over comparable keys."""
    import torch
    from safetensors import safe_open

    base_index, trained_index = _index(base), _index(trained)
    keys = [key for key in sorted(base_index) if select is None or select(key)]
    report = {"checked": len(keys), "changed": 0, "unchanged": 0, "missing": [], "shape_mismatch": [], "nonfinite": []}
    handles: dict[Path, object] = {}

    def tensor(index, key):
        shard = index[key]
        if shard not in handles:
            handles[shard] = safe_open(str(shard), framework="pt")
        return handles[shard].get_tensor(key)

    for key in keys:
        if key not in trained_index:
            report["missing"].append(key)
            continue
        old, new = tensor(base_index, key), tensor(trained_index, key)
        if old.shape != new.shape:
            report["shape_mismatch"].append(key)
            continue
        if new.is_floating_point() and not bool(torch.isfinite(new).all()):
            report["nonfinite"].append(key)
        if torch.equal(old.float(), new.float()):
            report["unchanged"] += 1
        else:
            report["changed"] += 1
    report["extra"] = len([key for key in trained_index if key not in base_index and (select is None or select(key))])
    return report


def require_change(base, trained, *, select=None, label: str = "parameters") -> dict:
    """``SystemExit`` unless every selected base tensor is present with its shape and finite, and at least one differs."""
    report = compare(base, trained, select=select)
    problems = []
    if report["checked"] == 0:
        problems.append("no tensor matched the check")
    if report["missing"]:
        problems.append(f"{len(report['missing'])} missing, e.g. {report['missing'][:3]}")
    if report["shape_mismatch"]:
        problems.append(f"{len(report['shape_mismatch'])} changed shape, e.g. {report['shape_mismatch'][:3]}")
    if report["nonfinite"]:
        problems.append(f"{len(report['nonfinite'])} not finite, e.g. {report['nonfinite'][:3]}")
    if not report["changed"]:
        problems.append("no tensor differs from the base: the step did not change the weights")
    if problems:
        raise SystemExit(f"{label}: {'; '.join(problems)}")
    return report


def latest_checkpoint(output_dir) -> Path | None:
    """The newest ``checkpoint-*`` directory under ``output_dir`` that holds safetensors, else ``output_dir`` itself."""
    root = Path(output_dir)
    candidates = [path for path in root.glob("checkpoint-*") if path.is_dir() and _files(path)]
    if candidates:
        return max(candidates, key=lambda path: int(path.name.rsplit("-", 1)[-1]) if path.name.rsplit("-", 1)[-1].isdigit() else -1)
    return root if _files(root) else None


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
