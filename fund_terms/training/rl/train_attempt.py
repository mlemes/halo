# SPDX-License-Identifier: Apache-2.0
"""Bookkeeping of one train attempt: a verified report is required, every attempt writes into its own fresh directory,
and ``generation.json`` is written only once the arm guard has passed and names the checkpoint that attempt produced.

Halo aborts a run whose ``output_dir`` is not empty (``halo/entrypoints/run_setup.py``, ``_validate_output_dir``), so
``generation.json`` sits in the attempt directory *beside* Halo's ``output_dir`` (``<attempt>/out``), never inside it."""

import json
import time
import uuid
from pathlib import Path


def require_verified(report: dict) -> None:
    """A production train needs a report from a verified merge (release SHA256SUMS, rollout manifest, export digest).
    The local smoke merges with ``--allow-unverified`` and never reaches the Modal train step."""
    if report.get("verified") is not True:
        raise SystemExit(
            f"the groups report says verified={report.get('verified')!r}: a production train needs a merge run "
            "without --allow-unverified (release SHA256SUMS, rollout manifest, export digest)"
        )


def new_attempt_dir(run_dir) -> Path:
    """A fresh, empty directory under ``run_dir`` for one attempt; a retry never lands in an earlier attempt's tree."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    attempt = run_dir / f"attempt-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:6]}"
    attempt.mkdir()
    return attempt


OUTPUT_SUBDIR = "out"


def output_dir(attempt: Path) -> Path:
    """The ``output_dir`` Halo trains into: a child of the attempt directory that Halo creates itself, so it is empty
    (absent) when torchrun starts while ``generation.json`` lives next to it."""
    return Path(attempt) / OUTPUT_SUBDIR


def write_generation(attempt: Path, *, generation: str, groups: str, export_digest: str) -> None:
    """Record which generation this attempt trains on, beside (not inside) Halo's output_dir. Call it after the arm guard has passed."""
    record = {"generation": generation, "groups": groups, "export_digest": export_digest, "attempt": attempt.name}
    (attempt / "generation.json").write_text(json.dumps(record) + "\n", encoding="utf-8")


def bind_checkpoint(attempt: Path, checkpoint) -> None:
    """Add the checkpoint this attempt produced to its ``generation.json``; a checkpoint outside the attempt is refused."""
    checkpoint = Path(checkpoint).resolve()
    attempt = attempt.resolve()
    if attempt not in checkpoint.parents:
        raise SystemExit(f"checkpoint {checkpoint} is outside this attempt's directory {attempt}")
    path = attempt / "generation.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["checkpoint"] = checkpoint.relative_to(attempt).as_posix()
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
