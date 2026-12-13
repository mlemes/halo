# SPDX-License-Identifier: Apache-2.0
"""SFT settings and checkpoint selection shared by the Modal and single-node commands."""

import copy
import json
import math
from pathlib import Path

import yaml

MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
TORCHRUN_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def derive_config(base: dict | str, overrides: dict) -> dict:
    """Return a deep copy of ``base`` (a mapping or a YAML path) with ``overrides`` applied."""
    if not isinstance(base, dict):
        base = yaml.safe_load(Path(base).read_text(encoding="utf-8"))
    merged = copy.deepcopy(base)
    merged.update(copy.deepcopy(overrides))
    return merged


def train_config(
    base: dict | str,
    prepared: Path | str,
    max_length: int,
    run_name: str,
    run_dir: Path | str,
    resume: str = "",
    *,
    audited: bool = False,
) -> dict:
    """The base recipe with the run's dataset, width, name and output dir; ``resume`` continues a checkpoint."""
    overrides = {
        "dataset": [str(prepared)],
        "model_revision": MODEL_REVISION,
        "max_length": max_length,
        "output_dir": str(run_dir),
        "run_name": run_name,
    }
    if audited:
        # About 29 packed updates. Save at each evaluation so the best weights are available.
        overrides.update(warmup_steps=3, eval_steps=8, save_steps=8, report_to="none")
    if resume:
        overrides["resume_from_checkpoint"] = resume
    return derive_config(base, overrides)


def read_trainer_state(checkpoint: Path) -> dict:
    """The checkpoint's ``trainer_state.json``: rotation keeps it only for a complete checkpoint."""
    path = Path(checkpoint) / "trainer_state.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing, so {checkpoint} is not a complete checkpoint")
    return json.loads(path.read_text(encoding="utf-8"))


def eval_loss_history(history: list | None) -> dict[int, float]:
    """``{step: eval_loss}`` from a ``trainer_state.json`` log history; a later entry for a step wins."""
    losses: dict[int, float] = {}
    for entry in history or []:
        if not isinstance(entry, dict) or "eval_loss" not in entry:
            continue
        try:
            value = float(entry["eval_loss"])
            step = int(entry["step"])
        except (KeyError, TypeError, ValueError):
            continue
        # NaN compares false with everything, so one could win min() by order; inf is no loss either.
        if math.isfinite(value):
            losses[step] = value
    return losses


def committed_checkpoints(run_dir: Path | str) -> list[tuple[int, Path, dict]]:
    """``(step, path, trainer_state)`` of each ``checkpoint-*`` whose ``trainer_state.json`` reads, newest first.

    A save interrupted by a kill leaves the newest directory without a state file; looking only at it would lose the
    run's progress and its evaluations, so the scan goes on to the next older one."""
    found = []
    for path in Path(run_dir).glob("checkpoint-*"):
        suffix = path.name.rsplit("-", 1)[-1]
        if not path.is_dir() or not suffix.isdigit():
            continue
        try:
            state = read_trainer_state(path)
        except (FileNotFoundError, ValueError):
            continue
        if isinstance(state, dict):
            found.append((int(suffix), path, state))
    return sorted(found, key=lambda item: item[0], reverse=True)


def select_best_checkpoint(run_dir: Path | str, ancestors: tuple | list = (), floor: int = 0) -> dict:
    """The lowest finite evaluation loss Halo logged, and the checkpoint that holds those weights.

    Selection happens here, after the run: Halo refuses ``load_best_model_at_end`` for a merged EP LoRA checkpoint
    (halo/trainers/construction/trainer_rules.py, halo/checkpoint/parallel/resume_weights.py), so the trainer keeps
    the last step and this reads ``eval_loss`` out of the newest complete ``trainer_state.json``. A NaN or infinite
    loss never wins; with no finite loss at all ``best_step`` is None and the caller must fail the run.

    A resumed attempt writes its own directory but carries the evaluation history of the attempt it continued, so the
    best step may be a checkpoint of an earlier attempt: ``ancestors`` is ``resume_chain``'s ``(directory, highest
    step)`` list, nearest first. The exact legacy source step, when present, also bounds the inherited evaluations.
    """
    run_dir = Path(run_dir)
    complete = committed_checkpoints(run_dir)
    if not complete:
        return {"best_step": None, "best_checkpoint": None, "reason": f"no complete checkpoint-* under {run_dir}"}
    last = complete[0][1]
    for _, highest, *exact in ancestors:
        if exact:
            floor = max(floor, min(highest, exact[0] - 1))
    losses = {
        step: loss for step, loss in eval_loss_history(complete[0][2].get("log_history")).items() if step > floor
    }
    if not losses:
        return {
            "best_step": None,
            "best_checkpoint": None,
            "reason": f"{last / 'trainer_state.json'} holds no finite eval_loss (was eval_strategy off, or every "
            "loss NaN?)",
        }
    best_step = min(losses, key=lambda step: (losses[step], step))
    saved = {step for step, _, _ in complete}
    best_path = run_dir / f"checkpoint-{best_step}"
    if best_step not in saved:
        for other, highest, *exact in ancestors:
            if exact and best_step != exact[0]:
                continue
            candidate = Path(other) / f"checkpoint-{best_step}"
            if best_step <= highest and any(path == candidate for _, path, _ in committed_checkpoints(other)):
                saved.add(best_step)
                best_path = candidate
                break
    result = {
        "best_step": best_step,
        "best_eval_loss": losses[best_step],
        "eval_loss_by_step": {str(step): loss for step, loss in sorted(losses.items())},
        "saved_steps": sorted(saved),
        "best_checkpoint": str(best_path) if best_step in saved else None,
    }
    if result["best_checkpoint"] is None:
        result["reason"] = (
            f"the best evaluation is step {best_step}, which has no saved checkpoint; raise save_total_limit or "
            "save at every eval step"
        )
    return result
