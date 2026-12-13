# SPDX-License-Identifier: Apache-2.0
"""Checks specific to the targeted 96-prompt, eight-completion V6 run."""

import json
import math
import os
import re
import signal
import subprocess
from contextlib import suppress
from pathlib import Path

import audited_preflight
import audited_rl
from audited_wc import digest

RECIPE = "v6-targeted-1"
RELEASE = Path(__file__).with_name("config") / "targeted_release.json"
SEEDS = tuple(range(42, 50))
UPDATES = 96 * len(SEEDS) // 64


def configs(checkpoint, data_dir, run_dir):
    specs = audited_preflight.configs(checkpoint, data_dir, run_dir, 96)
    for spec in specs:
        spec.update(save_steps=UPDATES, logging_steps=1, logging_nan_inf_filter=False)
    return specs


def effect(control, treatment, correct, answers, *, direct=False):
    """Return whether advantages changed and a distinct correct pair moved by at least 0.25."""
    from halo.trainers.grpo.objective.advantages import compute_group_advantages  # noqa: PLC0415

    if not all(len(group) == len(SEEDS) for group in (control, treatment, correct, answers)):
        raise ValueError("expected eight aligned answers")
    for a, b in zip(control, treatment, strict=True):
        if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in (a, b)):
            raise ValueError("invalid task or policy reward")
        if b not in (a, max(0.0, a - 0.20)):
            raise ValueError("policy changed the reward outside its single deduction")
    left, right = (compute_group_advantages(values, "z_norm", 1.0) for values in (control, treatment))
    if not all(math.isfinite(v) for v in [*left, *right]):
        raise ValueError("non-finite advantage")
    changed = any(abs(a - b) > 1e-8 for a, b in zip(left, right, strict=True))
    if direct:
        # Compare a penalized answer to a spared one. Rescaling alone cannot qualify.
        valid = {i: json.loads(answers[i]) for i, ok in enumerate(correct) if ok}
        shift = [b - a for a, b in zip(left, right, strict=True)]
        return changed, any(
            control[i] == treatment[i]
            and control[j] > treatment[j]
            and valid[i] != valid[j]
            and shift[i] - shift[j] >= 0.25
            for i in valid
            for j in valid
        )
    pair = audited_preflight.contrast(left, right, correct)
    return changed, bool(pair and answers[pair[0]] != answers[pair[1]])


def authorization(report):
    """Bind review to immutable paired files, configuration, weights and measured sampler."""
    return {
        "generation": report["generation"],
        "sampler_sha256": report["sampler_sha256"],
        "config_sha256": digest(configs("checkpoint", "data", "runs")),
        "export_digest": report["export_digest"],
        "rollouts_sha256": report["rollouts_sha256"],
    }


def launch_specs(report, data_dir, generation, pilot, checkpoint, run_dir):
    import build_groups  # noqa: PLC0415

    if pilot or not generation or generation != report["generation"] or report.get("recipe") != RECIPE:
        raise SystemExit("targeted training requires the exact full paired generation")
    build_groups._check_content(Path(data_dir), generation)
    if not RELEASE.is_file() or authorization(report) != json.loads(RELEASE.read_text()):
        raise SystemExit("targeted release or training configuration differs from review")
    if (
        report["kept"] != 96
        or report["group_size"] != 8
        or report["seeds"] != list(SEEDS)
        or report["train_sha256"] != audited_rl.TRAIN_SHA256
        or report["pool_sha256"] != audited_rl.POOL_SHA256
        or report["verified"] is not True
        or not report["sampler_sha256"]
    ):
        raise SystemExit("targeted dataset differs from the audited training release")
    if any(report["contrasts"][country] < 16 for country in ("BR", "US")):
        raise SystemExit("fewer than 16 distinct policy contrasts per country")
    return dict(zip(("a", "b"), configs(checkpoint, data_dir, run_dir), strict=True))


def unstable(line):
    return bool(
        re.search(
            r"""(?i)\b(?:[\w/.-]*(?:loss|kl|pg_objective|logps|grad_norm|learning_rate)(?:_[a-z]+)*)["']?\s*[:=]\s*["']?[+-]?(?:nan|inf(?:inity)?)\b""",
            line,
        )
    )


def monitored_train(command, *, cwd, env):
    """Run actual optimizer steps once. Stop torchrun and its workers on non-finite logged metrics."""
    with subprocess.Popen(
        command,
        cwd=cwd,
        env={**os.environ, **env, "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    ) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="", flush=True)  # noqa: T201
                if unstable(line):
                    raise RuntimeError("non-finite training metric")
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
