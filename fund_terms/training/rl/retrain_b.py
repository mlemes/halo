# SPDX-License-Identifier: Apache-2.0
"""Reproduce the V6 offline-GRPO arm B on one eight-GPU node, without Modal.

The run starts from the pinned SFT export and the pinned 96 x 8 measured generation and uses the reviewed targeted
configuration::

    python3 fund_terms/training/rl/retrain_b.py --out DIR --dry-run
    python3 fund_terms/training/rl/retrain_b.py --out DIR --prepare-only
    python3 fund_terms/training/rl/retrain_b.py --out DIR

By default both inputs are fetched with ``snapshot_download`` at their pinned revisions (public, no token). Pass
``--model-dir`` and ``--data-dir`` to use existing directories instead, which is the offline path. ``--dry-run``
prints the pins, generation, command and output paths without writing or downloading anything. ``--prepare-only``
verifies the real inputs and writes ``<out>/config.yaml`` (plus the attempt's ``generation.json``) without starting a
GPU. A normal run then starts Halo's GRPO entry point with ``torchrun --nproc_per_node=8`` and stops on a non-finite
logged metric, as the Modal launcher does.

The guards are the ones the recorded run used: ``targeted_guard.launch_specs`` (content-derived generation, the
reviewed config digest, export digest, rollout and sampler pins, 96 groups of 8, at least 16 contrasts per country),
``train_attempt.require_verified``, ``arm_guard`` with the save plan, and ``collect_rollouts.check_export`` against
the full SFT export digest. ``--out`` must be a new directory outside the checkout.
"""

import argparse
import json
import shlex
import sys
from pathlib import Path

import yaml

sys.dont_write_bytecode = True
import arm_guard  # noqa: E402
import targeted_guard  # noqa: E402
import train_attempt  # noqa: E402
from audited_wc import digest  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ARM = "b"
GPUS = 8
SEED = 42
UPDATES = 12
SAVE_TOTAL_LIMIT = 2
# Same value as fund_terms/training/sft/recipe.py TORCHRUN_ENV and fund_terms/training/rl/modal_app.py TORCHRUN_ENV.
TORCHRUN_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

MODEL_REPO = "mlemes/ft-nemotron-sft-v6"
MODEL_REVISION = "27560260780bf961b216a5d77dfd0e6d53f9961b"
MODEL_FILES = (
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    *(f"model-{n:05d}-of-00013.safetensors" for n in range(1, 14)),
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
DATA_REPO = "gambitech/ft-nemotron-v6-measured-rl-public"
DATA_REVISION = "8ccd14050e9c23e176ddc813403f5bfaf7685d70"
DATA_FILES = ("arm_a.jsonl", "arm_b.jsonl", "report.json")
GENERATION = "e4073dce280ce56b518c"
EXPORT_DIGEST = "72d07e7e632d6417d57f4734e4999291b133b0c82cd32e3b04f41a9b2a61715e"
IGNORED_HUB_FILES = (".gitattributes", "README.md", "LICENSE", "NOTICE")


def _release() -> dict:
    """The reviewed launch pins, cross-checked against this run's constants and the current config generator."""
    release = json.loads(targeted_guard.RELEASE.read_text(encoding="utf-8"))
    expected = {
        "generation": GENERATION,
        "export_digest": EXPORT_DIGEST,
        "config_sha256": digest(targeted_guard.configs("checkpoint", "data", "runs")),
    }
    for key, value in expected.items():
        if release.get(key) != value:
            raise SystemExit(f"targeted release {key} is {release.get(key)!r}, not the pinned {value!r}")
    return release


def _snapshot(repo_id: str, revision: str, repo_type: str, files: tuple[str, ...]) -> Path:
    """Download exactly the pinned files; no token is needed or sent."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    root = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=revision,
        allow_patterns=list(files),
        token=False,
    )
    return Path(root)


def _resolve_model(args) -> Path:
    """The SFT export, from an explicit directory or the pinned public snapshot."""
    if args.model_dir:
        model_dir = Path(args.model_dir).expanduser().resolve()
        if not model_dir.is_dir():
            raise SystemExit(f"--model-dir {model_dir} is not a directory")
        return model_dir
    return _snapshot(MODEL_REPO, MODEL_REVISION, "model", MODEL_FILES)


def _resolve_data(args) -> Path:
    """The generation directory, from an explicit directory or the pinned public snapshot."""
    if args.data_dir:
        data_dir = Path(args.data_dir).expanduser().resolve()
        if not data_dir.is_dir():
            raise SystemExit(f"--data-dir {data_dir} is not a directory")
        return data_dir
    return _snapshot(DATA_REPO, DATA_REVISION, "dataset", DATA_FILES)


def _check_out(out: Path) -> None:
    """A write mode needs a fresh output root outside the checkout."""
    root = ROOT.resolve()
    target = out.resolve()
    if target == root or root in target.parents:
        raise SystemExit(f"--out {target} is inside the repository {root}; write to a directory outside the checkout")
    if target.exists() or out.is_symlink():
        raise SystemExit(f"--out {target} already exists; use a fresh directory")


def _visible_files(root: Path) -> set[str]:
    """The export's own files, without Hub metadata and the model card."""
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and ".cache" not in path.relative_to(root).parts
        and path.relative_to(root).as_posix() not in IGNORED_HUB_FILES
    }


def _check_model(model_dir: Path) -> None:
    """Require exactly the pinned export files, then the recorded full-export digest."""
    if not model_dir.is_dir():
        raise SystemExit(f"model directory {model_dir} is missing")
    seen = _visible_files(model_dir)
    if seen != set(MODEL_FILES):
        missing = sorted(set(MODEL_FILES) - seen)
        extra = sorted(seen - set(MODEL_FILES))
        raise SystemExit(f"{model_dir} is not the pinned SFT export: missing {missing}, extra {extra}")
    from collect_rollouts import check_export  # noqa: PLC0415

    if any((model_dir / name).exists() for name in IGNORED_HUB_FILES):
        # check_export hashes every file in the directory; stage only the pinned files so hub metadata cannot change
        # the digest. Symlinks keep the 60 GB export in place.
        import tempfile  # noqa: PLC0415

        with tempfile.TemporaryDirectory(prefix="retrain-b-export-") as staged:
            for name in MODEL_FILES:
                (Path(staged) / name).symlink_to(model_dir / name)
            check_export(EXPORT_DIGEST, staged)
    else:
        check_export(EXPORT_DIGEST, model_dir)


def _guard_arm(report: dict, spec: dict) -> None:
    """The cheap report/cap/arm-guard/save-plan checks the CPU export step runs before it hashes the export."""
    lengths = report.get("lengths") or {}
    if lengths.get("cap") != spec["max_prompt_length"]:
        raise SystemExit(
            f"max_prompt_length {spec['max_prompt_length']} was not the cap the groups were counted against "
            f"({lengths.get('cap')}); rerun the score step"
        )
    if lengths.get("completion_cap") != spec["max_completion_length"]:
        raise SystemExit(
            f"max_completion_length {spec['max_completion_length']} was not the cap the groups were counted against "
            f"({lengths.get('completion_cap')}); rerun the score step"
        )
    drop_degenerate = bool(spec.get("drop_degenerate_groups", False))
    batch_size = spec.get("per_device_train_batch_size", 1)
    arm_guard.check_arm_can_learn(
        report,
        ARM,
        test_size=spec.get("test_size"),
        dp=GPUS,
        batch_size=batch_size,
        drop_degenerate_groups=drop_degenerate,
    )
    steps = arm_guard.optimizer_steps(
        report.get("kept", 0),
        report.get("group_size", 0),
        dp=GPUS,
        batch_size=batch_size,
        gradient_accumulation_steps=spec.get("gradient_accumulation_steps", 1),
        unequal=report.get("unequal_reward_groups", {}).get(f"arm_{ARM}", 0),
        drop_degenerate_groups=drop_degenerate,
        test_size=spec.get("test_size"),
    )
    save_steps = 0 if spec.get("save_strategy") == "no" else int(spec.get("save_steps") or 0)
    plan = arm_guard.save_plan(steps, save_steps, spec.get("save_total_limit"))
    if steps <= 0 or not plan["kept"] or plan["kept"][-1] != steps:
        raise SystemExit(
            f"arm {ARM}: final step {steps} is not saved (save_steps={save_steps}, "
            f"save_total_limit={spec.get('save_total_limit')}, plan={plan})"
        )
    if plan["rotated_out"]:
        raise SystemExit(
            f"arm {ARM}: save_total_limit={spec.get('save_total_limit')} would rotate out planned saves "
            f"{plan['rotated_out']} over {steps} steps (save_steps={save_steps})"
        )


def _validate_data(data_dir: Path, run_dir: Path) -> tuple[dict, dict]:
    """Check the local generation completely before any model download, and return it with the reviewed configs."""
    for name in DATA_FILES:
        if not (data_dir / name).is_file():
            raise SystemExit(f"data directory {data_dir} has no {name}")
    report = json.loads((data_dir / "report.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise SystemExit(f"{data_dir / 'report.json'} is not a JSON object")
    if report.get("export_digest") != EXPORT_DIGEST:
        raise SystemExit("generation export_digest differs from the pinned supervised checkpoint")
    train_attempt.require_verified(report)
    # The placeholder checkpoint only fills model_name_or_path; launch_specs' release digest is path-independent.
    specs = targeted_guard.launch_specs(report, data_dir, GENERATION, False, "checkpoint", run_dir)
    return report, specs


def _arm_config(report: dict, specs: dict, model_dir: Path) -> dict:
    """Arm B's reviewed config against the actual export, after the export's own file-set and digest checks."""
    if "v2-export" in str(model_dir).lower():
        raise SystemExit(f"{model_dir} is a V2 export; targeted training needs the new audited SFT export")
    spec = specs[ARM]
    spec["model_name_or_path"] = str(model_dir)
    if spec.get("seed") != SEED:
        raise SystemExit(f"arm {ARM} seed is {spec.get('seed')!r}, not the recorded {SEED}")
    if spec.get("save_steps") != UPDATES:
        raise SystemExit(f"arm {ARM} save_steps is {spec.get('save_steps')!r}, not the recorded {UPDATES}")
    if spec.get("save_total_limit") != SAVE_TOTAL_LIMIT:
        raise SystemExit(
            f"arm {ARM} save_total_limit is {spec.get('save_total_limit')!r}, not the recorded {SAVE_TOTAL_LIMIT}"
        )
    if spec.get("report_to") != "none":
        raise SystemExit(f"arm {ARM} report_to is {spec.get('report_to')!r}; logging must be off")
    _guard_arm(report, spec)
    _check_model(model_dir)
    return spec


def _stage(out: Path, data_dir: Path, report: dict, spec: dict) -> tuple[Path, Path, Path]:
    """Create the fresh output root, the attempt record and the config the run reads."""
    out.mkdir(parents=True, exist_ok=False)
    attempt = train_attempt.new_attempt_dir(out / "runs" / "grpo-arm-b")
    spec["dataset"] = [str(data_dir / f"arm_{ARM}.jsonl")]
    spec["run_name"] = "grpo-arm-b"
    spec["output_dir"] = output_dir = str(train_attempt.output_dir(attempt))
    config = out / "config.yaml"
    config.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    train_attempt.write_generation(
        attempt,
        generation=GENERATION,
        groups=str(data_dir),
        export_digest=report["export_digest"],
    )
    return attempt, config, Path(output_dir)


def _command(config: Path) -> list[str]:
    """The recorded single-node launch: eight ranks, Halo's offline GRPO entry point, one config."""
    return [
        "torchrun",
        f"--nproc_per_node={GPUS}",
        "scripts/training/grpo/offline.py",
        str(config),
    ]


def _plan(args, out: Path, release: dict) -> None:
    """Print the offline plan; nothing is written or downloaded."""
    model = str(Path(args.model_dir).expanduser().resolve()) if args.model_dir else f"{MODEL_REPO}@{MODEL_REVISION}"
    data = str(Path(args.data_dir).expanduser().resolve()) if args.data_dir else f"{DATA_REPO}@{DATA_REVISION}"
    config = out / "config.yaml"
    output = out / "runs" / "grpo-arm-b" / "attempt-<UTC>-<id>" / "out"
    lines = [
        "retrain_b: offline GRPO arm B (dry run: no writes, no downloads, no GPU)",
        f"gpus: {GPUS}",
        f"model: {model}",
        f"data: {data}",
        f"generation: {release['generation']}",
        f"recipe: {targeted_guard.RECIPE}",
        f"export_digest: {release['export_digest']}",
        f"config_sha256: {release['config_sha256']}",
        f"sampler_sha256: {release['sampler_sha256']}",
        f"rollouts_sha256: {release['rollouts_sha256']}",
        f"seed: {SEED}",
        "report_to: none",
        f"save_steps: {UPDATES}",
        f"torchrun_env: {shlex.join(f'{key}={value}' for key, value in TORCHRUN_ENV.items())}",
        f"command: {shlex.join(_command(config))}",
        f"config: {config}",
        f"output_dir: {output}",
        f"generation_json: {output.parent / 'generation.json'}",
    ]
    for line in lines:
        print(line, flush=True)  # noqa: T201


def main(argv: list[str] | None = None) -> int:
    """Parse the mode, check the write root early, then plan, prepare or train."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for config, attempt record and run",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="print the offline plan; no writes or downloads",
    )
    mode.add_argument(
        "--prepare-only",
        action="store_true",
        help="verify inputs and write config.yaml; no GPU",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="existing SFT export instead of the pinned download",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="existing generation directory instead of the pinned download",
    )
    args = parser.parse_args(argv)
    out = args.out.expanduser()
    if out.is_symlink():
        raise SystemExit("--out cannot be a symbolic link")
    out = out.resolve()
    release = _release()
    if args.dry_run:
        _plan(args, out, release)
        return 0
    _check_out(out)
    run_dir = out / "runs" / "grpo-arm-b"
    data_dir = _resolve_data(args)
    report, specs = _validate_data(data_dir, run_dir)
    model_dir = _resolve_model(args)
    spec = _arm_config(report, specs, model_dir)
    attempt, config, output_dir = _stage(out, data_dir, report, spec)
    print(f"arm {ARM}: generation {GENERATION}", flush=True)  # noqa: T201
    print(f"config: {config}", flush=True)  # noqa: T201
    print(f"attempt: {attempt}", flush=True)  # noqa: T201
    print(shlex.join(_command(config)), flush=True)  # noqa: T201
    if args.prepare_only:
        print(f"output_dir: {output_dir}", flush=True)  # noqa: T201
        return 0
    targeted_guard.monitored_train(_command(config), cwd=ROOT, env=TORCHRUN_ENV)
    from param_check import latest_checkpoint, require_change  # noqa: PLC0415

    checkpoint = latest_checkpoint(output_dir)
    if checkpoint is None:
        raise SystemExit(f"no safetensors checkpoint under {output_dir}: the run saved no weights")
    require_change(model_dir, checkpoint, label="V6 RL B")
    train_attempt.bind_checkpoint(attempt, checkpoint)
    print(  # noqa: T201
        json.dumps(
            {
                "attempt": str(attempt),
                "output_dir": str(output_dir),
                "checkpoint": str(checkpoint),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
