# SPDX-License-Identifier: Apache-2.0
"""Modal app for the RL stage of Fund Terms Review: rollouts, White Circle scoring, and one offline-GRPO run per arm.

The app is a deployment sketch for the `ft-rl` Volume: nothing here is run by the code that writes it, and only
`python -m py_compile fund_terms/training/rl/modal_app.py` has been run against it. Launch it with `modal run`:

    modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot
    modal run fund_terms/training/rl/modal_app.py --step train --arm both --pilot

Steps:
  rollouts  H100 (one GPU, the GPU the V1/V2 eval served on). Starts vLLM on the V2 export in the Volume, then runs
            `collect_rollouts.py` against http://127.0.0.1:8000/v1 and writes one JSONL of completion groups: four
            single-turn answers per case, no tool call and no tool schema.
  score     Refused (`score()` says why): the V2 arm B needs one White Circle flag per policy for every
            completion, and Halo's scalar scorer writes one weighted reward per completion, so the merge would drop
            every group as `bad_flags`. Build the arms locally instead: White Circle per-policy flag rows, then
            `build_groups.py merge --case-ids`, then `modal volume put ft-rl <groups root> rl/groups/<tag>`.
  train     B200:8 on the blackwell-1.3.0 image (the image SFT V2 trained on). One
            `torchrun --nproc_per_node=8 scripts/training/grpo/offline.py` per arm, with EP=8 and the SFT run's LoRA
            layout as the arm configs set them. A 92,160-token prompt cap (98,304 with the 6,144 completion) is the
            row length SFT measured on this layout, so the 180 GB HBM of a B200 is the budget the arms are sized for.
            The CPU-only checks run in `cpu_checks`, a separate GPU-less function on the same Volume, called from
            the local entrypoint: before training it resolves the generation, checks the `report.json` fields
            (`verified`, the reward spec, the generation id), the configs' caps against the counted `lengths`, the
            arm guard and the save plan (`arm_guard.save_plan`), and only then hashes the export digest against the
            V2 export; after training it checks the checkpoint (parameter change, or finite-only under `--pilot
            --memtest`) before binding it in `generation.json` and committing.

Pass `--n-cases` only with `--step rollouts`. `--pilot` works with `--step rollouts` (8-case shakedown) and
`--step train` (disables warmup, holdout split, eval and degenerate-group dropping); `--memtest` requires `--pilot`
and skips only `param_check.require_change` while still requiring a finite checkpoint to exist. `--step all` is
refused before it starts because scoring always refuses; run rollouts and train as separate steps around the local
merge.

No key or token is written in this file, and the CLI prints neither. The score step's White Circle calls are local
now, so this app needs no `whitecircle` Secret.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal
import yaml

# The checkout this file lives in; the images carry it at REMOTE_REPO. Inside a container Modal imports this file as
# /root/modal_app.py, which has no checkout above it, so there REPO is the mounted copy.
REMOTE_REPO = "/repo"
REPO = Path(__file__).resolve().parents[3] if modal.is_local() else Path(REMOTE_REPO)
RL_DIR = f"{REMOTE_REPO}/fund_terms/training/rl"

APP_NAME = "ft-rl"
VOLUME_NAME = "ft-rl"
VOLUME_MOUNT = "/vol"
# Where the Volume holds the V2 export and everything this app writes.
MODEL_DIR = f"{VOLUME_MOUNT}/checkpoints/v2-export"
AUDITED_MODEL_DIR = f"{VOLUME_MOUNT}/checkpoints/audited-export"
DATA_DIR = f"{VOLUME_MOUNT}/rl"
CASES_FILE = f"{DATA_DIR}/cases/train.jsonl"
# The dataset release's own SHA256SUMS (copied from the pinned Hub snapshot, as sft/prepare_data.py verifies it); the
# merge takes its expected train digest from it, not from the file being uploaded or a value typed on the command line.
RELEASE_SUMS = f"{DATA_DIR}/cases/SHA256SUMS"

SERVED_NAME = "v2-export"
BASE_URL = "http://127.0.0.1:8000/v1"

# Public Halo images pinned by digest (tags resolved on 2026-12-08 through the registry HTTP API):
# blackwell-1.3.0 (sha256:82818791...) for training and for the CPU scoring step, which only needs Halo's compiled
# dependencies; vllm-0.32.0 for rollouts (the image that served the V1/V2 evaluation and the V2 pilot). The train
# image is the one SFT V2 trained on, so its kernels match the LoRA layout the arm configs copy from that run.
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"

TRAIN_GPUS = 8  # torchrun --nproc_per_node; EP=8 with one dispatch group, so data-parallel size 8
# CPU-only Volume checks (JSON guards, export digest, parameter change) run off the GPU node. 32 GiB leaves room for
# param_check's streaming and the Modal FUSE cache: it reads one tensor at a time under a short-lived shard handle.
CPU_CHECK_MEMORY = 32768

# Group size of the full run; the pilot collects 4 completions for each of 8 train cases.
GROUP_SIZE = 4
PILOT_GROUP_SIZE = 4
PILOT_CASES = 8
ROLLOUT_MAX_TOKENS = 6144
TEMPERATURE = 1.0

# `score()` refuses with this: a scalar scorer cannot price arm B, whose reward is per policy.
SCORE_REFUSAL = (
    "the score step cannot price the arms on Modal: the V2 arm B needs one White Circle flag per policy for every "
    "completion, and Halo's scalar scorer (the output wc_cache.combine reads) writes one weighted reward per "
    "completion, so build_groups.py merge would drop every group as bad_flags. Build the arms locally instead: write "
    "the White Circle per-policy flag rows, run `python build_groups.py merge ... --case-ids <ids>`, then upload the "
    "groups root with `modal volume put ft-rl <groups root> rl/groups/<tag>` (the train step reads "
    "/vol/rl/groups/<tag>) and run --step train --tag <tag>."
)

app = modal.App(APP_NAME)

# FT_RL_TRAIN_ONLY=1: train from groups already on the Volume without building Halo's vLLM image. Modal cannot detect
# that image's Python on a fresh workspace (ConflictError at launch, 2026-12-11), and `modal run` builds every
# function's image even when only `train` runs. With it set, `rollouts` is declared on the train image and refused.
TRAIN_ONLY = os.environ.get("FT_RL_TRAIN_ONLY") == "1"

# The 2026-12-11 memtest (8 longest groups, prompts up to 92,011 tokens) trained its step and then ran out of memory on
# rank 3 when NCCL allocated buffers for the checkpoint save (ncclCuMemAlloc 'out of memory'). SFT hit the same
# reserved-but-unallocated pattern and fixed it with expandable segments (fund_terms/training/sft/modal_app.py).
TORCHRUN_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}

# Every image mounts this checkout. Never ship local secrets (`.env` holds the API keys) or caches to Modal.
REPO_IGNORE = [".git", ".env", ".env.*", "**/.env", "**/.env.*", "**/__pycache__", "**/*.pyc", "**/.pytest_cache",
               "**/.ruff_cache", ".venv", "**/.cache"]
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# CPU scoring: the same released Halo image as training, which already carries Halo 1.3.0 with its compiled
# dependencies and the `whitecircle` extra (its Dockerfile exports `--extra whitecircle`), with this checkout mounted.
# Nothing is pip-installed here: Halo's causal-conv1d needs a CUDA toolchain to build, which a plain CPU image does
# not have.
halo_cpu_image = modal.Image.from_registry(TRAIN_IMAGE).add_local_dir(str(REPO), remote_path=REMOTE_REPO, ignore=REPO_IGNORE)

# Rollouts: Halo's vLLM image, so the server and collect_rollouts.py share one container. Nothing is pip-installed:
# vLLM already depends on huggingface_hub.
rollout_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])  # clear any serving ENTRYPOINT; a Python function cannot start under it
    .add_local_dir(str(REPO), remote_path=REMOTE_REPO, ignore=REPO_IGNORE)
)

# Training: Halo's own blackwell-1.3.0 image, with this checkout mounted so the configs and the repo's scripts are
# the ones this branch carries. A change to halo/ outside this folder still has to reach the image by another route.
train_image = modal.Image.from_registry(TRAIN_IMAGE).add_local_dir(
    str(REPO), remote_path=REMOTE_REPO, ignore=REPO_IGNORE
)

# The flags the eval server uses for this model family (fund_terms/eval/fteval/reproduce.py VLLM_FLAGS), unchanged:
# the served history is the same single-turn prompt, and no tool parser is needed because no request carries tools.
# One GPU, so tensor parallel stays vLLM's default of 1, as the V1/V2 eval served it. The export is a full checkpoint
# directory on the Volume; an adapter-only export needs --enable-lora --max-lora-rank 64 --lora-modules <name>=<path>.
VLLM_COMMAND = [
    "vllm",
    "serve",
    MODEL_DIR,
    "--served-model-name",
    SERVED_NAME,
    "--host",
    "127.0.0.1",
    "--port",
    "8000",
    "--max-model-len",
    "262144",
    "--enable-prefix-caching",
    "--async-scheduling",
    "--mamba-backend",
    "flashinfer",
    "--mamba-ssm-cache-dtype",
    "float16",
    "--reasoning-parser",
    "nemotron_v3",
    "--trust-remote-code",
]


def _run(command: list[str], cwd: str, env: dict | None = None) -> None:
    """Run one command, echoing it (and any added environment), and fail the container on a non-zero exit."""
    print("+", " ".join(f"{key}={value}" for key, value in (env or {}).items()), " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True, env={**os.environ, **env} if env else None)


def _mkdirs(*paths: str) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def _wait_for_server(url: str, timeout: float = 1800.0) -> None:
    """Block until vLLM answers its model list, so no request meets a half-loaded server."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"the vLLM server did not answer on {url} within {timeout:.0f}s")


@app.function(
    image=train_image if TRAIN_ONLY else rollout_image,
    gpu="H100",
    volumes={VOLUME_MOUNT: volume},
    timeout=6 * 3600,
)
def rollouts(
    cases: str,
    out: str,
    n_cases: int,
    group_size: int,
    seed: int,
    revision: str,
    cases_sha256: str,
    temperature: float = TEMPERATURE,
    max_tokens: int = ROLLOUT_MAX_TOKENS,
    case_ids: str = "",
) -> str:
    """Serve the V2 export from the Volume, then collect `group_size` single-turn completions for each of `n_cases`.

    One H100 serves the whole batch, unflagged for tensor parallel, as the V1/V2 eval served this export; the serve
    flags are the eval's own. The model computes on the export as SFT trained it, so a `--case-ids` list of the longest
    kept cases (longest_ids.py) is a prompt-length memory and throughput test.
    `revision` is the immutable id of the export and is required; the manifest also records a digest of the mounted
    files (`--model-dir`) so the id cannot be reused for another export. `cases_sha256` pins the train case file."""
    volume.reload()  # a warm container's view predates a newly uploaded case-ids file or export
    _mkdirs(f"{DATA_DIR}/rollouts")
    server = subprocess.Popen(VLLM_COMMAND, stdout=sys.stdout, stderr=sys.stderr)
    try:
        _wait_for_server(f"{BASE_URL}/models")
        case_ids_args = ["--case-ids", str(Path(REMOTE_REPO) / case_ids)] if case_ids else []
        _run(
            [
                sys.executable,
                "collect_rollouts.py",
                "--cases",
                cases,
                "--out",
                out,
                "--base-url",
                BASE_URL,
                "--model",
                SERVED_NAME,
                "--n-cases",
                str(n_cases),
                "--seed",
                str(seed),
                "--group-size",
                str(group_size),
                "--temperature",
                str(temperature),
                "--max-tokens",
                str(max_tokens),
                "--revision",
                revision,
                "--model-dir",
                MODEL_DIR,
                "--cases-sha256",
                cases_sha256,
                *case_ids_args,
            ],
            cwd=RL_DIR,
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
        volume.commit()
    return out


def score() -> str:
    """Refuse to price the arms on Modal: arm B's reward is per policy, which Halo's scalar scorer discards.

    The scalar scorer reduces every White Circle term to one reward per completion (`wc_cache.combine` reads that
    output), while `build_groups.py merge` prices arm B from one flag per policy per completion and drops a group as
    `bad_flags` when they are missing. The arms are therefore merged locally and uploaded (see `SCORE_REFUSAL`).
    """
    raise SystemExit(SCORE_REFUSAL)


@app.function(image=halo_cpu_image, volumes={VOLUME_MOUNT: volume}, timeout=600)
def groups_generation(groups_root: str) -> str:
    """The generation directory ``<groups_root>/CURRENT`` names, resolved once for every arm that follows."""
    volume.reload()  # a warm container's view predates the upload or the previous step's commit
    sys.path.insert(0, RL_DIR)
    import build_groups

    return str(build_groups.resolve_generation(groups_root)[0])


def audited_config_digest(count):
    import audited_preflight  # noqa: PLC0415

    return audited_preflight.config_digest(count)


def audited_specs(report, data_dir, generation, pilot):
    import audited_preflight  # noqa: PLC0415
    import audited_rl  # noqa: PLC0415

    if report.get("recipe") == "v6-targeted-1":
        import targeted_guard  # noqa: PLC0415

        return targeted_guard.launch_specs(report, data_dir, generation, pilot, AUDITED_MODEL_DIR, DATA_DIR)
    if not generation or report["generation"] != generation or report.get("reward") != audited_rl.reward_spec():
        raise SystemExit("audited generation or reward pin mismatch")
    if report.get("train_sha256") != audited_rl.TRAIN_SHA256 or report.get("pool_sha256") != audited_rl.POOL_SHA256:
        raise SystemExit("audited training release differs")
    checks = json.loads((Path(DATA_DIR) / "checks" / f"{generation}.json").read_text())
    count = report["kept"]
    if (checks["generation"] != generation or checks["updates_per_arm"] != count // 16
            or not checks["sampler_sha256"] or checks["config_sha256"] != audited_config_digest(count)
            or not sum(checks["changed_groups"].values())):
        raise SystemExit("audited preflight failed or differs from the generation")
    if (pilot and count != 48) or (not pilot and (count < 192 or checks["review_passed"] is not True)):
        raise SystemExit("expected a 48-case pilot or at least four independently reviewed blocks")
    if not pilot and checks.get("memory_verified") is not True:
        raise SystemExit("memory check required for this generation")
    return dict(zip(("a", "b"), audited_preflight.configs(AUDITED_MODEL_DIR, data_dir, DATA_DIR, count), strict=True))


@app.function(
    image=halo_cpu_image,
    volumes={VOLUME_MOUNT: volume},
    timeout=6 * 3600,
    memory=CPU_CHECK_MEMORY,
)
def cpu_checks(action: str, target: str, label: str = "", arm: str = "both", generation: str = "",
               pilot: bool = False, memtest: bool = False, audited: bool = False) -> dict:
    """CPU-only Volume checks, outside the 8xB200 container: no GPU is requested.

    ``action='export'`` runs every check that needs the groups but no GPU before anything trains: it resolves the
    generation directory, pins ``generation`` when one is requested, runs the cheap JSON guards first (``verified``,
    the reward spec, the generation id, the configs' caps against the counted ``lengths``, the arm guard and
    ``arm_guard.save_plan``), and only then hashes the selected export against the groups' recorded export digest.
    ``action='params'`` finds the newest checkpoint under the attempt's output directory, verifies it against the starting
    export (finite weights for a memory test, changed weights otherwise) *before*
    binding it in ``generation.json`` and committing the Volume. The local entrypoint calls both around ``train``.
    """
    volume.reload()  # a warm container's view predates the previous step's commit
    sys.path.insert(0, RL_DIR)
    model_dir = AUDITED_MODEL_DIR if audited else MODEL_DIR
    if action == "export":
        import arm_guard
        import build_groups
        import collect_rollouts
        import soft_reward
        import train_attempt

        data_dir, resolved = build_groups.resolve_generation(target)
        if generation and generation != resolved:
            raise SystemExit(f"{target} resolves to generation {resolved}, not the requested {generation}")
        report = json.loads((data_dir / "report.json").read_text(encoding="utf-8"))
        train_attempt.require_verified(report)
        drafts = audited_specs(report, data_dir, generation, pilot) if audited else None
        if not audited and report.get("reward") != soft_reward.reward_spec():
            raise SystemExit(f"{data_dir}/report.json has a reward spec that differs from the current soft_reward settings")
        if report.get("generation") != resolved:
            raise SystemExit(f"{data_dir}/report.json is generation {report.get('generation')}, not {resolved}")
        arms = ("a", "b") if arm in ("", "both") else (arm,)
        if any(one not in ("a", "b") for one in arms):
            raise SystemExit(f"arm must be 'a', 'b' or 'both', got {arm!r}")
        lengths = report.get("lengths")
        outlooks = {}
        plans = {}
        for one in arms:
            spec = yaml.safe_load((Path(RL_DIR) / "config" / f"grpo_arm_{one}.yaml").read_text(encoding="utf-8"))
            if audited:
                spec = drafts[one]
            elif pilot:
                spec = pilot_spec(spec)
            if not lengths or lengths.get("cap") != spec["max_prompt_length"]:
                raise SystemExit(
                    f"max_prompt_length {spec['max_prompt_length']} was not the cap the groups were counted against "
                    f"({lengths and lengths.get('cap')}); rerun the score step"
                )
            if lengths.get("completion_cap") != spec["max_completion_length"]:
                raise SystemExit(
                    f"max_completion_length {spec['max_completion_length']} was not the cap the groups were counted "
                    f"against ({lengths.get('completion_cap')}); rerun the score step"
                )
            drop_degen = bool(spec.get("drop_degenerate_groups", False))
            batch_size = spec.get("per_device_train_batch_size", 1)
            outlooks[one] = arm_guard.check_arm_can_learn(
                report, one, test_size=spec.get("test_size"), dp=TRAIN_GPUS,
                batch_size=batch_size,
                drop_degenerate_groups=drop_degen,
            )
            steps = arm_guard.optimizer_steps(
                report.get("kept", 0),
                report.get("group_size", 0),
                dp=TRAIN_GPUS,
                batch_size=batch_size,
                gradient_accumulation_steps=spec.get("gradient_accumulation_steps", 1),
                unequal=report.get("unequal_reward_groups", {}).get(f"arm_{one}", 0),
                drop_degenerate_groups=drop_degen,
                test_size=spec.get("test_size"),
            )
            save_steps = 0 if spec.get("save_strategy") == "no" else int(spec.get("save_steps") or 0)
            plan = arm_guard.save_plan(steps, save_steps, spec.get("save_total_limit"))
            if steps <= 0 or not plan["kept"] or plan["kept"][-1] != steps:
                raise SystemExit(
                    f"arm {one}: final step {steps} is not saved (save_steps={save_steps}, "
                    f"save_total_limit={spec.get('save_total_limit')}, plan={plan})"
                )
            if plan["rotated_out"]:
                raise SystemExit(
                    f"arm {one}: save_total_limit={spec.get('save_total_limit')} would rotate out planned saves "
                    f"{plan['rotated_out']} over {steps} steps (save_steps={save_steps})"
                )
            plans[one] = plan
        # Hash the ~60 GB export only after every cheap JSON, cap, arm_guard and save_plan check has passed.
        collect_rollouts.check_export(report.get("export_digest"), model_dir)
        return {
            "generation": resolved,
            "export_digest": report.get("export_digest"),
            "outlook": outlooks,
            "save_plan": plans,
        }
    if action == "params":
        import param_check
        import train_attempt

        checkpoint = param_check.latest_checkpoint(target)
        if checkpoint is None:
            raise SystemExit(f"no safetensors checkpoint under {target}: the parameter-change check cannot run")
        check_label = label or "checkpoint vs the V2 export"
        if memtest:
            result = param_check.require_finite(model_dir, checkpoint, label=check_label)
        else:
            result = param_check.require_change(model_dir, checkpoint, label=check_label)
        train_attempt.bind_checkpoint(Path(target).parent, checkpoint)
        volume.commit()
        return {"checkpoint": str(checkpoint), **result}
    raise SystemExit(f"cpu_checks action must be 'export' or 'params', got {action!r}")


def pilot_spec(spec: dict) -> dict:
    """The pilot's copy of an arm config. Eight groups make one optimizer step, so the real run's warmup would keep
    it at learning rate 0, and the real run's ``test_size: 0.05`` would hold at least one of the eight groups out of
    training (found in the local smoke run). ``test_size: null`` is Halo's "no split", which needs evaluation off.

    ``drop_degenerate_groups: false``: the shakedown merges are the longest prompts, which often score all-zero under
    the gate, and Halo's ``tokenize_offline_splits`` would drop every all-equal group before its sampler. The rows
    then shrink under the ranks (no batch) or the memory test skips exactly the long rows it exists to measure, so the
    pilot trains every group it collected.
    """
    out = dict(spec)
    out["warmup_steps"] = 0
    out["test_size"] = None
    out["eval_strategy"] = "no"
    out["drop_degenerate_groups"] = False
    out.pop("eval_steps", None)
    out.pop("num_eval_examples", None)
    return out


@app.function(
    image=train_image,
    gpu="B200:8",
    volumes={VOLUME_MOUNT: volume},
    timeout=24 * 3600,
)
def train(arm: str, groups: str = DATA_DIR + "/groups/v2", tag: str = "", pilot: bool = False, generation: str = "", audited: bool = False) -> str:
    """One offline-GRPO run for arm 'a' (V2 verdict-gated findings reward) or 'b' (V2 White Circle reward).

    ``groups`` is a generation directory (what the score step returned) or the groups root, whose ``CURRENT`` pointer
    is resolved once here; ``generation`` pins an id and refuses any other. The run's config copy names the
    resolved arm file and the run records the generation, so both arms can be shown to have trained on one.
    Every expensive precondition (the export digest, `verified`, the reward spec, the generation id, the configs' caps
    and the arm guard) is checked by ``cpu_checks('export')`` before this container starts; the cheap re-checks here
    guard against a changed report between the two, and the parameter-change check runs afterwards in
    ``cpu_checks('params')``.
    """
    volume.reload()  # the CPU check's generation commit is not in a warm container's view
    if arm not in ("a", "b"):
        raise ValueError(f"arm must be 'a' or 'b', got {arm!r}")
    sys.path.insert(0, RL_DIR)
    import build_groups
    import soft_reward
    import train_attempt

    data_dir, resolved = build_groups.resolve_generation(groups)
    if generation and generation != resolved:
        raise SystemExit(f"{groups} resolves to generation {resolved}, not the requested {generation}")
    config = f"{RL_DIR}/config/grpo_arm_{arm}.yaml"
    spec = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    report = json.loads((data_dir / "report.json").read_text(encoding="utf-8"))
    train_attempt.require_verified(report)
    if audited:
        spec = audited_specs(report, data_dir, generation, pilot)[arm]
    elif report.get("reward") != soft_reward.reward_spec():
        raise SystemExit(f"{data_dir}/report.json has a reward spec that differs from the current soft_reward settings")
    if report.get("generation") != resolved:
        raise SystemExit(f"{data_dir}/report.json is generation {report.get('generation')}, not {resolved}")
    # The run reads this generation's arm file, through a config copy outside the repository tree: the checked-in arm
    # configs stay the record of the final runs, and only `dataset`, `output_dir` and `run_name` differ.
    suffix = f"-{tag}" if tag else ""
    spec["dataset"] = [str(data_dir / f"arm_{arm}.jsonl")]
    spec["run_name"] = f"grpo-arm-{arm}{suffix}"
    if pilot:
        spec = pilot_spec(spec)
    print(f"arm {arm}: generation {resolved}", flush=True)
    # A fresh directory for this attempt: a retry never inherits an earlier attempt's checkpoints, and
    # generation.json (written after the CPU export checks passed, beside Halo's output_dir <attempt>/out, which must
    # stay empty: Halo aborts on a non-empty one) names this attempt's generation and, after the run, checkpoint.
    attempt = train_attempt.new_attempt_dir(f"{DATA_DIR}/runs/grpo-arm-{arm}{suffix}")
    spec["output_dir"] = output_dir = str(train_attempt.output_dir(attempt))
    config = f"/tmp/grpo_arm_{arm}{suffix}-{attempt.name}.yaml"
    Path(config).write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    train_attempt.write_generation(attempt, generation=resolved, groups=str(data_dir), export_digest=report["export_digest"])
    volume.commit()
    runner = _run
    if audited and report.get("recipe") == "v6-targeted-1":
        from targeted_guard import monitored_train  # noqa: PLC0415

        runner = monitored_train
    try:
        runner(
            [
                "torchrun",
                f"--nproc_per_node={TRAIN_GPUS}",
                "scripts/training/grpo/offline.py",
                config,
            ],
            cwd=REMOTE_REPO,
            env=TORCHRUN_ENV,
        )
    finally:
        volume.commit()
    return output_dir


@app.local_entrypoint()
def main(
    step: str,
    arm: str = "a",
    pilot: bool = False,
    memtest: bool = False,
    seed: int = 1234,
    n_cases: int = 0,
    group_size: int = 0,
    tag: str = "",
    cases: str = CASES_FILE,
    revision: str = "",
    cases_sha256: str = "",
    generation: str = "",
    rollouts_tag: str = "",
    case_ids: str = "",
    audited: bool = False,
) -> None:
    """Run rollouts or train on the `ft-rl` Volume; `all` is refused because scoring is local.

    `--tag` names everything a step writes (rollouts, run directories); `--rollouts-tag` names the rollouts file
    (`rollouts/<rollouts-tag>.jsonl`), by default the same as `--tag`. The score step itself refuses: build the two
    arms locally and upload the groups root to `/vol/rl/groups/<tag>` (see `SCORE_REFUSAL`), then train on it.

    Pass `--n-cases` only for `--step rollouts`. `--pilot` works for both `--step rollouts` (the 8-case,
    group-size-4 shakedown, defaulting `--tag` to `pilot`) and `--step train` (disables warmup, holdout split, eval
    and degenerate-group dropping via `pilot_spec`). `--memtest` requires `--pilot` and skips only
    `param_check.require_change` after training, while still requiring a finite checkpoint to exist. `--arm both`
    trains a then b from one resolved generation; `--generation <id>` pins it when an arm is trained alone. The
    train case file has to be on the Volume first. `--case-ids PATH` selects the first requested IDs in file order.
    Use a checkout-relative path or an absolute path under `/repo` or `/vol`. With no list, the collector samples
    with `--seed`.

    Memory test: build a 16-case ID list (64 rows = 1 full optimizer step on 8 GPUs x 8 accumulation) of the longest
    kept prompts under the cap that includes at least 1 group with unequal rewards in both arms (see README.md),
    merge locally without dropping equal-reward groups, upload, and train with
    `--step train --arm a --pilot --memtest --tag memtest` (or `--arm both`).
    """
    if audited and (step != "train" or not generation or arm != "both" or not tag or memtest):
        raise SystemExit("audited training requires both arms, a generation and a fresh tag")
    options = {"audited": True} if audited else {}
    if step not in ("rollouts", "score", "train", "all"):
        raise SystemExit(f"--step must be rollouts, score, train or all, got {step!r}")
    if step == "all":
        raise SystemExit(SCORE_REFUSAL)
    if memtest and not pilot:
        raise SystemExit("--memtest requires --pilot")
    if TRAIN_ONLY and step == "rollouts":
        raise SystemExit("FT_RL_TRAIN_ONLY=1 declares rollouts without its vLLM image; unset it to collect rollouts")
    if arm not in ("a", "b", "both"):
        raise SystemExit(f"--arm must be a, b or both, got {arm!r}")
    if step == "rollouts" and pilot:
        n = n_cases or PILOT_CASES
        group = group_size or PILOT_GROUP_SIZE
    elif step == "rollouts":
        if not n_cases:
            raise SystemExit("pass --n-cases for a full run, or --pilot for the 8x4 shakedown")
        n = n_cases
        group = group_size or GROUP_SIZE
    if step == "rollouts" and not revision:
        raise SystemExit("pass --revision <immutable checkpoint id> (the V2 export's commit or hash): a resume is bound to it")
    if step == "rollouts" and not cases_sha256:
        raise SystemExit("pass --cases-sha256 <sha256 of the train case file on the Volume>: the splits are read from it")
    run_tag = tag or ("pilot" if pilot else "v2")
    rollouts_path = f"{DATA_DIR}/rollouts/{rollouts_tag or run_tag}.jsonl"

    if step == "rollouts":
        print(rollouts.remote(cases, rollouts_path, n, group, seed, revision, cases_sha256, case_ids=case_ids))
    if step == "score":
        score()  # refuses: the arms are merged and uploaded locally, see SCORE_REFUSAL
    elif step == "train":
        generation_dir = groups_generation.remote(f"{DATA_DIR}/groups/{run_tag}")  # resolved once for every arm
    if step == "train":
        print(cpu_checks.remote("export", generation_dir, generation=generation, arm=arm, pilot=pilot, **options))  # noqa: T201
        for one in ("a", "b") if arm == "both" else (arm,):
            output_dir = train.remote(one, generation_dir, run_tag, pilot, generation, **options)
            print(output_dir)
            print(cpu_checks.remote("params", output_dir, label=f"arm {one} vs the starting export", memtest=memtest, **options))  # noqa: T201


if __name__ == "__main__":
    # `modal run` calls the local entrypoint; this keeps a plain `python modal_app.py` from doing nothing silently.
    print("run with: modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot")
