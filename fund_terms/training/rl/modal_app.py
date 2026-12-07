# SPDX-License-Identifier: Apache-2.0
"""Modal app for the RL stage of Fund Terms Review: rollouts, White Circle scoring, and one offline-GRPO run per arm.

The app is a deployment sketch for the `ft-rl` Volume: nothing here is run by the code that writes it, and only
`python -m py_compile fund_terms/training/rl/modal_app.py` has been run against it. Launch it with `modal run`:

    modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot
    modal run fund_terms/training/rl/modal_app.py --step score --pilot --policies 1
    modal run fund_terms/training/rl/modal_app.py --step train --arm a --pilot

Steps:
  rollouts  H200:8. Starts vLLM on the V2 export in the Volume, then runs `collect_rollouts.py` against
            http://127.0.0.1:8000/v1 and writes one JSONL of completion groups.
  score     CPU. `build_groups.py prepare`, then `scripts/before_training/score_offline_grpo.py config/score_wc.yaml`,
            then `build_groups.py merge`, which writes arm_a.jsonl and arm_b.jsonl with the two arms' `rewards`.
  train     H200:8 on the 1.3.0 Hopper image. One `torchrun --nproc_per_node=8 scripts/training/grpo/offline.py`
            per arm, with EP=8 as the arm configs set it.

Secret: the `whitecircle` Modal Secret supplies WHITECIRCLE_API_KEY for the score step. No key or token is written in
this file, and the CLI prints neither.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

# The checkout this file lives in; the images carry it at REMOTE_REPO.
REPO = Path(__file__).resolve().parents[3]
REMOTE_REPO = "/repo"
RL_DIR = f"{REMOTE_REPO}/fund_terms/training/rl"

APP_NAME = "ft-rl"
VOLUME_NAME = "ft-rl"
VOLUME_MOUNT = "/vol"
# Where the Volume holds the V2 export and everything this app writes.
MODEL_DIR = f"{VOLUME_MOUNT}/checkpoints/v2-export"
DATA_DIR = f"{VOLUME_MOUNT}/rl"
CASES_FILE = f"{DATA_DIR}/cases/train.jsonl"

SERVED_NAME = "v2-export"
BASE_URL = "http://127.0.0.1:8000/v1"

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "vllm/vllm-openai:v0.27.1"

TRAIN_GPUS = 8  # torchrun --nproc_per_node; EP=8 with one dispatch group, so data-parallel size 8

# Group size of the full run; the pilot collects 4 completions for each of 8 train cases.
GROUP_SIZE = 4
PILOT_GROUP_SIZE = 4
PILOT_CASES = 8
ROLLOUT_MAX_TOKENS = 6144
TEMPERATURE = 1.0
SCORE_BATCH = 32  # histories per scorer call; a failed call loses at most one batch

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# CPU scoring: the released Halo image, which already carries Halo 1.3.0 with its compiled dependencies and the
# `whitecircle` extra (its Dockerfile exports `--extra whitecircle`), with this checkout mounted. Nothing is
# pip-installed here: Halo's causal-conv1d needs a CUDA toolchain to build, which a plain CPU image does not have.
halo_cpu_image = modal.Image.from_registry(TRAIN_IMAGE).add_local_dir(
    str(REPO), remote_path=REMOTE_REPO, ignore=[".git", "**/__pycache__", "**/*.pyc"]
)

# Rollouts: the vLLM image, so the server and collect_rollouts.py share one container.
rollout_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])  # the vllm image's ENTRYPOINT is ["vllm", "serve"]; a Python function cannot start under it
    .pip_install("huggingface_hub")
    .add_local_dir(str(REPO), remote_path=REMOTE_REPO)
)

# Training: Halo's own 1.3.0 Hopper image, with this checkout mounted so the configs and the repo's scripts are the
# ones this branch carries. A change to halo/ outside this folder still has to reach the image by another route.
train_image = modal.Image.from_registry(TRAIN_IMAGE).add_local_dir(str(REPO), remote_path=REMOTE_REPO)

# The flags the eval server uses for this model family. The export is a full checkpoint directory on the Volume; an
# adapter-only export needs --enable-lora --max-lora-rank 64 --lora-modules <name>=<path> as well.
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
    "--tensor-parallel-size",
    "8",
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
    # The lookup turn forces a named tool call, which vLLM rejects without a tool parser (NVIDIA model card:
    # qwen3_coder for this family).
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "qwen3_coder",
    "--trust-remote-code",
]


def _run(command: list[str], cwd: str) -> None:
    """Run one command, echoing it, and fail the container on a non-zero exit."""
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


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
    image=rollout_image,
    gpu="H200:8",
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
) -> str:
    """Serve the V2 export from the Volume, then collect `group_size` completions for each of `n_cases` cases.

    `revision` is the immutable id of the export and is required; the manifest also records a digest of the mounted
    files (`--model-dir`) so the id cannot be reused for another export. `cases_sha256` pins the train case file."""
    _mkdirs(f"{DATA_DIR}/rollouts")
    server = subprocess.Popen(VLLM_COMMAND, stdout=sys.stdout, stderr=sys.stderr)
    try:
        _wait_for_server(f"{BASE_URL}/models")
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


@app.function(
    image=halo_cpu_image,
    secrets=[modal.Secret.from_name("whitecircle")],
    volumes={VOLUME_MOUNT: volume},
    timeout=6 * 3600,
)
def score(
    cases: str,
    rollouts_path: str,
    tag: str,
    cases_sha256: str,
    active_policies: int,
    expected_policies: int = 3,
    group_size: int = GROUP_SIZE,
) -> str:
    """Prepare the groups, score only the unresolved ones with the White Circle policies, and merge the arms.

    The scorer rewrites its output file, so it runs on the rows with no cached score only; every resolved row is
    folded into a cache keyed by transcript hash and policy config (see wc_cache.py). The merge counts the prompt
    tokens with the V2 tokenizer and drops over-cap groups from both arms; the cap is the arm configs' own
    `max_prompt_length`, so one number rules the drop and the training; the same holds for `max_completion_length`.
    Lengths are Halo's own (`build_groups.halo_measurer`). `active_policies` is the operator's count of policies
    active in the White Circle environment (the scorer applies no policy filter), and `cases_sha256` pins the train
    case file the splits are read from.
    """
    import yaml

    sys.path.insert(0, RL_DIR)
    import wc_cache
    from build_groups import read_jsonl

    wc_config = Path(f"{RL_DIR}/config/score_wc.yaml")
    config_text = wc_config.read_text(encoding="utf-8")
    wc_cache.check_policy_config(config_text, expected_policies, active_policies)
    # The cache key covers the policy file and the operator's active-policy count, so a changed server condition
    # never reuses a score.
    config_text = f"{config_text}\n# active_policies={active_policies}\n"
    specs = [
        yaml.safe_load(Path(f"{RL_DIR}/config/grpo_arm_{arm}.yaml").read_text(encoding="utf-8")) for arm in ("a", "b")
    ]
    caps = {}
    for key in ("max_prompt_length", "max_completion_length"):
        values = {spec[key] for spec in specs}
        if len(values) != 1:
            raise SystemExit(f"the two arm configs disagree on {key}: {sorted(values)}")
        caps[key] = values.pop()
    cap, completion_cap = caps["max_prompt_length"], caps["max_completion_length"]
    unscored = f"{DATA_DIR}/unscored/{tag}.jsonl"
    todo = f"{DATA_DIR}/unscored/{tag}.todo.jsonl"
    fresh = f"{DATA_DIR}/wc/{tag}.fresh.jsonl"
    cache_path = f"{DATA_DIR}/wc/{tag}.cache.jsonl"
    wc_scored = f"{DATA_DIR}/wc/{tag}.jsonl"
    out_dir = f"{DATA_DIR}/groups/{tag}"
    _mkdirs(f"{DATA_DIR}/unscored", f"{DATA_DIR}/wc", out_dir)
    _run(
        [sys.executable, "build_groups.py", "prepare", "--rollouts", rollouts_path, "--out", unscored],
        cwd=RL_DIR,
    )
    rows = read_jsonl(unscored)
    cache = wc_cache.load_cache(cache_path)
    unresolved = wc_cache.split_unresolved(rows, cache, config_text)
    print(
        f"white circle: {wc_cache.unpriced_completions(rows, cache, config_text)} completions to score "
        f"in {len(unresolved)} of {len(rows)} rows",
        flush=True,
    )
    # Batches, so a scorer failure keeps the batches already priced (each batch is cached before the next starts).
    for start in range(0, len(unresolved), SCORE_BATCH):
        with open(todo, "w", encoding="utf-8") as handle:
            for row in unresolved[start : start + SCORE_BATCH]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        # WHITECIRCLE_API_KEY comes from the `whitecircle` Secret. The config lists no `accuracy` term, so no
        # --answer_field is needed: rows are written with case_id, prompt, completions and rewards.
        _run(
            [
                sys.executable,
                f"{REMOTE_REPO}/scripts/before_training/score_offline_grpo.py",
                f"{RL_DIR}/config/score_wc.yaml",
                "--input",
                todo,
                "--output",
                fresh,
            ],
            cwd=REMOTE_REPO,
        )
        wc_cache.absorb(cache_path, read_jsonl(fresh), cache, config_text)
        volume.commit()
    left = wc_cache.unpriced_completions(rows, cache, config_text)
    if left:
        print(f"white circle: {left} completions still unpriced; rerun this step to retry only those", flush=True)
    with open(wc_scored, "w", encoding="utf-8") as handle:
        for row in wc_cache.assemble(rows, cache, config_text):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    volume.commit()  # keep the cache even when the merge below refuses an empty arm
    _run(
        [
            sys.executable,
            "build_groups.py",
            "merge",
            "--rollouts",
            rollouts_path,
            "--cases",
            cases,
            "--wc-scored",
            wc_scored,
            "--out-dir",
            out_dir,
            "--group-size",
            str(group_size),
            "--tokenizer",
            MODEL_DIR,
            "--max-prompt-tokens",
            str(cap),
            "--max-completion-tokens",
            str(completion_cap),
            "--cases-sha256",
            cases_sha256,
        ],
        cwd=RL_DIR,
    )
    volume.commit()
    return out_dir



def pilot_spec(spec: dict) -> dict:
    """The pilot's copy of an arm config. Eight groups make one optimizer step, so the real run's warmup would keep
    it at learning rate 0, and the real run's ``test_size: 0.05`` would hold at least one of the eight groups out of
    training (found in the local smoke run). ``test_size: null`` is Halo's "no split", which needs evaluation off."""
    out = dict(spec)
    out["warmup_steps"] = 0
    out["test_size"] = None
    out["eval_strategy"] = "no"
    out.pop("eval_steps", None)
    out.pop("num_eval_examples", None)
    return out


@app.function(
    image=train_image,
    gpu="H200:8",
    volumes={VOLUME_MOUNT: volume},
    timeout=24 * 3600,
)
def train(arm: str, data_dir: str = DATA_DIR, tag: str = "", pilot: bool = False) -> str:
    """One offline-GRPO run for arm 'a' (task score) or 'b' (task score x White Circle pass fraction).

    Refuses to start when the arm could train on no unequal-reward group once Halo has held out `test_size` of the
    groups and trimmed the rows to equal batches across the 8 DP ranks (`arm_guard.py`, worst case), or when the
    config's `max_prompt_length` / `max_completion_length` is not the cap the merge counted against (Halo would
    truncate silently). After the run it compares the newest checkpoint with the V2 export and fails when no
    parameter changed (`param_check.py`), which makes the pilot's parameter-change check automatic.
    """
    if arm not in ("a", "b"):
        raise ValueError(f"arm must be 'a' or 'b', got {arm!r}")
    import yaml

    sys.path.insert(0, RL_DIR)
    import arm_guard
    import param_check

    config = f"{RL_DIR}/config/grpo_arm_{arm}.yaml"
    spec = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    report_path = Path(data_dir) / "report.json"
    if not report_path.exists():
        report_path = Path(DATA_DIR) / "groups" / (tag or "v2") / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    lengths = report.get("lengths")
    if not lengths or lengths.get("cap") != spec["max_prompt_length"]:
        raise SystemExit(
            f"max_prompt_length {spec['max_prompt_length']} was not the cap the groups were counted against "
            f"({lengths and lengths.get('cap')}); rerun the score step"
        )
    if lengths.get("completion_cap") != spec["max_completion_length"]:
        raise SystemExit(
            f"max_completion_length {spec['max_completion_length']} was not the cap the groups were counted against "
            f"({lengths.get('completion_cap')}); rerun the score step"
        )
    output_dir = f"{DATA_DIR}/runs/grpo-arm-{arm}"
    if data_dir != DATA_DIR or tag or pilot:
        # A pilot or a tagged run rewrites only the per-arm lines of the checked-in config (dataset, output_dir,
        # run_name) and writes the copy outside the repository tree, so the arm configs on disk stay the record
        # of the final runs. A pilot is 8 groups = one optimizer step: the 10 warmup steps of the real run would
        # keep it at learning rate 0, so the pilot copy has none.
        suffix = f"-{tag}" if tag else ""
        spec["dataset"] = [f"{data_dir}/arm_{arm}.jsonl"]
        spec["output_dir"] = f"{output_dir}{suffix}"
        spec["run_name"] = f"grpo-arm-{arm}{suffix}"
        if pilot:
            spec = pilot_spec(spec)
        output_dir = spec["output_dir"]
        config = f"/tmp/grpo_arm_{arm}{suffix}.yaml"
        Path(config).write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    # After the pilot copy is written, so the guard sees the split the run really uses (the pilot holds none out).
    outlook = arm_guard.check_arm_can_learn(
        report, arm, test_size=spec.get("test_size"), dp=TRAIN_GPUS, batch_size=spec.get("per_device_train_batch_size", 1)
    )
    print(f"arm {arm}: worst-case training outlook {outlook}", flush=True)
    _run(
        [
            "torchrun",
            f"--nproc_per_node={TRAIN_GPUS}",
            "scripts/training/grpo/offline.py",
            config,
        ],
        cwd=REMOTE_REPO,
    )
    volume.commit()
    checkpoint = param_check.latest_checkpoint(output_dir)
    if checkpoint is None:
        raise SystemExit(f"no safetensors checkpoint under {output_dir}: the parameter-change check cannot run")
    print(json.dumps(param_check.require_change(MODEL_DIR, checkpoint, label=f"arm {arm} vs the V2 export")), flush=True)
    return output_dir


@app.local_entrypoint()
def main(
    step: str,
    arm: str = "a",
    pilot: bool = False,
    seed: int = 1234,
    n_cases: int = 0,
    group_size: int = 0,
    tag: str = "",
    cases: str = CASES_FILE,
    policies: int = 3,
    revision: str = "",
    cases_sha256: str = "",
    active_policies: int = -1,
) -> None:
    """Run a step, or every step in order, on the `ft-rl` Volume.

    `--pilot` uses the 8-case, group-size-4 shakedown: 8 train cases, 4 completions each, and a `pilot` tag on every
    artifact so nothing a full run needs is overwritten. The case file has to be on the Volume first; the pilot samples
    its 8 cases from it with `--seed` through `collect_rollouts.py`.
    """
    if step not in ("rollouts", "score", "train", "all"):
        raise SystemExit(f"--step must be rollouts, score, train or all, got {step!r}")
    if pilot:
        n = n_cases or PILOT_CASES
        group = group_size or PILOT_GROUP_SIZE
    else:
        if not n_cases:
            raise SystemExit("pass --n-cases for a full run, or --pilot for the 8x4 shakedown")
        n = n_cases
        group = group_size or GROUP_SIZE
    if step in ("rollouts", "all") and not revision:
        raise SystemExit("pass --revision <immutable checkpoint id> (the V2 export's commit or hash): a resume is bound to it")
    if step in ("rollouts", "score", "all") and not cases_sha256:
        raise SystemExit("pass --cases-sha256 <sha256 of the train case file on the Volume>: the splits are read from it")
    if step in ("score", "all") and active_policies < 0:
        raise SystemExit(
            "pass --active-policies <n>: the number of policies active in the White Circle environment (the scorer "
            "applies no policy filter, so the policy list in score_wc.yaml does not decide it)"
        )
    run_tag = tag or ("pilot" if pilot else "v2")
    rollouts_path = f"{DATA_DIR}/rollouts/{run_tag}.jsonl"

    if step in ("rollouts", "all"):
        print(rollouts.remote(cases, rollouts_path, n, group, seed, revision, cases_sha256))
    if step in ("score", "all"):
        groups_dir = score.remote(cases, rollouts_path, run_tag, cases_sha256, active_policies, policies, group)
        print(groups_dir)
        if step == "all":
            for one in ("a", "b"):
                print(train.remote(one, groups_dir, run_tag, pilot))
    elif step == "train":
        print(train.remote(arm, f"{DATA_DIR}/groups/{run_tag}", run_tag, pilot))


if __name__ == "__main__":
    # `modal run` calls the local entrypoint; this keeps a plain `python modal_app.py` from doing nothing silently.
    print("run with: modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot")
