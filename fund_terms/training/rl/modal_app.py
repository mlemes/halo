# SPDX-License-Identifier: Apache-2.0
"""Modal app for the RL stage of Fund Terms Review: rollouts, White Circle scoring, and one offline-GRPO run per arm.

The app is a deployment sketch for the `ft-rl` Volume: nothing here is run by the code that writes it, and only
`python -m py_compile fund_terms/training/rl/modal_app.py` has been run against it. Launch it with `modal run`:

    modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot
    modal run fund_terms/training/rl/modal_app.py --step score --pilot --policies 2
    modal run fund_terms/training/rl/modal_app.py --step train --arm both --pilot

Steps:
  rollouts  H100 (one GPU, the GPU the V1/V2 eval served on). Starts vLLM on the V2 export in the Volume, then runs
            `collect_rollouts.py` against http://127.0.0.1:8000/v1 and writes one JSONL of completion groups: four
            single-turn answers per case, no tool call and no tool schema.
  score     CPU. `build_groups.py prepare`, then one `scripts/before_training/score_offline_grpo.py` call per
            policy with its own prompt view (`config/score_wc_invented.yaml` over the compact view and
            `config/score_wc_unresolved.yaml` over the answer alone), then `build_groups.py merge`, which writes
            arm_a.jsonl and arm_b.jsonl with the two arms' `rewards`.
  train     B200:8 on the blackwell-1.3.0 image (the image SFT V2 trained on). One
            `torchrun --nproc_per_node=8 scripts/training/grpo/offline.py` per arm, with EP=8 and the SFT run's LoRA
            layout as the arm configs set them. A 92,160-token prompt cap (98,304 with the 6,144 completion) is the
            row length SFT measured on this layout, so the 180 GB HBM of a B200 is the budget the arms are sized for.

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

# Group size of the full run; the pilot collects 4 completions for each of 8 train cases.
GROUP_SIZE = 4
PILOT_GROUP_SIZE = 4
PILOT_CASES = 8
ROLLOUT_MAX_TOKENS = 6144
TEMPERATURE = 1.0
SCORE_BATCH = 32  # histories per scorer call; a failed call loses at most one batch

# One White Circle call per policy, in this order: (artifact name, config file, wc_views view). The invented-clause
# policy judges the document against an index of provision IDs; the unresolved-fact policy judges the answer alone.
WC_POLICY_VIEWS = (
    ("invented", "score_wc_invented.yaml", "compact"),
    ("unresolved", "score_wc_unresolved.yaml", "answer_only"),
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# CPU scoring: the same released Halo image as training, which already carries Halo 1.3.0 with its compiled
# dependencies and the `whitecircle` extra (its Dockerfile exports `--extra whitecircle`), with this checkout mounted.
# Nothing is pip-installed here: Halo's causal-conv1d needs a CUDA toolchain to build, which a plain CPU image does
# not have.
halo_cpu_image = modal.Image.from_registry(TRAIN_IMAGE).add_local_dir(
    str(REPO), remote_path=REMOTE_REPO, ignore=[".git", "**/__pycache__", "**/*.pyc"]
)

# Rollouts: Halo's vLLM image, so the server and collect_rollouts.py share one container. Nothing is pip-installed:
# vLLM already depends on huggingface_hub.
rollout_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])  # clear any serving ENTRYPOINT; a Python function cannot start under it
    .add_local_dir(str(REPO), remote_path=REMOTE_REPO)
)

# Training: Halo's own blackwell-1.3.0 image, with this checkout mounted so the configs and the repo's scripts are
# the ones this branch carries. A change to halo/ outside this folder still has to reach the image by another route.
train_image = modal.Image.from_registry(TRAIN_IMAGE).add_local_dir(str(REPO), remote_path=REMOTE_REPO)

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
    expected_policies: int = 2,
    group_size: int = GROUP_SIZE,
    keep_equal_groups: bool = False,
) -> str:
    """Prepare the groups, score each policy through its own view, and merge the arms.

    Each policy is scored in its own White Circle call over the input view that judges it best (`wc_views.py`): the
    invented-clause policy reads a compact prompt and the unresolved-fact policy reads the answer alone. The scorer
    rewrites its output file, so each policy runs on the rows with no cached score only; every resolved row is folded
    into that policy's cache, keyed by transcript hash, config and view version (see wc_cache.py). `combine` averages
    the per-policy rewards back onto the original completions. The merge counts the prompt tokens with the V2 tokenizer
    and drops over-cap groups from both arms; the cap is the arm configs' own `max_prompt_length`, so one number rules
    the drop and the training; the same holds for `max_completion_length`. Lengths are Halo's own
    (`build_groups.halo_measurer`). `active_policies` is the operator's count of policies active in the White Circle
    environment (the scorer applies no policy filter), and `cases_sha256` pins the train case file the splits are read
    from. The merge takes the expected train digest from the release's SHA256SUMS on the Volume and recomputes the
    export's digest against the rollout manifest; it returns the published generation directory.
    """
    import yaml

    sys.path.insert(0, RL_DIR)
    import build_groups
    import wc_cache
    import wc_views
    from build_groups import read_jsonl

    pinned = build_groups.release_digest(RELEASE_SUMS)
    if pinned != cases_sha256.lower():
        raise SystemExit(f"--cases-sha256 {cases_sha256} is not the release SHA256SUMS' train.jsonl entry {pinned}")
    config_texts = [
        Path(f"{RL_DIR}/config/{filename}").read_text(encoding="utf-8") for _, filename, _ in WC_POLICY_VIEWS
    ]
    wc_cache.check_policy_configs(config_texts, expected_policies, active_policies)
    # The cache key covers the policy file, the operator's active-policy count and the view version, so neither a
    # changed server condition nor a changed view reuses a score.
    key_texts = {
        name: (f"{config_text}\n# active_policies={active_policies}\n# view={view}@{wc_views.VIEW_VERSION}\n")
        for (name, _, view), config_text in zip(WC_POLICY_VIEWS, config_texts, strict=True)
    }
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
    wc_scored = f"{DATA_DIR}/wc/{tag}.jsonl"
    out_dir = f"{DATA_DIR}/groups/{tag}"
    _mkdirs(f"{DATA_DIR}/unscored", f"{DATA_DIR}/wc", out_dir)
    _run(
        [sys.executable, "build_groups.py", "prepare", "--rollouts", rollouts_path, "--out", unscored],
        cwd=RL_DIR,
    )
    prepared_rows = read_jsonl(unscored)
    per_policy = {}
    for name, filename, view in WC_POLICY_VIEWS:
        config_text = key_texts[name]
        cache_path = f"{DATA_DIR}/wc/{tag}.{name}.cache.jsonl"
        fresh = f"{DATA_DIR}/wc/{tag}.{name}.fresh.jsonl"
        todo = f"{DATA_DIR}/unscored/{tag}.{name}.todo.jsonl"
        view_rows = wc_views.view_rows(prepared_rows, view)
        cache = wc_cache.load_cache(cache_path)
        unresolved = wc_cache.split_unresolved(view_rows, cache, config_text)
        print(
            f"white circle [{name}/{view}]: {wc_cache.unpriced_completions(view_rows, cache, config_text)} "
            f"completions to score in {len(unresolved)} of {len(view_rows)} rows",
            flush=True,
        )
        # Batches, so a scorer failure keeps the batches already priced (each batch is cached before the next starts).
        for start in range(0, len(unresolved), SCORE_BATCH):
            with open(todo, "w", encoding="utf-8") as handle:
                for row in unresolved[start : start + SCORE_BATCH]:
                    # The scorer sends these three keys only: the view prompt is not the original row's prompt.
                    row = {key: row[key] for key in ("case_id", "prompt", "completions")}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            # WHITECIRCLE_API_KEY comes from the `whitecircle` Secret. The config lists no `accuracy` term, so no
            # --answer_field is needed: rows are written with case_id, prompt, completions and rewards.
            _run(
                [
                    sys.executable,
                    f"{REMOTE_REPO}/scripts/before_training/score_offline_grpo.py",
                    f"{RL_DIR}/config/{filename}",
                    "--input",
                    todo,
                    "--output",
                    fresh,
                ],
                cwd=REMOTE_REPO,
            )
            wc_cache.absorb(cache_path, read_jsonl(fresh), cache, config_text)
            volume.commit()
        left = wc_cache.unpriced_completions(view_rows, cache, config_text)
        print(f"white circle [{name}]: {left} completions still unpriced after this pass", flush=True)
        if left:
            print(
                f"white circle [{name}]: rerun this step to retry only those",
                flush=True,
            )
        per_policy[name] = wc_cache.assemble(view_rows, cache, config_text)
    with open(wc_scored, "w", encoding="utf-8") as handle:
        for row in wc_cache.combine(prepared_rows, per_policy):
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
            "--release-sums",
            RELEASE_SUMS,
            "--export-dir",
            MODEL_DIR,
            # The memory test keeps equal-reward groups: its point is the longest rows, whatever their rewards.
            *([] if keep_equal_groups else ["--drop-equal-groups"]),
        ],
        cwd=RL_DIR,
    )
    volume.commit()
    # One generation for both arms: the caller passes this directory on, so a later merge cannot slip in between.
    return str(build_groups.resolve_generation(out_dir)[0])


@app.function(image=halo_cpu_image, volumes={VOLUME_MOUNT: volume}, timeout=600)
def groups_generation(groups_root: str) -> str:
    """The generation directory ``<groups_root>/CURRENT`` names, resolved once for every arm that follows."""
    sys.path.insert(0, RL_DIR)
    import build_groups

    return str(build_groups.resolve_generation(groups_root)[0])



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
    gpu="B200:8",
    volumes={VOLUME_MOUNT: volume},
    timeout=24 * 3600,
)
def train(arm: str, groups: str = DATA_DIR + "/groups/v2", tag: str = "", pilot: bool = False, generation: str = "") -> str:
    """One offline-GRPO run for arm 'a' (task score) or 'b' (task score x White Circle pass fraction).

    ``groups`` is a generation directory (what the score step returned) or the groups root, whose ``CURRENT`` pointer
    is resolved once here; ``generation`` pins an id and refuses any other. The run's config copy names the
    resolved arm file and the run records the generation, so both arms can be shown to have trained on one.
    Refuses to start when the report is not from a verified merge (`verified` must be true), when the group report's export digest is not the digest of the export on the Volume, when the
    arm could train on no unequal-reward group once Halo has held out `test_size` of the groups and trimmed the rows
    to equal batches across the 8 DP ranks (`arm_guard.py`), or when the config's `max_prompt_length` /
    `max_completion_length` is not the cap the merge counted against (Halo would truncate silently). After the run it
    compares the newest checkpoint with the V2 export and fails when no parameter changed (`param_check.py`).
    """
    if arm not in ("a", "b"):
        raise ValueError(f"arm must be 'a' or 'b', got {arm!r}")
    import yaml

    sys.path.insert(0, RL_DIR)
    import arm_guard
    import build_groups
    import collect_rollouts
    import param_check
    import train_attempt

    data_dir, resolved = build_groups.resolve_generation(groups)
    if generation and generation != resolved:
        raise SystemExit(f"{groups} resolves to generation {resolved}, not the requested {generation}")
    config = f"{RL_DIR}/config/grpo_arm_{arm}.yaml"
    spec = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    report = json.loads((data_dir / "report.json").read_text(encoding="utf-8"))
    train_attempt.require_verified(report)
    if report.get("generation") != resolved:
        raise SystemExit(f"{data_dir}/report.json is generation {report.get('generation')}, not {resolved}")
    try:
        collect_rollouts.check_export(report.get("export_digest"), MODEL_DIR)
    except collect_rollouts.ManifestMismatch as error:
        raise SystemExit(f"the groups were not built from the export on the Volume: {error}") from error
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
    # The run reads this generation's arm file, through a config copy outside the repository tree: the checked-in arm
    # configs stay the record of the final runs, and only `dataset`, `output_dir` and `run_name` differ.
    suffix = f"-{tag}" if tag else ""
    spec["dataset"] = [str(data_dir / f"arm_{arm}.jsonl")]
    spec["run_name"] = f"grpo-arm-{arm}{suffix}"
    if pilot:
        spec = pilot_spec(spec)
    # The guard runs on the split the run really uses (the pilot holds none out) and before anything is written.
    outlook = arm_guard.check_arm_can_learn(
        report, arm, test_size=spec.get("test_size"), dp=TRAIN_GPUS, batch_size=spec.get("per_device_train_batch_size", 1)
    )
    print(f"arm {arm}: generation {resolved}; worst-case training outlook {outlook}", flush=True)
    # A fresh directory for this attempt: a retry never inherits an earlier attempt's checkpoints, and
    # generation.json (written once the guard has passed, beside Halo's output_dir <attempt>/out, which must stay empty: Halo aborts on a non-empty one) names this attempt's generation and, after the run, checkpoint.
    attempt = train_attempt.new_attempt_dir(f"{DATA_DIR}/runs/grpo-arm-{arm}{suffix}")
    spec["output_dir"] = output_dir = str(train_attempt.output_dir(attempt))
    config = f"/tmp/grpo_arm_{arm}{suffix}-{attempt.name}.yaml"
    Path(config).write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    train_attempt.write_generation(attempt, generation=resolved, groups=str(data_dir), export_digest=report["export_digest"])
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
    train_attempt.bind_checkpoint(attempt, checkpoint)
    print(json.dumps(param_check.require_change(MODEL_DIR, checkpoint, label=f"arm {arm} vs the V2 export")), flush=True)
    volume.commit()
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
    policies: int = 2,
    revision: str = "",
    cases_sha256: str = "",
    active_policies: int = -1,
    generation: str = "",
    rollouts_tag: str = "",
    case_ids: str = "",
    keep_equal_groups: bool = False,
) -> None:
    """Run a step, or every step in order, on the `ft-rl` Volume.

    `--tag` names everything a step writes (unscored rows, White Circle scores and cache, groups, run directories);
    `--rollouts-tag` names the rollouts file the steps read (`rollouts/<rollouts-tag>.jsonl`), by default the same as
    `--tag`. A per-policy scoring pass uses one `--tag` per policy and one `--rollouts-tag` for the shared rollouts.

    `--arm both` trains a then b from one resolved generation; `--generation <id>` pins it when an arm is
    trained alone. `--pilot` uses the 8-case, group-size-4 shakedown: 8 train cases, 4 completions each, and a `pilot` tag on every
    artifact so nothing a full run needs is overwritten. The train case file has to be on the Volume first.
    `--case-ids PATH` selects the first requested IDs in file order. Use a checkout-relative path or an absolute
    path under `/repo` or `/vol`. With no list, the collector samples with `--seed`.

    Memory test: `longest_ids.py` writes the eight longest kept train cases to an ID file, then
    `--step rollouts --pilot --case-ids <ids>` collects them, `--step score --pilot --keep-equal-groups` prices them
    without dropping equal-reward groups, and `--step train --arm both --pilot` trains both arms on that generation;
    pass the same `--tag memtest` to all three so the shakedown artifacts stay.
    """
    if step not in ("rollouts", "score", "train", "all"):
        raise SystemExit(f"--step must be rollouts, score, train or all, got {step!r}")
    if arm not in ("a", "b", "both"):
        raise SystemExit(f"--arm must be a, b or both, got {arm!r}")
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
            "applies no policy filter, so the policy list in each score_wc_*.yaml does not decide it)"
        )
    run_tag = tag or ("pilot" if pilot else "v2")
    rollouts_path = f"{DATA_DIR}/rollouts/{rollouts_tag or run_tag}.jsonl"

    if step in ("rollouts", "all"):
        print(rollouts.remote(cases, rollouts_path, n, group, seed, revision, cases_sha256, case_ids=case_ids))
    if step in ("score", "all"):
        generation_dir = score.remote(
            cases, rollouts_path, run_tag, cases_sha256, active_policies, policies, group, keep_equal_groups
        )
        print(generation_dir)
    elif step == "train":
        generation_dir = groups_generation.remote(f"{DATA_DIR}/groups/{run_tag}")  # resolved once for every arm
    if step in ("train", "all"):
        for one in ("a", "b") if step == "all" or arm == "both" else (arm,):
            print(train.remote(one, generation_dir, run_tag, pilot, generation))


if __name__ == "__main__":
    # `modal run` calls the local entrypoint; this keeps a plain `python modal_app.py` from doing nothing silently.
    print("run with: modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot")
