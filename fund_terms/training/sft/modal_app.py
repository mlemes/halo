"""Modal jobs for LoRA SFT of Nemotron 3.5 Lightning on the fund-terms dataset.

Nothing is deployed and nothing runs when this module is imported. Each stage is
an ephemeral Modal job; results are returned to the local terminal and written to
the volumes.

    modal run fund_terms/training/sft/modal_app.py --stage size --max-length 131072
    modal run fund_terms/training/sft/modal_app.py --stage memtest --max-length 32768
    modal run fund_terms/training/sft/modal_app.py --stage train --max-length 32768 --run-name lora-v1

Each attempt writes its config and ``RUN.json`` to its own directory under
``/checkpoints/_attempts/<run_name>/<attempt-id>/`` (``/checkpoints/memtest/<attempt-id>/``
for the memory test). Halo's ``output_dir`` therefore stays empty when torchrun starts:
Halo refuses a non-empty one (``halo/entrypoints/run_setup.py``), and rerunning the same
run name no longer overwrites the earlier attempt's config or record.

The Halo checkout, including ``scripts/training/sft.py``, lives inside the image.
Set ``HALO_DIR`` when the checkout is mounted somewhere else.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import modal
import yaml

# --- Pinned inputs ---------------------------------------------------------
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# The Halo image sets WORKDIR /workspace (Dockerfile:103); the checkout lives there.
HALO_DIR = os.environ.get("HALO_DIR", "/workspace")
SFT_SCRIPT = f"{HALO_DIR}/scripts/training/sft.py"

DATASET_REPO = "gambitech/whitecircle-halo-finance-2026"
DATASET_REVISION = "7124749721ec586f3cd35d0381e58abe4e3e64ac"
DATASET_PATH = "fund-terms-review/sft-2026-12-06"

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"

LOCAL_DIR = Path(__file__).resolve().parent
CONFIG = LOCAL_DIR / "configs" / "nemotron-3.5-lightning-ep8-lora-fund-terms.yaml"
CONFIG_REMOTE = "/app/config.yaml"
PREPARED_DIR = Path("/data/sft_prepared")
# One directory per attempt: config + RUN.json, never inside Halo's output_dir.
ATTEMPTS_DIR = Path("/checkpoints/_attempts")
MEMTEST_DIR = Path("/checkpoints/memtest")
SPLITS = ("train", "validation")
# Any of these report keys may name the dataset revision prepare_data.py measured; when one is recorded it must be
# DATASET_REVISION, or the split was made from another snapshot than the one the run records.
REPORT_REVISION_KEYS = ("source_revision", "hf_revision", "dataset_revision", "revision")
SECONDS_BETWEEN_MEMORY_SAMPLES = 2.0

# Runs in the container after training: validates the weight index and every shard it names, without a GPU and
# without torch or safetensors (the safetensors header is JSON behind a u64 length). A full reload and a forward
# pass need the 8 GPUs the job holds, so they are not part of this check.
RELOAD_CHECK = """
import json
import pathlib
import struct
import sys

root = pathlib.Path(sys.argv[1])
config_path = root / "config.json"
if not config_path.is_file():
    raise SystemExit(f"missing {config_path}")
config = json.loads(config_path.read_text(encoding="utf-8"))
index = root / "model.safetensors.index.json"
single = root / "model.safetensors"
# A small export is one unsharded file with no index (found in the local tiny-model smoke run); a release-size
# export is sharded and carries the index. Accept both; the single file's tensor names come from its own header.
if index.exists():
    weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
    if not weight_map:
        raise SystemExit(f"{index} lists no tensors")
elif single.is_file():
    weight_map = None
else:
    raise SystemExit(f"missing {index} and {single}")


def shard_tensor_names(path):
    \"\"\"The tensor names a safetensors file holds, read from its header rather than through torch/safetensors.\"\"\"
    size = path.stat().st_size
    with open(path, "rb") as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError(f"{path} is shorter than a safetensors header")
        (header_bytes,) = struct.unpack("<Q", header)
        if header_bytes > size - 8:
            raise ValueError(f"{path} declares a {header_bytes}-byte header but holds {size} bytes")
        header_json = handle.read(header_bytes)
    names = set(json.loads(header_json.decode("utf-8")))
    names.discard("__metadata__")
    return names


if weight_map is None:
    weight_map = {name: single.name for name in shard_tensor_names(single)}
    if not weight_map:
        raise SystemExit(f"{single} holds no tensors")

shard_tensors = {}
for shard in sorted(set(weight_map.values())):
    path = root / shard
    if not path.is_file():
        raise SystemExit(f"{index} names {shard}, which is not in the checkpoint")
    try:
        names = shard_tensor_names(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"could not read {path}: {exc}")
    if not names:
        raise SystemExit(f"{path} holds no tensors")
    expected = {name for name, where in weight_map.items() if where == shard}
    missing = sorted(expected - names)
    if missing:
        raise SystemExit(f"{path} is missing {len(missing)} tensors the index maps to it: {missing[:5]}")
    shard_tensors[shard] = len(names)
print(json.dumps({"model_type": config.get("model_type"), "tensors": len(weight_map),
                  "shards": len(shard_tensors), "shard_tensors": shard_tensors}, sort_keys=True))
"""

app = modal.App("ft-nemotron-sft")

checkpoints = modal.Volume.from_name("ft-sft-checkpoints", create_if_missing=True)
data = modal.Volume.from_name("ft-sft-data", create_if_missing=True)
cache_volume = modal.Volume.from_name("ft-hf-cache", create_if_missing=True)

VOLUMES = {
    "/checkpoints": checkpoints,
    "/data": data,
    "/root/.cache/huggingface": cache_volume,
}
SECRETS = [modal.Secret.from_name("huggingface"), modal.Secret.from_name("wandb")]

# Pinned to the training image's own versions (uv.lock: datasets 587, tokenizers 2967, transformers 3090,
# huggingface-hub 1313, jinja2 1360): token counts and the written Arrow tree are compared against what the GPU
# image reads, so an unpinned CPU image would size the data with another tokenizer or writer.
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface_hub==1.33.0",
        "transformers==5.24.1",
        "jinja2==3.1.6",
        "tokenizers==0.23.1",
        "datasets==5.0.1",
    )
    .add_local_file(str(LOCAL_DIR / "prepare_data.py"), "/app/prepare_data.py", copy=True)
)
gpu_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .add_local_dir(str(LOCAL_DIR), "/app/sft", copy=False)
)
# The config is also inside /app/sft/configs; this puts it at a stable path.
if CONFIG.exists():
    gpu_image = gpu_image.add_local_file(str(CONFIG), CONFIG_REMOTE, copy=False)


# --- Pure helpers ----------------------------------------------------------
def derive_config(base: dict | str, overrides: dict) -> dict:
    """Return a deep copy of ``base`` (a mapping or a YAML path) with ``overrides`` applied."""
    import copy
    import pathlib

    import yaml

    if not isinstance(base, dict):
        base = yaml.safe_load(pathlib.Path(base).read_text(encoding="utf-8"))
    merged = copy.deepcopy(base)
    merged.update(copy.deepcopy(overrides))
    return merged


def _config_path() -> Path:
    for path in (Path(CONFIG_REMOTE), Path("/app/sft/configs") / CONFIG.name):
        if path.exists():
            return path
    raise FileNotFoundError(f"training config not found in the image; expected {CONFIG.name}")


def validate_run_name(run_name: str) -> str:
    """One directory name under ``/checkpoints``: no separator, no dot entry, no leading ``_`` (attempt metadata)."""
    if not isinstance(run_name, str) or not run_name:
        raise ValueError("run_name must be a non-empty string")
    if Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError(f"run_name {run_name!r} is not a single directory name")
    if run_name.startswith("_"):
        raise ValueError(f"run_name {run_name!r} starts with '_', which /checkpoints reserves for attempt records")
    return run_name


def new_attempt_id() -> str:
    """A UTC timestamp plus a random suffix, so two attempts started in the same second stay apart."""
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"


def attempt_dir(root: Path | str, attempt_id: str) -> Path:
    """``root/<attempt_id>`` for one attempt's config and RUN.json; refuses an id that is not a single name."""
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError("attempt id must be a non-empty string")
    if Path(attempt_id).name != attempt_id or attempt_id in (".", ".."):
        raise ValueError(f"attempt id {attempt_id!r} is not a single directory name")
    return Path(root) / attempt_id


def require_empty_output_dir(run_dir: Path | str, resume: str = "") -> None:
    """Refuse a fresh run into a non-empty ``output_dir``: Halo's own guard (halo/entrypoints/run_setup.py) would
    abort after the processes are up, and a stale checkpoint would be resumed over by accident. A resume into the
    same directory is what ``resume_from_checkpoint`` is for, so it passes."""
    run_dir = Path(run_dir)
    if resume:
        return
    if run_dir.exists():
        contents = sorted(path.name for path in run_dir.iterdir())
        if contents:
            raise ValueError(
                f"{run_dir} already holds {contents[:5]}{'...' if len(contents) > 5 else ''}; Halo refuses a fresh "
                f"run there. Pass a new --run-name, or --resume checkpoint-<step> to continue that run."
            )


def memtest_config(base: dict | str, prepared: Path | str, max_length: int, steps: int, run_dir: Path | str) -> dict:
    """The base recipe with the memory test's overrides: this attempt's own output dir and a few steps at that width."""
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    return derive_config(
        base,
        {
            "dataset": [str(prepared)],
            "model_revision": MODEL_REVISION,
            "max_length": max_length,
            "max_steps": steps,
            "output_dir": str(run_dir),
            "eval_strategy": "no",
            "save_steps": steps,
            "save_total_limit": 1,
            # EfficiencyCallback, which sets include_num_input_tokens_seen='all': step time and tokens/s land in the
            # checkpoint's trainer_state.json instead of only on the console.
            "enable_efficiency_metrics": True,
            "report_to": "none",
        },
    )


def train_config(
    base: dict | str,
    prepared: Path | str,
    max_length: int,
    run_name: str,
    run_dir: Path | str,
    resume: str = "",
) -> dict:
    """The base recipe with the run's dataset, width, name and output dir; ``resume`` continues a checkpoint."""
    overrides = {
        "dataset": [str(prepared)],
        "model_revision": MODEL_REVISION,
        "max_length": max_length,
        "output_dir": str(run_dir),
        "run_name": run_name,
    }
    if resume:
        overrides["resume_from_checkpoint"] = resume
    return derive_config(base, overrides)


def prepared_dataset_info(max_length: int, exact: bool = False, prepared_dir: Path | str | None = None) -> dict:
    """Verify the prepared split on the volume and return what a run records about it.

    The report and the ``hf_dataset`` tree are one write (``prepare_data.py``): the preparation id in the tree's
    ``preparation_id.txt`` must be the report's, the report's split hashes must be the files beside the tree, and a
    recorded source revision must be the pinned ``DATASET_REVISION``. Anything else means the report describes other
    rows than the ones Halo will train on.
    """
    prepared_dir = Path(PREPARED_DIR if prepared_dir is None else prepared_dir)
    hf_dataset = prepared_dir / "hf_dataset"
    if not hf_dataset.is_dir():
        raise FileNotFoundError(
            f"Prepared dataset {hf_dataset} is missing; run "
            "`modal run fund_terms/training/sft/modal_app.py --stage size` first "
            "(it writes the kept JSONL files and hf_dataset under /data/sft_prepared)."
        )
    report_file = prepared_dir / "length_report.json"
    if not report_file.is_file():
        raise FileNotFoundError(f"{report_file} is missing; rerun `--stage size`.")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if "limit" in report:
        raise ValueError("the prepared data came from a --limit run (partial); rerun `--stage size` without --limit.")
    if report.get("hf_dataset") is not True:
        raise ValueError(
            f"{report_file} does not record hf_dataset: true, so the DatasetDict was not saved with those rows; "
            "rerun `--stage size` without --no-save-to-disk."
        )
    preparation_id = report.get("preparation_id")
    if not isinstance(preparation_id, str) or not preparation_id:
        raise ValueError(f"{report_file} records no preparation_id; rerun `--stage size` with this checkout.")
    marker = hf_dataset / "preparation_id.txt"
    if not marker.is_file():
        raise FileNotFoundError(f"{marker} is missing, so {hf_dataset} was not written with the report.")
    written_by = marker.read_text(encoding="utf-8").strip()
    if written_by != preparation_id:
        raise ValueError(
            f"{hf_dataset} was written by preparation {written_by!r} but {report_file} records "
            f"{preparation_id!r}: the tree and the report are from different runs; rerun `--stage size`."
        )
    recorded_revision = next((report[key] for key in REPORT_REVISION_KEYS if report.get(key)), None)
    if recorded_revision is not None and recorded_revision != DATASET_REVISION:
        raise ValueError(
            f"the prepared data was measured from revision {recorded_revision}, not the pinned {DATASET_REVISION}; "
            "rerun `--stage size`."
        )
    expected = report.get("split_sha256")
    if not isinstance(expected, dict) or any(split not in expected for split in SPLITS):
        raise ValueError(f"{report_file} records no split_sha256 for {SPLITS}; rerun `--stage size`.")
    observed = {}
    for split in SPLITS:
        path = prepared_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; rerun `--stage size`.")
        observed[split] = _sha256(path)
        if observed[split] != expected[split]:
            raise ValueError(
                f"{path} is {observed[split]} but {report_file} records {expected[split]} for it: the rows changed "
                "after they were measured; rerun `--stage size`."
            )
    prepared_max = int(report["max_length"])
    if (exact and prepared_max != max_length) or prepared_max < max_length:
        raise ValueError(
            f"prepared data was filtered at max_length={prepared_max}, run wants {max_length}; "
            f"rerun `--stage size --max-length {max_length}` so the dropped cases are recorded."
        )
    return {
        "hf_dataset": str(hf_dataset),
        "preparation_id": preparation_id,
        "split_sha256": observed,
        "prepared_max_length": prepared_max,
        "source_revision": recorded_revision or "unavailable",
        "report": report,
    }


def _write_config(path: Path, config: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _drop_dropped(value):
    if isinstance(value, dict):
        return {key: _drop_dropped(item) for key, item in value.items() if key != "dropped"}
    if isinstance(value, list):
        return [_drop_dropped(item) for item in value]
    return value


def _sample_memory(samples: list[list[int]], stop: threading.Event) -> None:
    command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    while not stop.is_set():
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            values = [int(row.strip()) for row in result.stdout.splitlines() if row.strip()]
            if values:
                samples.append(values)
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
        stop.wait(SECONDS_BETWEEN_MEMORY_SAMPLES)


def peak_memory_per_rank(samples: list[list[int]]) -> dict:
    """Each local rank's peak ``memory.used`` in MiB, or why there is none.

    One process polls nvidia-smi, which lists every visible GPU in CUDA device order, so column ``i`` is local rank
    ``i``. An empty sample list is reported as unavailable with its reason, never as an empty per-rank list.
    """
    if not samples:
        return {
            "mib": "unavailable",
            "reason": f"nvidia-smi returned no usable sample (missing, or every {SECONDS_BETWEEN_MEMORY_SAMPLES:g} s "
            "poll failed); the run may also have been shorter than one poll",
        }
    width = min(len(row) for row in samples)
    peaks = {"mib": [max(row[index] for row in samples) for index in range(width)]}
    if len({len(row) for row in samples}) > 1:
        # A shorter row means a poll saw fewer GPUs than another; the peaks then understate the dropped columns.
        peaks["reason"] = "some polls listed fewer GPUs than others, so the columns are a lower bound"
    return peaks


def _run_torchrun(config: Path) -> int:
    if not Path(SFT_SCRIPT).is_file():
        raise FileNotFoundError(f"{SFT_SCRIPT} not found in the image; set HALO_DIR.")
    command = ["torchrun", "--nproc_per_node=8", SFT_SCRIPT, str(config)]
    print("running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return 0


def _last_checkpoint(run_dir: Path) -> Path:
    checkpoints_found = [path for path in run_dir.glob("checkpoint-*") if path.is_dir()]
    if checkpoints_found:
        return max(checkpoints_found, key=lambda path: int(path.name.rsplit("-", 1)[-1]))
    if (run_dir / "config.json").exists():
        return run_dir
    raise FileNotFoundError(f"no saved checkpoint under {run_dir}")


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
            losses[int(entry["step"])] = float(entry["eval_loss"])
        except (KeyError, TypeError, ValueError):
            continue
    return losses


def select_best_checkpoint(run_dir: Path | str) -> dict:
    """The lowest evaluation loss Halo logged, and the checkpoint that holds those weights.

    Selection happens here, after the run: Halo refuses ``load_best_model_at_end`` for a merged EP LoRA checkpoint
    (halo/trainers/construction/trainer_rules.py, halo/checkpoint/parallel/resume_weights.py), so the trainer keeps
    the last step and this reads ``eval_loss`` out of each saved ``trainer_state.json``.
    """
    run_dir = Path(run_dir)
    saved = sorted(
        (int(path.name.rsplit("-", 1)[-1]), path) for path in run_dir.glob("checkpoint-*") if path.is_dir()
    )
    if not saved:
        return {"best_step": None, "best_checkpoint": None, "reason": f"no checkpoint-* under {run_dir}"}
    last = saved[-1][1]
    losses = eval_loss_history(read_trainer_state(last).get("log_history"))
    if not losses:
        return {
            "best_step": None,
            "best_checkpoint": None,
            "reason": f"{last / 'trainer_state.json'} holds no eval_loss (was eval_strategy off?)",
        }
    best_step = min(losses, key=lambda step: (losses[step], step))
    result = {
        "best_step": best_step,
        "best_eval_loss": losses[best_step],
        "eval_loss_by_step": {str(step): loss for step, loss in sorted(losses.items())},
        "saved_steps": [step for step, _ in saved],
        "best_checkpoint": str(run_dir / f"checkpoint-{best_step}") if best_step in dict(saved) else None,
    }
    if result["best_checkpoint"] is None:
        result["reason"] = (
            f"the best evaluation is step {best_step}, which has no saved checkpoint; raise save_total_limit or "
            "save at every eval step"
        )
    return result


def last_global_step(run_dir: Path | str) -> int | None:
    """``global_step`` of the newest checkpoint: how far the run got, resumed or not."""
    try:
        return int(read_trainer_state(_last_checkpoint(Path(run_dir))).get("global_step"))
    except (FileNotFoundError, TypeError, ValueError):
        return None


def efficiency_summary(history: list | None) -> dict:
    """Step time and tokens/s Halo's EfficiencyCallback logged, or why they are missing.

    ``enable_efficiency_metrics`` sets ``include_num_input_tokens_seen='all'`` and logs into the trainer state; the
    callback skips the first two completed steps as warm-up (halo/callbacks/efficiency.py:217), so a run of two steps
    logs nothing.
    """
    logged = [entry for entry in history or [] if isinstance(entry, dict) and "avg_tokens_per_second" in entry]
    if not logged:
        return {
            "tokens_per_second": "unavailable",
            "step_time_seconds": "unavailable",
            "reason": "trainer_state.json holds no EfficiencyCallback entry: the run was shorter than its two warm-up "
            "steps, or enable_efficiency_metrics is off",
        }
    last = logged[-1]
    summary = {
        "tokens_per_second": last.get("avg_tokens_per_second"),
        "step_time_seconds": last.get("avg_step_time_seconds"),
        "logged_steps": len(logged),
        "source": "Halo EfficiencyCallback: cluster tokens/s over the padding-excluded tokens it counts",
    }
    if "training_peak_allocated_gb" in last:
        summary["training_peak_allocated_gb"] = last["training_peak_allocated_gb"]
    return summary


def sequence_width_check(report: dict, max_length: int, per_device_batch_size: int = 1) -> dict:
    """What width the trial processes, from the prepared lengths and the packing width.

    Halo fills every packed row to ``seq_length`` and the packing collator flattens one rank's micro-batch into a
    single ``[1, batch * seq_length]`` row (halo/data/collators/packing.py), while the training loop logs attended,
    padding-excluded tokens only. No processed batch's width is therefore readable after a run, so this checks the
    inputs instead: the measured rows fit the ceiling, and it records the width the config implies. Whether that width
    was really processed stays unverified until the GPU run's memory number is read.
    """
    measured = (report.get("report") or {}).get("overall") or {}
    dropped = report.get("dropped") or {}
    dropped_rows = sum(len(rows) for rows in dropped.values())
    longest = measured.get("max")
    if dropped_rows == 0 and isinstance(longest, int) and longest > max_length:
        raise ValueError(
            f"the prepared rows reach {longest} tokens but max_length is {max_length}: Halo would pack a wider row "
            f"than the run declares; rerun `--stage size --max-length {max_length}`."
        )
    return {
        "declared_max_length": max_length,
        "packed_row_width": max_length,
        "processed_width_per_rank": per_device_batch_size * max_length,
        "longest_measured_tokens": longest if longest is not None else "unavailable",
        "rows_dropped_over_ceiling": dropped_rows,
        "observed": "unavailable",
        "reason": "no processed batch's width is recorded: the packing collator flattens a rank's micro-batch to one "
        "[1, batch * seq_length] row and the loop logs attended tokens, so only the GPU run's memory number checks "
        "that the declared width was processed",
    }


# --- Jobs ------------------------------------------------------------------
@app.function(
    image=cpu_image,
    cpu=8,
    memory=32768,
    timeout=6 * 3600,
    volumes={"/data": data, "/root/.cache/huggingface": cache_volume},
    secrets=SECRETS,
)
def size_dataset(max_length: int = 131072, limit: int = 0) -> dict:
    """Tokenize the training split on CPU, report its length distribution and write the training data.

    The stage writes the kept ``train.jsonl``/``validation.jsonl``, the length report and the
    ``hf_dataset`` DatasetDict to ``/data/sft_prepared``, all under one preparation id. Rerunning with the final
    ``max_length`` (after the memory test picks it) therefore rewrites that data in place; the report stays at
    ``/data/sft_prepared/length_report.json``, and ``memtest``/``train`` verify the id, the split hashes and the
    revision before they use it.
    """
    sys.path.insert(0, "/app")
    import prepare_data

    out = str(PREPARED_DIR)
    report = str(PREPARED_DIR / "length_report.json")
    argv = [
        "--source", "hf",
        "--out", out,
        "--report", report,
        "--max-length", str(max_length),
        "--tokenizer", MODEL,
        "--tokenizer-revision", MODEL_REVISION,
        "--hf-revision", DATASET_REVISION,
    ]
    if limit:
        argv += ["--limit", str(limit)]
    returncode = prepare_data.main(argv)
    if returncode:
        raise RuntimeError(f"prepare_data exited with {returncode}")

    data.commit()
    payload = json.loads(Path(report).read_text(encoding="utf-8"))
    summary = {"overall": _drop_dropped(payload.get("overall", payload))}
    if "groups" in payload:
        summary["groups"] = _drop_dropped(payload["groups"])
    summary["preparation_id"] = payload.get("preparation_id", "unavailable")
    return summary


@app.function(
    image=gpu_image,
    gpu="H200:8",
    timeout=2 * 3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def memory_test(max_length: int, steps: int = 4) -> dict:
    """Run a few SFT steps at ``max_length`` in this attempt's own directory, sample GPU memory and reload the
    checkpoint.

    ``steps`` defaults to 4 because EfficiencyCallback skips the first two completed steps as warm-up; three steps
    leave one logged step with a step time and a token rate.
    """
    info = prepared_dataset_info(max_length)
    prepared = info["hf_dataset"]
    attempt_id = new_attempt_id()
    attempt = attempt_dir(MEMTEST_DIR, attempt_id)
    config_path = attempt / "config.yaml"
    run_dir = attempt / "run"
    config = memtest_config(_config_path(), prepared, max_length, steps, run_dir)
    started = time.monotonic()
    config_path = _write_config(config_path, config)

    samples: list[list[int]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_memory, args=(samples, stop), daemon=True)
    train_started = time.monotonic()
    sampler.start()
    try:
        _run_torchrun(config_path)
    finally:
        stop.set()
        sampler.join(timeout=10)
    train_seconds = time.monotonic() - train_started

    checkpoint = _last_checkpoint(run_dir)
    reload_started = time.monotonic()
    reload = subprocess.run(
        [sys.executable, "-c", RELOAD_CHECK, str(checkpoint)],
        capture_output=True, text=True, check=True,
    )
    reload_seconds = time.monotonic() - reload_started
    print(reload.stdout, flush=True)

    checkpoints.commit()
    data.commit()
    return {
        "attempt": str(attempt),
        "config": str(config_path),
        "output_dir": str(run_dir),
        "preparation_id": info["preparation_id"],
        "split_sha256": info["split_sha256"],
        "train_wall_seconds": train_seconds,
        "train_wall_seconds_covers": "torchrun from dataset preparation through the checkpoint write; the reload is "
        "timed separately",
        "reload_seconds": reload_seconds,
        "total_wall_seconds": time.monotonic() - started,
        "billed_seconds": {
            "seconds": "unavailable",
            "reason": "Modal's billed time for the call is not visible from inside the container",
        },
        "peak_mem_mib_per_rank": peak_memory_per_rank(samples),
        "efficiency": efficiency_summary(read_trainer_state(checkpoint).get("log_history")),
        "sequence_width": sequence_width_check(info["report"], max_length, config.get("per_device_train_batch_size", 1)),
        "checkpoint_files": sorted(str(path) for path in checkpoint.iterdir()),
        "returncode": 0,
    }


@app.function(
    image=gpu_image,
    gpu="H200:8",
    timeout=24 * 3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def train(max_length: int, run_name: str, resume: str = "") -> dict:
    """Run the full LoRA SFT and record the run manifest in the attempt's own directory."""
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if max_length == 16384 and not run_name.startswith("smoke"):
        raise ValueError(
            "max_length is still the placeholder 16384; set the measured sequence length "
            "or use a run_name that starts with 'smoke'"
        )
    validate_run_name(run_name)

    info = prepared_dataset_info(max_length, exact=True)
    prepared = info["hf_dataset"]
    run_dir = Path("/checkpoints") / run_name
    # Halo's output_dir is written by Halo alone: it starts absent or empty, and every file of ours lives in the
    # attempt directory beside it.
    require_empty_output_dir(run_dir, resume)
    attempt_id = new_attempt_id()
    attempt = attempt_dir(ATTEMPTS_DIR / run_name, attempt_id)
    config = train_config(_config_path(), prepared, max_length, run_name, run_dir, resume)
    config_path = _write_config(attempt / "config.yaml", config)

    run_info = {
        "attempt_id": attempt_id,
        "attempt_dir": str(attempt),
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "seed": config.get("seed", 0),
        "dataset_revision": DATASET_REVISION,
        "source_revision": info["source_revision"],
        "preparation_id": info["preparation_id"],
        "split_sha256": info["split_sha256"],
        "model_revision": MODEL_REVISION,
        "max_length": max_length,
        "run_name": run_name,
        "output_dir": str(run_dir),
        "resume_from_checkpoint": resume,
        "image": HALO_IMAGE,
        # Resolving the tag to a digest needs the registry API, which the container does not get to call.
        "image_digest": "unavailable",
        "image_digest_reason": "the registry digest is not resolvable from inside the job; HALO_IMAGE is the tag it ran",
        "completed": False,
        "completed_global_step": None,
        "best_checkpoint": None,
        # Selection is outside the trainer: Halo refuses load_best_model_at_end for a merged EP LoRA checkpoint, so
        # the last weights are what the run ends with and the best eval step is read from trainer_state.json here.
    }
    try:
        _run_torchrun(config_path)
        run_info["completed"] = True
        run_info["best_checkpoint"] = select_best_checkpoint(run_dir)
    finally:
        step = last_global_step(run_dir)
        run_info["completed_global_step"] = step if step is not None else "unavailable"
        (attempt / "RUN.json").write_text(json.dumps(run_info, indent=2, sort_keys=True), encoding="utf-8")
        checkpoints.commit()
        data.commit()
    return run_info


@app.local_entrypoint()
def main(stage: str, max_length: int = 0, run_name: str = "", limit: int = 0, resume: str = "") -> None:
    """Dispatch one stage from the local terminal."""
    if stage == "size":
        result = size_dataset.remote(max_length=max_length or 131072, limit=limit)
    elif stage == "memtest":
        if max_length <= 0:
            raise SystemExit("--max-length is required for the memtest stage")
        result = memory_test.remote(max_length=max_length)
    elif stage == "train":
        if max_length <= 0:
            raise SystemExit("--max-length is required for the train stage")
        if not run_name:
            raise SystemExit("--run-name is required for the train stage")
        result = train.remote(max_length=max_length, run_name=run_name, resume=resume)
    else:
        raise SystemExit(f"unknown stage {stage!r}; choose size, memtest or train")
    print(json.dumps(result, indent=2, sort_keys=True))
