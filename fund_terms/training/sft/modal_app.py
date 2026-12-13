"""Modal jobs for LoRA SFT of Nemotron 3.5 Lightning on the fund-terms dataset.

Nothing is deployed and nothing runs when this module is imported. Each stage is
an ephemeral Modal job; results are returned to the local terminal and written to
the volumes.

    modal run fund_terms/training/sft/modal_app.py --stage size --max-length 131072
    modal run fund_terms/training/sft/modal_app.py --stage size --max-length 32768     # the memtest's own width
    modal run fund_terms/training/sft/modal_app.py --stage memtest --max-length 32768
    modal run fund_terms/training/sft/modal_app.py --stage train --max-length 32768 --run-name lora-v1

Each attempt writes its config and ``RUN.json`` to its own directory under
``/checkpoints/_attempts/<run_name>/<attempt-id>/`` (``/checkpoints/memtest/<attempt-id>/``
for the memory test). Halo's ``output_dir`` therefore stays empty when torchrun starts:
Halo refuses a non-empty one (``halo/entrypoints/run_setup.py``), and rerunning the same
run name no longer overwrites the earlier attempt's config or record.

The memtest and train stages read every row in the prepared data, so the data must have been prepared at a ceiling no
wider than the width under test (rows above it are dropped and recorded); the memtest checks that before it starts
the 8 GPUs, not after.

The Halo checkout, including ``scripts/training/sft.py``, lives inside the image.
Set ``HALO_DIR`` when the checkout is mounted somewhere else.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import modal
import yaml

if __package__:
    from . import audited as audited_release
    from .recipe import (
        TORCHRUN_ENV,
        committed_checkpoints,
        derive_config,
        read_trainer_state,
        select_best_checkpoint,
        train_config,
    )
    from .recipe import (
        eval_loss_history as eval_loss_history,
    )
else:
    import audited as audited_release
    from recipe import (
        TORCHRUN_ENV,
        committed_checkpoints,
        derive_config,
        read_trainer_state,
        select_best_checkpoint,
        train_config,
    )
    from recipe import (
        eval_loss_history as eval_loss_history,
    )

# --- Pinned inputs ---------------------------------------------------------
# 8xH200 ran out of memory at 131,072 and 98,304 (memtests of 2026-12-08: about 136 of 140 GiB allocated per GPU in
# the Mamba scan's backward recompute); B200 has about 180 GiB per GPU. Blackwell needs Halo's Blackwell image.
# Pinned by digest: the tag blackwell-1.3.0 resolved to this digest on 2026-12-08 (registry HTTP API, image built
# 2026-12-01). Run lora-v1 recorded only the tag, so its digest is inferred from that build date.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
GPU = "B200:8"
# The Halo image sets WORKDIR /workspace (Dockerfile:103); the checkout lives there.
HALO_DIR = os.environ.get("HALO_DIR", "/workspace")
SFT_SCRIPT = f"{HALO_DIR}/scripts/training/sft.py"

DATASET_REPO = "gambitech/whitecircle-halo-finance-2026"
DATASET_REVISION = "4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b"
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
# (the safetensors header is JSON behind a u64 length; every tensor's offsets must tile the payload, so a truncated
# shard fails here). Each shard is also opened with safetensors' own ``safe_open`` on CPU, which checks every tensor's
# dtype x shape byte size against its offsets, and its tensor names must be the header's; there is no fallback if
# safetensors is missing, since the job runs in the Halo image that ships it. A full reload and a forward
# pass need the 8 GPUs the job holds, so they are not part of this check.
RELOAD_CHECK = """
import json
import math
import pathlib
import struct
import sys

from safetensors import safe_open

DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
               "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
declared = {}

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
    if len(header_json) != header_bytes:
        raise ValueError(f"{path} ends inside its header")
    header = json.loads(header_json.decode("utf-8"))
    header.pop("__metadata__", None)
    # The payload must be exactly what the tensors' offsets cover: a file cut short (or padded) after its header still
    # has a valid header, which is all a header-only read would see. This is what safetensors' own open checks.
    payload = size - 8 - header_bytes
    spans = []
    for name, info in header.items():
        try:
            begin, end = info["data_offsets"]
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{path}: tensor {name} has no data_offsets")
        if not (0 <= begin <= end <= payload):
            raise ValueError(f"{path}: tensor {name} spans bytes {begin}-{end} but the payload holds {payload}")
        spans.append((begin, end))
        declared.setdefault(path, {})[name] = (begin, end)
    covered = 0
    for begin, end in sorted(spans):
        if begin != covered:
            raise ValueError(f"{path}: payload has a gap or overlap at byte {covered}")
        covered = end
    if covered != payload:
        raise ValueError(f"{path}: tensors cover {covered} bytes but the payload holds {payload}")
    return set(header)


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
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            opened = set(handle.keys())
            for name in opened:
                piece = handle.get_slice(name)
                expected_bytes = DTYPE_BYTES[piece.get_dtype()] * math.prod(piece.get_shape())
                begin, end = declared[path][name]
                if end - begin != expected_bytes:
                    raise ValueError(f"tensor {name} is {piece.get_dtype()}{piece.get_shape()} ({expected_bytes} bytes) "
                                     f"but spans {end - begin}")
    except Exception as exc:
        raise SystemExit(f"safetensors cannot open {path}: {exc}")
    if opened != names:
        raise SystemExit(f"{path}: safetensors lists other tensors than its header")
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
# HF_TOKEN loads the pinned model and writes the Trackio dashboard (report_to: trackio in the config).
def _secrets():
    # Set on the launch host when the private dataset is already staged.
    if os.environ.get("FT_SFT_STAGED") == "1":
        # The worker imports this module again. Give both sides the same dependency graph.
        return [modal.Secret.from_dict({"FT_SFT_STAGED": "1"})]
    return [modal.Secret.from_name("huggingface")]


SECRETS = _secrets()
# The first memtest at 131,072 (2026-12-08, attempt 20261208T023828Z-246e6863) ran out of memory in the backward
# recompute of a Mamba layer's fp32 chunk scan, with 5-14 GiB per GPU reserved but unallocated. Halo's docs set
# expandable segments on an EP run only to fit (agent-docs/reference/configuration-reference.md, about 1.5% slower).

# The evaluation split is a fixed 300-case subset of the fitting validation rows (per-country shares), chosen on
# 2026-12-08 to cut evaluation cost about 78% at the same eval_steps; `--eval-cases 0` keeps every validation row.
EVAL_CASES = 300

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
    .add_local_file(str(LOCAL_DIR / "prepare_data.py"), "/root/prepare_data.py", copy=True)
    .add_local_file(str(LOCAL_DIR / "audited.py"), "/root/audited.py", copy=True)
    .add_local_file(str(LOCAL_DIR / "recipe.py"), "/root/recipe.py", copy=True)
)
gpu_image = (
    modal.Image.from_registry(HALO_IMAGE)
    # Nothing is installed into the public image: Trackio is installed at run time (see _runtime_packages), so the
    # image is the released one and the patch needs no rebuild or restart.
    .add_local_dir(str(LOCAL_DIR), "/app/sft", copy=False)
    # Modal imports modal_app.py from /root in the worker.
    .add_local_file(str(LOCAL_DIR / "audited.py"), "/root/audited.py", copy=False)
    .add_local_file(str(LOCAL_DIR / "recipe.py"), "/root/recipe.py", copy=False)
)
# The config is also inside /app/sft/configs; this puts it at a stable path.
if CONFIG.exists():
    gpu_image = gpu_image.add_local_file(str(CONFIG), CONFIG_REMOTE, copy=False)


# --- Pure helpers ----------------------------------------------------------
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


def resolve_resume(run_dir: Path | str, resume: str) -> str:
    """The checkpoint directory ``--resume`` names, as an absolute path under ``run_dir``.

    Every attempt writes its own ``<run_dir>/<attempt-id>/`` output directory, so the source is named explicitly as
    ``<attempt-id>/checkpoint-25`` (a bare ``checkpoint-25`` directly under ``run_dir`` is still read, for runs made
    before attempts had their own directory). It is taken relative to the run's directory, not to the job's working
    directory; a path must lie inside ``run_dir``. The checkpoint has to be complete (a ``trainer_state.json`` beside
    its weights)."""
    if not resume:
        return ""
    run_dir = Path(run_dir).resolve()
    path = Path(resume)
    path = (path if path.is_absolute() else run_dir / path).resolve()
    inside = path.parent == run_dir or (path.parent.parent == run_dir and path.parent.name not in ("", ".", ".."))
    if not inside or not path.name.startswith("checkpoint-") or not path.name[len("checkpoint-"):].isdigit():
        raise ValueError(f"--resume {resume!r} must be <attempt-id>/checkpoint-<step> inside {run_dir}")
    if not path.is_dir():
        raise FileNotFoundError(f"{path} does not exist; --resume continues a checkpoint of the same --run-name")
    if not (path / "trainer_state.json").is_file():
        raise FileNotFoundError(f"{path} has no trainer_state.json, so it is not a complete checkpoint")
    return str(path)


def acquire_run_lock(attempts_root: Path | str, attempt_id: str) -> Path:
    """Claim a run name for one attempt with an exclusive ACTIVE file in its attempt directory.

    Two jobs on one ``--run-name`` would share ``/checkpoints/<run>``; the second finds ACTIVE and stops. The lock is
    released when the attempt ends; one left by a killed container names its attempt so it can be deleted by hand.
    Volume writes reach another container only on ``commit``/``reload``, so this narrows the race, not closes it. What
    a lost race can no longer do is corrupt a checkpoint: each attempt trains into its own output directory, so two
    attempts that both got past the lock write side by side and the later one is found by its RUN.json. What remains
    is duplicated GPU time and two competing results for one run name; the operator picks one via ``--resume``."""
    attempts_root = Path(attempts_root)
    attempts_root.mkdir(parents=True, exist_ok=True)
    lock = attempts_root / "ACTIVE"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        holder = lock.read_text(encoding="utf-8").strip() if lock.is_file() else "unknown"
        raise ValueError(
            f"{lock} says attempt {holder} is using this run name; wait for it, or delete that file if that attempt "
            "was killed"
        ) from None
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(attempt_id + "\n")
    return lock


def release_run_lock(lock: Path | str) -> None:
    Path(lock).unlink(missing_ok=True)


def prepared_dataset_info(
    max_length: int, exact: bool = False, prepared_dir: Path | str | None = None, audited: bool = False
) -> dict:
    """Verify the prepared split on the volume and return what a run records about it.

    The report and the ``hf_dataset`` tree are one write (``prepare_data.py``): the preparation id in the tree's
    ``preparation_id.txt`` must be the report's, the report's split hashes must be the files beside the tree, and a
    recorded source revision must be the pinned ``DATASET_REVISION``. Anything else means the report describes other
    rows than the ones Halo will train on.
    """
    if audited:
        audited_release.validate_settings(max_length)
    if prepared_dir is None:
        prepared_dir = audited_release.PREPARED_DIR if audited else PREPARED_DIR
    prepared_dir = Path(prepared_dir)
    size_command = "--stage size --audited" if audited else "--stage size"
    dataset_revision = audited_release.DATASET_REVISION if audited else DATASET_REVISION
    hf_dataset = prepared_dir / "hf_dataset"
    if not hf_dataset.is_dir():
        raise FileNotFoundError(
            f"Prepared dataset {hf_dataset} is missing; run "
            f"`modal run fund_terms/training/sft/modal_app.py {size_command}` first."
        )
    report_file = prepared_dir / "length_report.json"
    if not report_file.is_file():
        raise FileNotFoundError(f"{report_file} is missing; rerun `{size_command}`.")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    if "limit" in report:
        raise ValueError(f"the prepared data came from a --limit run (partial); rerun `{size_command}` without --limit.")
    if report.get("hf_dataset") is not True:
        raise ValueError(
            f"{report_file} does not record hf_dataset: true, so the DatasetDict was not saved with those rows; "
            f"rerun `{size_command}` without --no-save-to-disk."
        )
    preparation_id = report.get("preparation_id")
    if not isinstance(preparation_id, str) or not preparation_id:
        raise ValueError(f"{report_file} records no preparation_id; rerun `{size_command}` with this checkout.")
    marker = hf_dataset / "preparation_id.txt"
    if not marker.is_file():
        raise FileNotFoundError(f"{marker} is missing, so {hf_dataset} was not written with the report.")
    written_by = marker.read_text(encoding="utf-8").strip()
    if written_by != preparation_id:
        raise ValueError(
            f"{hf_dataset} was written by preparation {written_by!r} but {report_file} records "
            f"{preparation_id!r}: the tree and the report are from different runs; rerun `{size_command}`."
        )
    recorded_revision = next((report[key] for key in REPORT_REVISION_KEYS if report.get(key)), None)
    if recorded_revision is None:
        raise ValueError(
            f"{report_file} records no source revision, so the run could not claim the pinned {dataset_revision}; "
            f"rerun `{size_command}` with this checkout."
        )
    if recorded_revision != dataset_revision:
        raise ValueError(
            f"the prepared data was measured from revision {recorded_revision}, not the pinned {dataset_revision}; "
            f"rerun `{size_command}`."
        )
    expected = report.get("split_sha256")
    if not isinstance(expected, dict) or any(split not in expected for split in SPLITS):
        raise ValueError(f"{report_file} records no split_sha256 for {SPLITS}; rerun `{size_command}`.")
    if audited:
        _verify_audited_report(report, report_file)
    observed = {}
    for split in SPLITS:
        path = prepared_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; rerun `{size_command}`.")
        observed[split] = _sha256(path)
        if observed[split] != expected[split]:
            raise ValueError(
                f"{path} is {observed[split]} but {report_file} records {expected[split]} for it: the rows changed "
                f"after they were measured; rerun `{size_command}`."
            )
    arrow_expected = report.get("hf_dataset_sha256")
    if not isinstance(arrow_expected, dict) or not arrow_expected:
        raise ValueError(
            f"{report_file} records no hf_dataset_sha256: the files Halo reads (the Arrow tree) were never hashed; "
            f"rerun `{size_command}` with this checkout."
        )
    if audited and (hf_dataset / "test").exists():
        raise ValueError(f"{hf_dataset} contains a test split; rerun `{size_command}`.")
    arrow_observed = hash_tree(hf_dataset, exclude=("preparation_id.txt",))
    if arrow_observed != arrow_expected:
        changed = sorted(name for name in set(arrow_observed) | set(arrow_expected)
                         if arrow_observed.get(name) != arrow_expected.get(name))
        raise ValueError(
            f"{hf_dataset} differs from what the report hashed ({len(changed)} file(s), e.g. {changed[:3]}): the "
            f"Arrow files Halo trains on changed after they were written; rerun `{size_command}`."
        )
    prepared_max = int(report["max_length"])
    if (exact and prepared_max != max_length) or prepared_max < max_length:
        raise ValueError(
            f"prepared data was filtered at max_length={prepared_max}, run wants {max_length}; "
            f"rerun `{size_command} --max-length {max_length}` so the dropped cases are recorded."
        )
    info = {
        "hf_dataset": str(hf_dataset),
        "preparation_id": preparation_id,
        "split_sha256": observed,
        "hf_dataset_sha256": arrow_observed,
        "prepared_max_length": prepared_max,
        "source_revision": recorded_revision,
        "report": report,
    }
    if audited:
        info.update(dataset_repo=audited_release.DATASET_REPO, dataset_revision=dataset_revision)
    return info


def _verify_audited_report(report: dict, path: Path) -> None:
    """Require the audited release and a measurement with every row inside the fixed width."""
    for key, expected in {
        "source_repo": audited_release.DATASET_REPO,
        "source_revision": audited_release.DATASET_REVISION,
        "max_length": audited_release.MAX_LENGTH,
        "tokenizer": MODEL,
        "tokenizer_revision": MODEL_REVISION,
        "kept": audited_release.SPLIT_COUNTS,
        "dropped": {split: [] for split in SPLITS},
        "split_sha256": audited_release.SPLIT_SHA256,
    }.items():
        if report.get(key) != expected:
            raise ValueError(f"{path} has invalid audited {key}; rerun `--stage size --audited`.")
    longest = report.get("longest_kept")
    if type(longest) is not int or not 0 < longest <= audited_release.MAX_LENGTH:
        raise ValueError(f"{path} has invalid audited longest_kept; rerun `--stage size --audited`.")
    if "eval_subset" in report:
        raise ValueError(f"{path} records a validation subset; rerun `--stage size --audited` for the whole split.")


def _reject_unsafe_audited_config(config: dict) -> None:
    """Refuse recipe overrides that change which rows or tokens Halo reads."""
    if config.get("model_name_or_path") != MODEL:
        raise ValueError(f"audited SFT requires model_name_or_path={MODEL}")
    if config.get("conversation_field", "messages") != "messages":
        raise ValueError("audited SFT requires conversation_field=messages")
    if not config.get("model_supports_system_role", True):
        raise ValueError("audited SFT requires model_supports_system_role=true")
    for field in (
        "dataset_ratio", "test_size", "chat_template", "system_prompt", "bos_token", "eos_token",
        "tools_field", "reasoning_effort_field",
    ):
        if config.get(field) is not None:
            raise ValueError(f"audited SFT requires {field} to be unset")
    for field in ("added_special_tokens", "interleaved_thinking", "dataloader_drop_last", "tree_packing"):
        if config.get(field):
            raise ValueError(f"audited SFT requires {field} to be disabled")


def _eval_subset_summary(report: dict) -> dict | None:
    subset = report.get("eval_subset")
    if not isinstance(subset, dict):
        return None
    return {key: subset.get(key) for key in ("requested", "cases", "of_fitting", "by_country")}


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


def hash_tree(root: Path | str, exclude: tuple[str, ...] = ()) -> dict[str, str]:
    """``{relative path: sha256}`` of every file under ``root`` (the Arrow tree Halo reads), minus ``exclude`` names."""
    root = Path(root)
    return {
        str(path.relative_to(root)): _sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in exclude
    }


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


# Trackio is not in Halo's lock; its dependencies (huggingface-hub>=1.31, numpy<3, starlette, uvicorn) are already
# satisfied by the image or new, so pip changes none of the training stack's pinned packages.
TRACKIO_PIN = "trackio==0.46.0"


def _runtime_packages(config: dict | Path | str) -> list[str]:
    """Packages a config needs on top of the public Halo image: Trackio only when it reports to Trackio."""
    values = config if isinstance(config, dict) else yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    report_to = values.get("report_to") or []
    report_to = [report_to] if isinstance(report_to, str) else list(report_to)
    return [TRACKIO_PIN] if "trackio" in report_to else []


def _install_runtime_packages(config: Path) -> None:
    """Install the config's runtime packages into the running container before torchrun starts."""
    packages = _runtime_packages(config)
    if packages:
        print("installing at run time:", " ".join(packages), flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", *packages], check=True)


def _run_torchrun(config: Path, log_path: Path | None = None) -> int:
    """Run Halo's SFT under torchrun. With ``log_path`` the combined output is also kept there: Halo's efficiency
    numbers are only printed/logged, never written to ``trainer_state.json``, so the console is where they are read."""
    if not Path(SFT_SCRIPT).is_file():
        raise FileNotFoundError(f"{SFT_SCRIPT} not found in the image; set HALO_DIR.")
    _install_runtime_packages(Path(config))
    command = ["torchrun", "--nproc_per_node=8", SFT_SCRIPT, str(config)]
    env = {**os.environ, **TORCHRUN_ENV}
    print("running:", " ".join(f"{key}={value}" for key, value in TORCHRUN_ENV.items()), " ".join(command), flush=True)
    if log_path is None:
        subprocess.run(command, check=True, env=env)
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env
    ) as process:
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return 0


def _last_checkpoint(run_dir: Path) -> Path:
    checkpoints_found = [path for path in run_dir.glob("checkpoint-*") if path.is_dir()]
    if checkpoints_found:
        return max(checkpoints_found, key=lambda path: int(path.name.rsplit("-", 1)[-1]))
    if (run_dir / "config.json").exists():
        return run_dir
    raise FileNotFoundError(f"no saved checkpoint under {run_dir}")


def resume_source(run_root: Path | str, resume: str) -> dict | None:
    """``{"attempt_id", "step"}`` of the checkpoint a resume names (``attempt_id`` None for one directly under the
    run's root); None for a fresh run. ``resume`` is the absolute path ``resolve_resume`` returns."""
    if not resume:
        return None
    path = Path(resume)
    return {
        "attempt_id": None if path.parent == Path(run_root).resolve() else path.parent.name,
        "step": int(path.name.rsplit("-", 1)[-1]),
    }


RESUME_IDENTITY_KEYS = ("preparation_id", "split_sha256", "hf_dataset_sha256", "max_length", "model_revision")


def resume_identity(run_info: dict) -> dict:
    """What an attempt was trained on: a resume or a best-checkpoint search crosses only attempts that agree on it."""
    identity = {key: run_info.get(key) for key in RESUME_IDENTITY_KEYS}
    if "dataset_repo" in run_info:
        identity.update(dataset_repo=run_info["dataset_repo"], dataset_revision=run_info.get("dataset_revision"))
    return identity


def _read_run_record(path: Path) -> dict | None:
    try:
        recorded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return recorded if isinstance(recorded, dict) else None


def resolve_resume_record(attempts_root: Path | str, run_root: Path | str, source: dict) -> tuple[Path, dict] | None:
    """Find the record of the attempt that could have written the named checkpoint. Raise on uncertain ownership."""
    attempts_root = Path(attempts_root)
    attempt_id = source["attempt_id"]
    if attempt_id is not None:
        path = attempt_dir(attempts_root, attempt_id) / "RUN.json"
        recorded = _read_run_record(path)
        return (path, recorded) if recorded is not None else None

    run_root = Path(run_root).resolve()
    step = source["step"]
    candidates = []
    uncertain = []
    direct = run_root / "RUN.json"
    if direct.exists():
        recorded = _read_run_record(direct)
        if recorded is not None and recorded.get("output_dir", str(run_root)) == str(run_root):
            candidates.append((direct, recorded))
        else:
            uncertain.append(direct)

    # Historical attempts saved into one shared directory. A resume at step N can only have written steps after N.
    attempt_dirs = {path.parent for name in ("RUN.json", "config.yaml") for path in attempts_root.glob(f"*/{name}")}
    for directory in sorted(attempt_dirs):
        path = directory / "RUN.json"
        recorded = _read_run_record(path)
        if recorded is None:
            uncertain.append(path)
            continue
        output_dir = recorded.get("output_dir")
        if not isinstance(output_dir, str) or not Path(output_dir).is_absolute():
            uncertain.append(path)
            continue
        if Path(output_dir).resolve() != run_root:
            continue
        if recorded.get("run_name") != run_root.name or recorded.get("attempt_id") != directory.name:
            uncertain.append(path)
            continue
        end = recorded.get("completed_global_step")
        if type(end) is int and end < step:
            continue
        resume = recorded.get("resume_from_checkpoint")
        start = re.fullmatch(r"checkpoint-([0-9]+)", Path(resume).name) if isinstance(resume, str) and resume else None
        if start and int(start[1]) >= step:
            continue
        if type(end) is not int or (resume != "" and start is None):
            uncertain.append(path)
            continue
        candidates.append((path, recorded))

    if uncertain or len(candidates) > 1:
        records = ", ".join(str(path) for path in [*uncertain, *(path for path, _ in candidates)])
        raise ValueError(f"ambiguous ownership of {run_root / f'checkpoint-{step}'} from attempt records: {records}")
    return candidates[0] if candidates else None


def resume_chain(attempts_root: Path | str, run_root: Path | str, source: dict | None, identity: dict | None = None) -> list[tuple]:
    """``(checkpoint directory, highest step still on the resumed path)`` from the resume source back to the first
    attempt, following each attempt's ``resume_source`` in its RUN.json (or, for a RUN.json that predates it, the
    attempt its ``resume_from_checkpoint`` names). A step above an attempt's own fork step was written after the fork,
    so it is not part of the weights a later attempt continued. With ``identity`` (``resume_identity`` of the run
    asking), the chain stops before an attempt whose RUN.json records another preparation, split, width or base
    revision, or none at all: its checkpoints are not candidates. A bare legacy source carries a third element for
    the exact step it names in the shared directory."""
    return resume_lineage(attempts_root, run_root, source, identity)[0]


def resume_lineage(attempts_root: Path | str, run_root: Path | str, source: dict | None, identity: dict | None = None) -> tuple[list[tuple], int]:
    """``resume_chain`` and the ``floor``: the highest step inherited from an attempt the identity check excluded
    (0 when none). An evaluation at or below the floor was measured on weights of other data or width, so it never
    ranks."""
    chain, limit, seen = [], None, set()
    while source and source["attempt_id"] not in seen:
        attempt_id = source["attempt_id"]
        limit = source["step"] if limit is None else min(limit, source["step"])
        try:
            match = resolve_resume_record(attempts_root, run_root, source)
        except ValueError:
            return chain, limit
        recorded = match[1] if match else None
        if identity is not None and (recorded is None or resume_identity(recorded) != identity):
            return chain, limit
        entry = (Path(run_root) / attempt_id if attempt_id else Path(run_root), limit)
        chain.append(entry if attempt_id else (*entry, source["step"]))
        if attempt_id is None:
            # A shared legacy directory can identify only the checkpoint named at the fork.
            break
        seen.add(attempt_id)
        if recorded is None:
            break
        source = recorded.get("resume_source")
        if source is None and "resume_source" not in recorded and recorded.get("resume_from_checkpoint"):
            source = resume_source(run_root, recorded["resume_from_checkpoint"])
    return chain, 0


def last_global_step(run_dir: Path | str) -> int | None:
    """``global_step`` of the newest checkpoint with a readable state: how far the run got, resumed or not."""
    for _, _, state in committed_checkpoints(run_dir):
        try:
            return int(state.get("global_step"))
        except (TypeError, ValueError):
            continue
    return None


_CONSOLE_METRICS = {
    "tokens_per_second_per_gpu": "avg_tokens_per_second",
    "tokens_per_second_cluster": "avg_cluster_tokens_per_second",
    "step_time_seconds": "avg_step_time_seconds",
    "training_peak_allocated_gb": "training_peak_allocated_gb",
}


def efficiency_summary(history: list | None = None, console_log: str | None = None) -> dict:
    """Step time and tokens/s Halo's EfficiencyCallback reported, or why they are missing.

    The callback adds its numbers to the ``logs`` dict in ``on_log`` after the Trainer has stored that entry in
    ``log_history`` (halo/callbacks/efficiency.py ``on_log``), so ``trainer_state.json`` never holds them; they exist
    on the console and in the reporters. ``console_log`` is the captured torchrun output: the last line that carries
    ``avg_tokens_per_second`` is read. That key is per GPU (cluster tokens over world size); the cluster rate is
    ``avg_cluster_tokens_per_second``. The callback skips the first two completed steps as warm-up, so a shorter run
    logs nothing. ``history`` is still honoured for a Halo that does write them there.
    """
    # A summary record (train_runtime) repeats the last step, and a record without a step cannot be told from another.
    entries = [entry for entry in history or [] if isinstance(entry, dict) and "avg_tokens_per_second" in entry
               and "train_runtime" not in entry and "step" in entry]
    if entries:
        last = {name: entries[-1].get(key) for name, key in _CONSOLE_METRICS.items() if key in entries[-1]}
        where = "trainer_state.json log_history"
        count = len({entry["step"] for entry in entries})
    else:
        last, steps = {}, set()
        number = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
        for line in (console_log or "").splitlines():
            if "train_runtime" in line:  # the end-of-training summary repeats the last step; it is no step
                continue
            # A step is keyed by its epoch; a line without one cannot be told from another, so it is not read.
            epoch = re.search(rf"[\'\"]epoch[\'\"]\s*:\s*[\'\"]?({number})[\'\"]?", line)
            if not epoch:
                continue
            found = {}
            for name, key in _CONSOLE_METRICS.items():
                # HF's console callback prints floats as quoted strings ('avg_tokens_per_second': '512.5'); a bare
                # number is accepted too, and scientific notation ('4.1e+03') in either.
                match = re.search(rf"[\'\"]{key}[\'\"]\s*:\s*[\'\"]?({number})[\'\"]?", line)
                if match:
                    found[name] = float(match.group(1))
            if "tokens_per_second_per_gpu" in found:
                last = found
                steps.add(float(epoch.group(1)))
        count = len(steps)
        where = "torchrun console log"
    if not last:
        return {
            "tokens_per_second_per_gpu": "unavailable",
            "tokens_per_second_cluster": "unavailable",
            "step_time_seconds": "unavailable",
            "reason": "no EfficiencyCallback numbers were readable offline: Halo logs them to the console after the "
            "Trainer has stored its log entry, so trainer_state.json lacks them, and none appeared in the captured "
            "torchrun output (a run shorter than the two warm-up steps, enable_efficiency_metrics off, or another "
            "log format); read them from the job's console",
        }
    return {
        **last,
        "logged_steps": count,
        "source": f"Halo EfficiencyCallback, read from the {where}: tokens_per_second_per_gpu is per GPU, "
        "tokens_per_second_cluster is all ranks, both over padding-excluded tokens",
    }


def sequence_width_check(report: dict, max_length: int, per_device_batch_size: int = 1) -> dict:
    """What width the trial processes, from the prepared lengths and the packing width.

    Halo fills every packed row to ``seq_length`` and the packing collator flattens one rank's micro-batch into a
    single ``[1, batch * seq_length]`` row (halo/data/collators/packing.py), while the training loop logs attended,
    padding-excluded tokens only. No processed batch's width is therefore readable after a run, so this checks the
    inputs instead: the measured rows fit the ceiling, and it records the width the config implies, labelled as a
    bound (``processed_width_per_rank_bound``), not an observation. Whether that width was really processed stays
    unverified until the GPU run's memory number is read. It runs before the GPUs are started: every row in the
    prepared data goes to Halo, so a prepared ceiling above ``max_length`` would fail only after the trial.
    """
    measured = (report.get("report") or {}).get("overall") or {}
    dropped = report.get("dropped") or {}
    dropped_rows = sum(len(rows) for rows in dropped.values())
    # Every retained row goes to Halo, dropped rows or not: prepare_data records the longest retained one. A report
    # without it is refused when rows were dropped (the overall maximum could be a dropped row); with nothing dropped
    # the overall maximum is the longest retained row.
    longest = report.get("longest_kept")
    if longest is None:
        if dropped_rows:
            raise ValueError(
                "the preparation report records no longest_kept although rows were dropped, so the widest retained "
                f"row is unknown; rerun `--stage size --max-length {max_length}` to prepare it again."
            )
        longest = measured.get("max")
    if isinstance(longest, int) and longest > max_length:
        raise ValueError(
            f"the prepared rows reach {longest} tokens but max_length is {max_length}: Halo would pack a wider row "
            f"than the run declares, and the trial would end with no measurement; rerun "
            f"`--stage size --max-length {max_length}` first."
        )
    return {
        "declared_max_length": max_length,
        "packed_row_width": max_length,
        "processed_width_per_rank_bound": per_device_batch_size * max_length,
        "processed_width_kind": "bound implied by the config (batch x packed row width); not an observed shape",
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
def size_dataset(max_length: int = 131072, limit: int = 0, eval_cases: int = 0, audited: bool = False) -> dict:
    """Tokenize the training split on CPU, report its length distribution and write the training data.

    The stage writes the kept ``train.jsonl``/``validation.jsonl``, the length report and the
    ``hf_dataset`` DatasetDict to ``/data/sft_prepared``, all under one preparation id. Rerunning with the final
    ``max_length`` (after the memory test picks it) therefore rewrites that data in place; the report stays at
    ``/data/sft_prepared/length_report.json``, and ``memtest``/``train`` verify the id, the split hashes and the
    revision before they use it.
    """
    if __package__:
        from . import prepare_data  # noqa: PLC0415
    else:
        import prepare_data  # noqa: PLC0415 (mounted on the CPU image)

    if audited:
        audited_release.validate_settings(max_length, limit or None, eval_cases)
    prepared_dir = audited_release.PREPARED_DIR if audited else PREPARED_DIR
    report = str(prepared_dir / "length_report.json")
    argv = [
        "--source", "audited" if audited else "hf",
        "--out", str(prepared_dir),
        "--report", report,
        "--max-length", str(max_length),
        "--tokenizer", MODEL,
        "--tokenizer-revision", MODEL_REVISION,
        "--hf-revision", audited_release.DATASET_REVISION if audited else DATASET_REVISION,
    ]
    if limit:
        argv += ["--limit", str(limit)]
    if eval_cases:
        argv += ["--eval-cases", str(eval_cases)]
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
    gpu=GPU,
    timeout=2 * 3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def memory_test(max_length: int, steps: int = 4, audited: bool = False) -> dict:
    """Run a few SFT steps at ``max_length`` in this attempt's own directory, sample GPU memory and reload the
    checkpoint.

    ``steps`` defaults to 4 because EfficiencyCallback skips the first two completed steps as warm-up; three steps
    leave one logged step with a step time and a token rate.
    """
    info = prepared_dataset_info(max_length, audited=audited)
    prepared = info["hf_dataset"]
    attempt_id = new_attempt_id()
    attempt = attempt_dir(MEMTEST_DIR, attempt_id)
    config_path = attempt / "config.yaml"
    run_dir = attempt / "run"
    config = memtest_config(_config_path(), prepared, max_length, steps, run_dir)
    if config.get("resume_from_checkpoint"):
        raise ValueError("memory tests cannot resume from a checkpoint")
    if audited:
        _reject_unsafe_audited_config(config)
    # Before any GPU time: a prepared ceiling above the trial width would otherwise fail only after the run.
    sequence_width = sequence_width_check(info["report"], max_length, config.get("per_device_train_batch_size", 1))
    started = time.monotonic()
    config_path = _write_config(config_path, config)

    samples: list[list[int]] = []
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_memory, args=(samples, stop), daemon=True)
    train_started = time.monotonic()
    sampler.start()
    try:
        _run_torchrun(config_path, attempt / "torchrun.log")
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
        "hf_dataset_sha256": info["hf_dataset_sha256"],
        **({key: info[key] for key in ("dataset_repo", "dataset_revision")} if audited else {}),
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
        "efficiency": efficiency_summary(
            read_trainer_state(checkpoint).get("log_history"),
            (attempt / "torchrun.log").read_text(encoding="utf-8", errors="replace"),
        ),
        "sequence_width": sequence_width,
        "checkpoint_files": sorted(str(path) for path in checkpoint.iterdir()),
        "returncode": 0,
    }


@app.function(
    image=gpu_image,
    gpu=GPU,
    timeout=24 * 3600,
    volumes=VOLUMES,
    secrets=SECRETS,
)
def train(max_length: int, run_name: str, resume: str = "", audited: bool = False) -> dict:
    """Run the full LoRA SFT and record the run manifest in the attempt's own directory."""
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    if max_length == 16384 and not run_name.startswith("smoke"):
        raise ValueError(
            "max_length is still the placeholder 16384; set the measured sequence length "
            "or use a run_name that starts with 'smoke'"
        )
    validate_run_name(run_name)

    info = prepared_dataset_info(max_length, exact=True, audited=audited)
    prepared = info["hf_dataset"]
    run_root = Path("/checkpoints") / run_name
    attempt_id = new_attempt_id()
    # Claim the run name first (see acquire_run_lock), after pulling in what other containers committed.
    checkpoints.reload()
    lock = acquire_run_lock(ATTEMPTS_DIR / run_name, attempt_id)
    checkpoints.commit()
    try:
        return _train_locked(max_length, run_name, resume, info, prepared, run_root, attempt_id)
    finally:
        release_run_lock(lock)
        checkpoints.commit()


def _train_locked(max_length, run_name, resume, info, prepared, run_root, attempt_id) -> dict:
    # Halo's output_dir is written by Halo alone: it is this attempt's own directory under the run's root, so it starts
    # absent, and a second attempt (or one that lost the lock race) never writes into another's checkpoints. A resume
    # names its source explicitly (<attempt-id>/checkpoint-<step>) and still trains into the new directory.
    run_root = Path(run_root)
    resume = resolve_resume(run_root, resume)
    run_dir = run_root / attempt_id
    require_empty_output_dir(run_dir)
    attempts_root = ATTEMPTS_DIR / run_name
    attempt = attempt_dir(attempts_root, attempt_id)
    source = resume_source(run_root, resume)
    identity = resume_identity({**info, "max_length": max_length, "model_revision": MODEL_REVISION})
    if source:
        match = resolve_resume_record(attempts_root, run_root, source)
        if match is None:
            raise ValueError(f"--resume {resume!r} has no RUN.json establishing checkpoint ownership")
        record, recorded = match
        recorded_identity = resume_identity(recorded)
        if recorded_identity != identity:
            differs = sorted(
                key for key in identity.keys() | recorded_identity.keys()
                if key not in recorded_identity or key not in identity or recorded_identity[key] != identity[key]
            )
            owner = f"attempt {source['attempt_id']}" if source["attempt_id"] else str(record)
            raise ValueError(f"--resume {resume!r}: {owner} was made with another {', '.join(differs)}")
        if source["attempt_id"] is None:
            state = read_trainer_state(Path(resume))
            step = state.get("global_step") if isinstance(state, dict) else None
            if type(step) is not int or step != source["step"]:
                raise ValueError(f"--resume {resume!r} has no matching global_step in trainer_state.json")
    audited = info["source_revision"] == audited_release.DATASET_REVISION
    config = train_config(_config_path(), prepared, max_length, run_name, run_dir, resume, audited=audited)
    if (config.get("resume_from_checkpoint") or "") != resume:
        raise ValueError("SFT requires a checkpoint verified through --resume")
    if audited:
        _reject_unsafe_audited_config(config)
        if config.get("max_steps", -1) != -1 or config.get("num_train_epochs") != 1:
            raise ValueError("audited SFT requires exactly one epoch with max_steps unset")
    config_path = _write_config(attempt / "config.yaml", config)

    run_info = {
        "attempt_id": attempt_id,
        "attempt_dir": str(attempt),
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "seed": config.get("seed", 0),
        "dataset_revision": info.get("dataset_revision", DATASET_REVISION),
        "source_revision": info["source_revision"],
        **identity,
        "run_name": run_name,
        "output_dir": str(run_dir),
        "run_root": str(run_root),
        "resume_from_checkpoint": resume,
        # The validation rows Halo evaluates on: the fixed subset's size and per-country counts, or null for all.
        "eval_subset": _eval_subset_summary(info.get("report") or {}),
        # Which attempt and step this one forked from: the best-checkpoint search follows these back, nothing else.
        "resume_source": source,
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
    # Written before training too: an attempt killed with its container still has its resume chain on record.
    (attempt / "RUN.json").write_text(json.dumps(run_info, indent=2, sort_keys=True), encoding="utf-8")
    try:
        _run_torchrun(config_path)
        chain, floor = resume_lineage(attempts_root, run_root, source, identity=identity)
        best = select_best_checkpoint(run_dir, ancestors=chain, floor=floor)
        run_info["best_checkpoint"] = best
        # The run completes only with a committed checkpoint that holds the best weights: a best step that rotated
        # away leaves nothing to publish.
        if best["best_step"] is None or best["best_checkpoint"] is None:
            run_info["failure"] = f"training ended but no checkpoint can be selected: {best['reason']}"
            raise RuntimeError(run_info["failure"])
        run_info["completed"] = True
    finally:
        step = last_global_step(run_dir)
        run_info["completed_global_step"] = step if step is not None else "unavailable"
        (attempt / "RUN.json").write_text(json.dumps(run_info, indent=2, sort_keys=True), encoding="utf-8")
        checkpoints.commit()
        data.commit()
    return run_info


@app.local_entrypoint()
def main(stage: str, max_length: int = 0, run_name: str = "", limit: int = 0, resume: str = "",
         eval_cases: int = None, audited: bool = False) -> None:
    """Dispatch one stage from the local terminal."""
    if audited:
        max_length = max_length or audited_release.MAX_LENGTH
        eval_cases = 0 if eval_cases is None else eval_cases
        if resume and stage != "train":
            raise SystemExit("--resume requires --stage train")
        try:
            audited_release.validate_settings(max_length, limit or None, eval_cases)
        except ValueError as error:
            raise SystemExit(str(error)) from None
    elif eval_cases is None:
        eval_cases = EVAL_CASES
    if stage == "size":
        result = size_dataset.remote(max_length=max_length or 131072, limit=limit, eval_cases=eval_cases, audited=audited)
    elif stage == "memtest":
        if max_length <= 0:
            raise SystemExit("--max-length is required for the memtest stage")
        result = memory_test.remote(max_length=max_length, steps=3 if audited else 4, audited=audited)
    elif stage == "train":
        if max_length <= 0:
            raise SystemExit("--max-length is required for the train stage")
        if not run_name:
            raise SystemExit("--run-name is required for the train stage")
        result = train.remote(max_length=max_length, run_name=run_name, resume=resume, audited=audited)
    else:
        raise SystemExit(f"unknown stage {stage!r}; choose size, memtest or train")
    print(json.dumps(result, indent=2, sort_keys=True))
