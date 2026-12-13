# SPDX-License-Identifier: Apache-2.0
"""Replay the supervised run on a single eight-B200 node in Halo's Blackwell 1.3.0 image."""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

sys.dont_write_bytecode = True
import audited  # noqa: E402
import prepare_data  # noqa: E402
from recipe import TORCHRUN_ENV, select_best_checkpoint, train_config  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONFIG = HERE / "configs/nemotron-3.5-lightning-ep8-lora-fund-terms.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for data, config and checkpoints")
    parser.add_argument("--audited", action="store_true", help="use V6 data and schedule instead of V2")
    parser.add_argument("--dry-run", action="store_true", help="print settings and both commands without running")
    args = parser.parse_args()
    out = args.out.resolve()
    prepared, run_dir = out / "prepared", out / "run"
    revision = audited.DATASET_REVISION if args.audited else prepare_data.HF_REVISION
    length = audited.MAX_LENGTH
    prepare = [
        sys.executable,
        str(HERE / "prepare_data.py"),
        "--source",
        "audited" if args.audited else "hf",
        "--eval-cases",
        "0" if args.audited else "300",
        "--max-length",
        str(length),
        "--hf-revision",
        revision,
        "--out",
        str(prepared),
    ]
    config = train_config(CONFIG, prepared / "hf_dataset", length, out.name, run_dir, audited=args.audited)
    if config["model_revision"] != prepare_data.MODEL_REVISION or config["seed"] != 42:
        raise ValueError("SFT recipe differs from the pinned tokenizer or training seed")
    for key in ("project", "trackio_space_id", "trackio_static_space_id", "hub_private_repo"):
        config.pop(key, None)
    config["report_to"] = "none"
    config_text = yaml.safe_dump(config, sort_keys=False)
    train = ["torchrun", "--nproc_per_node=8", "scripts/training/sft.py", str(out / "config.yaml")]
    print(shlex.join(prepare), config_text, sep="\n")  # noqa: T201
    print(*(f"{k}={v}" for k, v in TORCHRUN_ENV.items()), shlex.join(train), flush=True)  # noqa: T201
    if args.dry_run:
        return
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run(prepare, check=True, cwd=ROOT)
    report = json.loads((prepared / "length_report.json").read_text())
    expected = audited.SPLIT_COUNTS if args.audited else {"train": 8714, "validation": 300}
    if report["kept"] != expected or report["source_revision"] != revision:
        raise ValueError("prepared rows or source revision disagree with the selected run")
    (out / "config.yaml").write_text(config_text)
    subprocess.run(train, cwd=ROOT, check=True, env={**os.environ, **TORCHRUN_ENV})
    best = select_best_checkpoint(run_dir)
    if not best["best_checkpoint"]:
        raise RuntimeError(best["reason"])
    print(json.dumps(best, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
