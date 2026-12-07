# Fund Terms Review: SFT stage

Halo LoRA SFT of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) on the `fund-terms-sft` train split, on one Modal node of 8×H200 with the `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image. Code here is separable and licensed Apache-2.0 (`../../LICENSE`); the config is a Halo recipe adaptation.

| File | Purpose |
|---|---|
| `prepare_data.py` | Pinned dataset load, SHA-256 check, token count with the Nemotron chat template, length report, drop over `--max-length` (never truncate), Halo-ready output |
| `configs/nemotron-3.5-lightning-ep8-lora-fund-terms.yaml` | Halo recipe adapted from `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml` |
| `modal_app.py` | Modal jobs: `size` (CPU), `memtest` (8×H200, a few steps, memory/tokens/s plus checkpoint check), `train` (8×H200). Written, not deployed or run |
| `tests/` | Offline tests |

## Test (offline, no GPU)

```sh
cd fund_terms/training/sft
python3 -m pytest tests -q        # needs pytest, PyYAML; datasets/torch/modal tests skip when absent
```

## Prepare data locally (CPU)

```sh
python3 -m pip install transformers tokenizers jinja2 datasets huggingface_hub   # tokenizer files only are downloaded
python3 prepare_data.py --source /mnt/hdd1/fund-casegen/dataset --out /tmp/sft_prepared --max-length 131072
python3 prepare_data.py --source hf --out /tmp/sft_prepared --max-length 131072   # pinned HF revision, needs HF_TOKEN
```

Optional flags: `--no-save-to-disk` writes only the kept JSONL files (no `hf_dataset/`, so `memtest` and `train` refuse it), and `--limit 200` measures a prefix of each split for a quick look (its report is marked, so a training stage refuses it).

Outputs: `train.jsonl`, `validation.jsonl` (kept cases only, every field preserved), `hf_dataset/` (the `save_to_disk` DatasetDict that Halo reads, `validation` is the eval split, with a `preparation_id.txt` naming the write that made it), `length_report.json` (distribution per split/country, counts above 16k/32k/64k/96k/128k, every dropped case, the preparation id, the SHA-256 of both kept splits and the source revision). `test.jsonl` is never read. `SHA256SUMS`, when present, must list and match `train.jsonl` and `validation.jsonl`.

## Modal (do not run without budget approval)

```sh
modal run fund_terms/training/sft/modal_app.py --stage size --max-length 131072     # CPU: prepares /data/sft_prepared, shows the longest case
modal run fund_terms/training/sft/modal_app.py --stage size --max-length 32768      # CPU: the candidate width N (rows above it are dropped and recorded)
modal run fund_terms/training/sft/modal_app.py --stage memtest --max-length 32768    # 8xH200, a few steps + reload check
modal run fund_terms/training/sft/modal_app.py --stage train --max-length 32768 --run-name lora-v1
```

Needs Modal secrets `huggingface` (HF_TOKEN) and `wandb` (WANDB_API_KEY). Volumes: `ft-sft-checkpoints`, `ft-sft-data`, `ft-hf-cache`. `train` refuses the placeholder `max_length` (16384), prepared data that was made with a different `max_length` or `--limit`, and a `--run-name` that already has files. `--resume checkpoint-<step>` continues such a run instead.

Order of a real trial: `size` at the longest case → `size --max-length N` at the candidate width → `memtest` at `N` → `train` at `N` (no second `size`: the data is already at `N`). Halo trains on every prepared row, so `memtest` and `train` need the prepared ceiling to be exactly their own width (`train`) or no row above it (`memtest`); `memtest` checks this before it starts the GPUs, so a mismatch costs no GPU time. Then set `max_length` in the YAML to `N`, so the recipe and the run agree.

Each attempt writes its config and `RUN.json` under `/checkpoints/_attempts/<run-name>/<attempt-id>/` (the memory test under `/checkpoints/memtest/<attempt-id>/`), never into Halo's `output_dir`. That keeps `output_dir` empty for the fresh run Halo insists on, and a reused `--run-name` keeps both attempts' records. A run name is claimed with an `ACTIVE` file in `/checkpoints/_attempts/<run-name>/` for the length of the attempt: a second job on the same name stops with the holder's attempt id (delete the file if that attempt was killed). Volume writes reach another container only at commit/reload, so this narrows the race rather than closing it. `--resume checkpoint-<step>` is resolved inside that run's directory and must hold a `trainer_state.json`. `RUN.json` holds the preparation id, the split hashes, the SHA-256 of every `hf_dataset/` Arrow file (the files Halo reads; the report hashes them at preparation and the stages verify them before use), the pinned source revision (a report without one is refused), the model and dataset revisions, the image tag (`image_digest` is `"unavailable"`: a job cannot resolve the registry digest), the last checkpoint's `global_step`, and for a finished run the best evaluation step and its checkpoint.

The best weights are selected after the run, from the `eval_loss` entries in each saved checkpoint's `trainer_state.json`: Halo refuses `load_best_model_at_end` for a merged EP LoRA checkpoint, so the trainer ends on the last step and `select_best_checkpoint` in `modal_app.py` names the export instead. `save_total_limit: 6` keeps every one of the ~59 GiB merged saves, so the best is still there at the end; a NaN or infinite `eval_loss` never wins, the newest checkpoint with a readable `trainer_state.json` is used, and a run with no finite evaluation loss fails instead of reporting completion; delete the losing directories after copying the export out.

## Measured (CPU only, 2026-12-07, local copy `/mnt/hdd1/fund-casegen/dataset`, no SHA256SUMS file there)

Tokens with the pinned chat template, prompt plus answer:

| Split/country | Cases | Mean | p50 | p99 | Max | >65,536 | >98,304 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train BR | 5,688 | 75,483 | 80,856 | 107,009 | 120,169 | 3,975 | 194 |
| train US | 3,229 | 17,846 | 10,825 | 96,064 | 126,691 | 266 | 9 |
| validation BR | 838 | 78,117 | 83,075 | 110,209 | 110,659 | 639 | 13 |
| validation US | 524 | 16,462 | 11,085 | 94,599 | 97,546 | 32 | 0 |

No case exceeds 131,072 tokens; 216 of 10,279 (2.1%) exceed 98,304. Keeping every case needs `max_length` of at least 126,691. Average train case is 54.6k tokens, so about 487M train tokens per epoch (the design doc's 426M was a characters/4 estimate).

## Not measured

- Peak memory, tokens/s and cost at any `max_length` above 16,384. Halo's efficiency numbers never reach `trainer_state.json` (the callback adds them after the Trainer copies the log entry), so `memtest` reads `avg_tokens_per_second` (per GPU) and `avg_cluster_tokens_per_second` from the captured torchrun console (`torchrun.log` in the attempt directory) and reports `unavailable` with a reason when the line format differs; the parse has not met a real Halo log yet. The recipe's 56-66 GiB was measured at 16,384. Halo context parallelism supports full fine-tuning only, so LoRA at 100k+ tokens must fit on EP=8 alone: unknown until `memtest` runs.
- Whether the trial really processes rows of the declared width. Halo's packing collator flattens one rank's micro-batch into a single `[1, batch × seq_length]` row and the loop logs attended, padding-excluded tokens, so no processed batch's width is readable afterwards; `memtest` records `processed_width_per_rank_bound`, the width the config implies (a bound, not an observed shape), and checks the prepared lengths fit the ceiling; the GPU memory number is the only confirmation. What is offline-verifiable is that the config parses with the recipe's own defaults, below.
- The Halo config's parsed values: `tests/test_config_halo_parse.py` runs Halo's own `HaloArgumentParser` on the base config and on the derived `memtest`/`train` configs when torch, TRL and Halo are importable, and skips otherwise.
- `modal_app.py` has never run: the Halo checkout path (`/workspace`, from the Dockerfile), the `max_steps`/`resume_from_checkpoint` overrides and `ep_buffer_backend: legacy` on Nemotron/H200 are unverified on the image.
- Dataset SHA-256 of the Hub snapshot: the pinned revision is recorded and `SHA256SUMS` was not checked (no HF access used).
- `save_only_model: true` means a restart from a checkpoint restores weights, not optimizer state.
