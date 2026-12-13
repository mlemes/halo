# Fund Terms Review: SFT stage

[Reproduce V6 RL B](../../REPRODUCE.md) · [Measured training groups](../../results/measured-v6.md) · [Validation](../../results/validation-v6-rl.md) · [Strict test](../../results/strict-oot-v6.md)

The final run used audited SFT step 29 and 96 groups of eight frozen responses. Only B used the White Circle penalty. Against SFT, B got 26 more verdicts right across 900 decisions but cleared 93 more cases that needed action.

## Earlier experiments and supporting instructions

Halo LoRA SFT of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) on the `fund-terms-sft` train split, on one Modal node of 8×B200 with the `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image (8×H200 ran out of memory at the case length; see the run below). Code here is separable and licensed Apache-2.0 (`../../LICENSE`); the config is a Halo recipe adaptation.

| File | Purpose |
|---|---|
| `prepare_data.py` | Pinned dataset load, SHA-256 check, token count with the Nemotron chat template, length report, drop over `--max-length` (never truncate), Halo-ready output |
| `configs/nemotron-3.5-lightning-ep8-lora-fund-terms.yaml` | Halo recipe adapted from `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml` |
| `modal_app.py` | Modal jobs: `size` (CPU), `memtest` (8×B200, a few steps, memory/tokens/s plus checkpoint check), `train` (8×B200). Run lora-v1 trained on 2026-12-08 (see below) |
| `push_checkpoint.py` | Uploads one checkpoint from the `ft-sft-checkpoints` volume to a private Hugging Face model repo, from a CPU container (the weights never pass through the local machine) |
| `tests/` | Offline tests |

## December 13 audited SFT result

The 29 updates completed with finite loss and gradient norms. We selected [private checkpoint 29](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b) by the lowest validation loss. The 19 exported files match the private Hub revision. This measures fit to the validation answers. It does not measure verdict accuracy, finding quality or compliance.

| Step | Validation loss |
|---:|---:|
| 8 | 0.706729 |
| 16 | 0.576024 |
| 24 | 0.557748 |
| **29** | **0.555984** |

The training app ran for 62 minutes 9 seconds including queue and startup. The trainer reported 3,444 seconds. Modal metered $60.77 for training, $18.26 for the successful memory check and $0.27 for a failed setup attempt. Sponsor credits covered these jobs. The costs exclude separate staging, storage, transfer, inference and evaluation. The [run record](../../results/sft-v6-2026-12-13.json) includes the exact command, base and data revisions, per-step values, GPU memory and export hashes.

## Audited dataset

The audited memory test runs three updates, then saves and reloads. Historical runs keep four. Use `--source audited` to prepare the pinned `gambitech/fund-terms-review-sft-audited-3486` release. Preparation checks both release SHA-256 digests and measures every row with the pinned Lightning tokenizer. It copies all 3,486 training rows, including deliberate repeats, and all 300 validation rows in file order. A row over 98,304 tokens stops preparation. Omit `--limit` and leave `--eval-cases` unset or set it to zero.

From the repository root, use the CPU dependencies listed under Prepare data locally.

```sh
python3 fund_terms/training/sft/prepare_data.py --source audited --out /tmp/sft_audited --max-length 98304
```

With Modal budget approval, run the stages in this order.

```sh
modal run fund_terms/training/sft/modal_app.py --stage size --audited --max-length 98304
modal run fund_terms/training/sft/modal_app.py --stage memtest --audited --max-length 98304
modal run fund_terms/training/sft/modal_app.py --stage train --audited --max-length 98304 --run-name audited-sft-01
```

For a workspace without a Hub secret, run the local preparation command above in the Halo image, then use the following commands. The upload must place `length_report.json`, both JSONL splits and `hf_dataset` directly inside `/sft_audited`. Both training stages verify the prepared data. The audited run disables Trackio. Access the private checkpoint from the owner’s machine for upload.

```sh
modal volume create ft-sft-data
modal volume put ft-sft-data /tmp/sft_audited /sft_audited
export FT_SFT_STAGED=1
modal run --detach fund_terms/training/sft/modal_app.py --stage memtest --audited --max-length 98304
# After reviewing memory, loss, save and reload
modal run --detach fund_terms/training/sft/modal_app.py --stage train --audited --max-length 98304 --run-name audited-sft-01
```

The Modal jobs use `/data/sft_audited`. This smaller run warms up for three updates and saves and evaluates every eight updates. The historical recipe keeps its original schedule. Training evaluates the full validation split and selects the saved checkpoint with the lowest finite validation loss. To resume an audited checkpoint, keep `--audited` and use the original run name with `--resume <attempt-id>/checkpoint-<step>`. Resume checks the release and the original preparation's hashes before it launches Halo. Omit `--audited` to replay the historical dataset and its default validation sample.

After validation, upload the selected SFT checkpoint privately to [mlemes/ft-nemotron-sft-v6](https://huggingface.co/mlemes/ft-nemotron-sft-v6) using `--repo-id mlemes/ft-nemotron-sft-v6`. Record the weight revision before generating answers. Keep the datasets under `gambitech`. Reserve that organization’s model namespace for later public releases.

## Offline tests

Run from the directory containing this README. The tests use `pytest` and `PyYAML`. Tests that compare the recipe against Halo's source skip in the standalone candidate.

```sh
python3 -m pytest tests -q
```

## Prepare data locally (CPU)

```sh
python3 -m pip install transformers tokenizers jinja2 datasets huggingface_hub   # tokenizer files only are downloaded
python3 prepare_data.py --source /mnt/hdd1/fund-casegen/dataset --out /tmp/sft_prepared --max-length 131072
python3 prepare_data.py --source hf --out /tmp/sft_prepared --max-length 131072   # pinned HF revision, needs HF_TOKEN
```

`--eval-cases N` keeps a fixed subset of N validation rows as the evaluation split: each country keeps its share of the rows that fit, and within a country the rows with the smallest SHA-256 of their id are taken, so the subset does not depend on file order. The report records it under `eval_subset` (ids included), `kept.validation` counts the subset, and the preparation id covers N. The Modal `size` stage uses `EVAL_CASES = 300` (chosen on 2026-12-08: about 78% less evaluation compute at the same `eval_steps`); `--eval-cases 0` keeps every validation row. Each `train` RUN.json records the subset.

Optional flags: `--no-save-to-disk` writes only the kept JSONL files (no `hf_dataset/`, so `memtest` and `train` refuse it), and `--limit 200` measures a prefix of each split for a quick look (its report is marked, so a training stage refuses it).

Outputs: `train.jsonl`, `validation.jsonl` (kept cases only, every field preserved), `hf_dataset/` (the `save_to_disk` DatasetDict that Halo reads, `validation` is the eval split, with a `preparation_id.txt` naming the write that made it), `length_report.json` (distribution per split/country, counts above 16k/32k/64k/96k/128k, every dropped case, the preparation id, the SHA-256 of both kept splits and the source revision). `test.jsonl` is never read. `SHA256SUMS`, when present, must list and match `train.jsonl` and `validation.jsonl`.

## Modal (do not run without budget approval)

```sh
modal run fund_terms/training/sft/modal_app.py --stage size --max-length 131072     # CPU: prepares /data/sft_prepared, shows the longest case
modal run fund_terms/training/sft/modal_app.py --stage size --max-length 32768      # CPU: the candidate width N (rows above it are dropped and recorded)
modal run fund_terms/training/sft/modal_app.py --stage memtest --max-length 32768    # 8xB200, a few steps + reload check
modal run fund_terms/training/sft/modal_app.py --stage train --max-length 32768 --run-name lora-v1
```

Needs the Modal secret `huggingface` (HF_TOKEN, with write access). `train` logs to Hugging Face Trackio (`report_to: trackio`): the token's account gets a private Space `ft-nemotron-sft-dashboard` with project `fund-terms-sft`, one run per `--run-name`. The GPU image is the public `blackwell-1.3.0` image pinned by digest, unchanged; when the config reports to Trackio, `train` pip-installs `trackio==0.46.0` inside the running container before `torchrun` (against Halo's lock it only adds packages). Run `lora-v1` used an earlier launcher that added the same pin as an image layer. `memtest` logs nowhere. Volumes: `ft-sft-checkpoints`, `ft-sft-data`, `ft-hf-cache`. `train` refuses the placeholder `max_length` (16384), prepared data that was made with a different `max_length` or `--limit`, and a `--run-name` that already has files. `--resume <attempt-id>/checkpoint-<step>` (for example `--resume a1b2c3/checkpoint-25`, an attempt directory of the same `--run-name`) continues such a run instead, training into a new attempt directory.

Order of a real trial: `size` at the longest case → `size --max-length N` at the candidate width → `memtest` at `N` → `train` at `N` (no second `size`: the data is already at `N`). Halo trains on every prepared row, so `memtest` and `train` need the prepared ceiling to be exactly their own width (`train`) or no row above it (`memtest`); `memtest` checks this before it starts the GPUs, so a mismatch costs no GPU time. Then set `max_length` in the YAML to `N`, so the recipe and the run agree.

Each attempt writes its config and `RUN.json` under `/checkpoints/_attempts/<run-name>/<attempt-id>/` (the memory test under `/checkpoints/memtest/<attempt-id>/`), never into Halo's `output_dir`. Halo's `output_dir` is itself per attempt, `/checkpoints/<run-name>/<attempt-id>/`, so it is always empty for the fresh run Halo insists on and a reused `--run-name` (or an attempt that lost the lock race below) never writes into another attempt's checkpoints. A run name is claimed with an `ACTIVE` file in `/checkpoints/_attempts/<run-name>/` for the length of the attempt: a second job on the same name stops with the holder's attempt id (delete the file if that attempt was killed). Volume writes reach another container only at commit/reload, so this narrows the race rather than closing it; what a lost race can still cause is duplicated GPU time and two competing results for one name, not a corrupted checkpoint. `--resume <attempt-id>/checkpoint-<step>` names its source explicitly, is resolved inside `/checkpoints/<run-name>/` and must hold a `trainer_state.json`; the resumed attempt trains into its own new directory (a bare `checkpoint-<step>` directly under the run name is still read, for runs made before this layout). `RUN.json` holds the preparation id, the split hashes, the SHA-256 of every `hf_dataset/` Arrow file (the files Halo reads; the report hashes them at preparation and the stages verify them before use), the pinned source revision (a report without one is refused), the model and dataset revisions, the image tag (`image_digest` is `"unavailable"`: a job cannot resolve the registry digest), the last checkpoint's `global_step`, and for a finished run the best evaluation step and its checkpoint.

`prepare_data.py` refuses, before it opens any output, a destination that is any source file (`train.jsonl`, `validation.jsonl`, `test.jsonl`, `SHA256SUMS`, compared by resolved path and by inode, so a hard link to the other split counts, and a dangling symlink counts too: the resolved target is compared whether or not it exists yet) or the same file as the other destination, and its report records `longest_kept`, the longest retained row. The memtest's width check uses that value, so a preparation that dropped some rows but kept others wider than the trial width is still refused before the GPUs start. A report that dropped rows but records no `longest_kept` is refused too (the overall maximum could be a dropped row): prepare it again. The post-memtest reload check opens every shard with `safetensors.safe_open` on CPU (dtype x shape bytes against each tensor's offsets, tensor names against the header and the index) in addition to the offset-tiling check; it has no fallback when `safetensors` is missing.

The best weights are selected after the run, from the `eval_loss` entries in each saved checkpoint's `trainer_state.json`: Halo refuses `load_best_model_at_end` for a merged EP LoRA checkpoint, so the trainer ends on the last step and `select_best_checkpoint` in `modal_app.py` names the export instead. `save_total_limit: 4` keeps every one of the ~59 GiB merged saves of a ~95-step run, so the best is still there at the end; a NaN or infinite `eval_loss` never wins, the newest checkpoint with a readable `trainer_state.json` is used, and a run with no finite evaluation loss, or whose best step has no committed checkpoint (rotated away), fails instead of reporting completion, with the reason in `RUN.json` (`failure`); delete the losing directories after copying the export out. A resumed attempt carries the evaluation history of the attempt it forked from, so the best step may be a checkpoint of an earlier attempt. Each attempt's `RUN.json` records `resume_source` (`{"attempt_id", "step"}`, or null), written before training starts so a killed attempt keeps it; the search looks in the current attempt, then in the ancestors along that chain, and only at checkpoints with a step at or below the fork step of each link (a later checkpoint of an ancestor belongs to a branch this run did not continue). A resume is refused, and the search stops before an ancestor, whose `RUN.json` records another preparation id, split hashes, Arrow hashes, `max_length` or model revision than the current attempt (the checkpoints of other data or width are no candidates). For a record without `resume_source`, the search follows `resume_from_checkpoint`. A bare legacy resume requires one producer with matching identity. The job checks `RUN.json` under the run name and the attempt records under `_attempts/<run-name>/`. A historical attempt can own a checkpoint it saved in the shared directory after its resume step and up to its recorded final step. The job refuses the resume if ownership is unknown or ambiguous. Selection considers only the named checkpoint in the shared directory and skips earlier evaluations and evaluations inherited from an excluded ancestor.

## Run lora-v1 (2026-12-08)

8×B200 on Modal, image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, `--max-length 98304`, `--eval-cases 300`. Attempt `20261208T045310Z-510fc880`, preparation id `bd0d7a47…`, config SHA-256 `5be43aaa…` (full values in the attempt's `RUN.json`). One epoch, 95 steps, seed 42, over 8,714 training cases (203 of the 8,917 exceed 98,304 tokens and were dropped, never truncated). Validation: a fixed 300-case subset (183 BR, 117 US) of the 1,349 validation cases that fit, chosen per country by hash of the case ID.

| Step | eval_loss |
|---:|---:|
| 25 | 0.5259 |
| 50 | 0.4594 |
| 75 | **0.4550** |
| 95 | 0.4588 |

| Training metric | Value |
|---|---:|
| Mean train loss | 0.403 |
| Training time (`train_runtime`) | 9,787 s (2 h 43 min) |
| Samples per second | 0.617 |
| Tokens attended | 4.66 × 10⁸ (about 47,600 tokens/s across 8 GPUs, about 5,950 per GPU; derived from the two lines above) |
| Answer tokens with loss | 4,252,604 |
| Peak GPU memory (memtest at 98,304) | 135.8–149.0 GiB per GPU |

Best: `checkpoint-75`, uploaded with

```sh
modal run fund_terms/training/sft/push_checkpoint.py \
    --checkpoint lora-v1/20261208T045310Z-510fc880/checkpoint-75 --repo-id gambitech/ft-nemotron-sft-v2
```

to `gambitech/ft-nemotron-sft-v2` (private) at revision `c6cc4ff219bfa910c69b5f3478759f41f63679c9`, 60.46 GiB merged bf16 weights. All four checkpoints and the attempt records are also copied off the volume to local storage, and the volume copies were then deleted.

### Cost (Modal billing report, 2026-12-08)

| Job | Hardware | Outcome | Cost |
|---|---|---|---:|
| `size` ×3 (131,072; 98,304; 98,304 with `--eval-cases 300`) | CPU | Data prepared | $0.70 |
| `memtest` at 131,072 | 8×H200 | Out of memory | $6.22 |
| `memtest` at 131,072, `expandable_segments` | 8×H200 | Out of memory | $1.58 |
| `memtest` at 98,304 | 8×H200 | Out of memory (about 136.75 GiB allocated) | $2.70 |
| `memtest` at 98,304 | 8×B200 | Passed, reload check passed | $14.13 |
| `train` lora-v1, first launch | 8×B200 | Refused by Halo's start-up disk check (`save_total_limit` 6), no training | $2.58 |
| `train` lora-v1 | 8×B200 | Completed, 95 steps | $168.22 |
| `push_checkpoint.py` (checkpoint-75 to the Hub) | CPU | 60.46 GiB uploaded | $2.04 |
| **Total** | | | **$198.17** |

GPU time: 24.4 B200 GPU-hours (22.2 of them in the training run) and 2.1 H200 GPU-hours, at $7.49 and $4.99 per GPU-hour. Modal credits covered $196.03 and the network egress allowance $2.14; the volume ($0.60) fell under free storage. Billed: $0. The later 302 GiB download of the checkpoints to local storage was not yet in the billing report; at the listed $0.04/GiB it would be about $12.

The merged checkpoint’s held-out evaluation used one Brev H100. Estimated inference cost was $3.86 within a $5.85 full allocation. [Paired evaluation of the base and merged checkpoint](../../eval/README.md#paired-brev-evaluation)

## Measured (CPU only, 2026-12-07, local copy `/mnt/hdd1/fund-casegen/dataset`, no SHA256SUMS file there)

Tokens with the pinned chat template, prompt plus answer:

| Split/country | Cases | Mean | p50 | p99 | Max | >65,536 | >98,304 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train BR | 5,688 | 75,483 | 80,856 | 107,009 | 120,169 | 3,975 | 194 |
| train US | 3,229 | 17,846 | 10,825 | 96,064 | 126,691 | 266 | 9 |
| validation BR | 838 | 78,117 | 83,075 | 110,209 | 110,659 | 639 | 13 |
| validation US | 524 | 16,462 | 11,085 | 94,599 | 97,546 | 32 | 0 |

No case exceeds 131,072 tokens; 216 of 10,279 (2.1%) exceed 98,304. Keeping every case needs `max_length` of at least 126,691. Average train case is 54.6k tokens, so about 487M train tokens per epoch (the design doc's 426M was a characters/4 estimate).

## Single-node rerun for judges

From the checkout root, use Halo Blackwell 1.3.0 on eight B200s. The public-image command needs no Modal workspace. It uses the same recipe and checkpoint selector as Modal, with reporting disabled. This relies on Hub access to the pinned data, which remains private during review. Choose a fresh output directory with enough room for the dataset and four merged checkpoints.

```sh
python3 fund_terms/training/sft/retrain.py --out /tmp/fund-terms-v2 --dry-run
python3 fund_terms/training/sft/retrain.py --out /tmp/fund-terms-v2
```

The first command prints the effective configuration. The second prepares the data, trains and reports the checkpoint with the lowest finite validation loss. Add `--audited` and choose another output directory for V6. The measured V2 GPU run used the original Modal launcher. A GPU rerun of the standalone command remains pending.

A weights-only restart reinitializes Adam moments. Treat resumed training as a separate attempt.

## December 13 V2 data replay

We ran the preparation command emitted by the submitted training wrapper at private Halo commit `6d869cbb9caba3aa378514f72f5bbee3015ba56c`. A CPU container used the Halo Hopper 1.3.0 image at `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5` with networking off. We staged the pinned Hub snapshot and base tokenizer beforehand, mounted the Hub cache read-only and used a writable datasets cache. This checks the inputs and the saved dataset. A Blackwell GPU retraining run and public downloads remain unverified.

Run from the private Halo root with a new output directory.

```bash
python3 fund_terms/training/sft/retrain.py --out /tmp/v2 --dry-run
python3 fund_terms/training/sft/prepare_data.py --source hf --eval-cases 300 \
  --max-length 98304 --hf-revision 4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b \
  --out /tmp/v2/prepared
python3 -c 'from datasets import load_from_disk; print(load_from_disk("/tmp/v2/prepared/hf_dataset").num_rows)'
```

The saved dataset reopened with 8,714 training and 300 validation examples (183 BR and 117 US in validation). We excluded 203 training rows and 13 validation rows over the limit. The longest retained row used 98,296 tokens. The prepared JSONL hashes agreed across both local passes. The first pass reached the JSONL stage before a local cache permission error. The second passed all the way through the dataset reload.

| Output | SHA-256 |
|---|---|
| Preparation ID | `bd0d7a47c46703384b10b3c039d3ce29c9b88625e3c6870a70ed795a9e43c7fc` |
| Train JSONL | `c79878e99baa93c4914f222c7535716847e546bd6dccd232dd0bbd9de6bc7203` |
| Validation JSONL | `4b7b1cb7a5cd367b3e295b62a91d110df616cb6134055b38b27194823baba4b3` |
