# Adversarial Review of V5 RL Changes (`50a4a7c2` vs `2b251186`)

Scope: `soft_reward.py`, `build_groups.py`, `select_groups.py`, `preflight_gate.py`, `config/grpo_arm_{a,b}.yaml`, `modal_app.py`, Halo integration, tests, and experiment design. `pytest` is unavailable in system `python3`; pure-Python checks (selection dedup, LR schedule, `z_norm`, reward math) ran directly under `python3`.

---

## Findings

### 1. [BLOCKER] Missing `volume.reload()` causes stale Modal Volume views across containers
- **Location:** `fund_terms/training/rl/modal_app.py:264-307, 329-405, 470-476`
- **Failure scenario:** `main()` calls `cpu_checks("export")` → `train("a")` (`volume.commit()`) → `cpu_checks("params")` → (`--arm both`) `train("b")` → `cpu_checks("params")`. None of `groups_generation`, `cpu_checks`, or `train` calls `volume.reload()`. Warm Modal containers retain their startup snapshot until reloaded. Reusing the warm `cpu_checks` container from `"export"` (likely on `--pilot`/memtest or between arms) makes `cpu_checks("params")` miss `<attempt>/out/checkpoint-*` and `generation.json`, failing with `no safetensors checkpoint` after paying for 8×B200. Reusing the warm 8×B200 container for `train("b")` predates `cpu_checks("params")`'s commit to Arm A's `generation.json`, risking commit conflicts or lost metadata.
- **Fix:** Call `volume.reload()` at entry to `groups_generation`, `cpu_checks`, and `train` before reading `/vol`.

### 2. [BLOCKER] `drop_degenerate_groups: true` breaks G4 memtest (`--pilot`) and bypasses `arm_guard`
- **Location:** `fund_terms/training/rl/config/grpo_arm_{a,b}.yaml:36`, `fund_terms/training/rl/modal_app.py:310-320`, `fund_terms/training/rl/arm_guard.py:80-101`
- **Failure scenario:** G4 memtest (64 rows / 16 longest prompts, merged without `--drop-equal-groups` because long filings often score all-zero under V2's gate) uses `--pilot`. `pilot_spec` keeps `drop_degenerate_groups: true`, while `arm_guard` sizes rows from `kept` (64), not `unequal`. Halo's `tokenize_offline_splits` (`halo/trainers/grpo/offline/group_rows.py:45, 121`) drops all-equal groups before `MultiGroupSampler` (`group_sampler.py:131-137`). With `< 2` unequal groups (`< 8` rows on 8 DP ranks), `arm_guard` passes, 8×B200 loads the 59 GB model, and Halo crashes (`Batch-count equalization left 0 full batches`) or `verify_degenerate_drop` raises on the placeholder eval split. With `>= 2` unequal groups, dropping all-zero long prompts yields a **false-pass memtest** skipping 92k-token rows.
- **Fix:** Set `out["drop_degenerate_groups"] = False` in `pilot_spec()`, and have `arm_guard.training_outlook` count `unequal` groups when `drop_degenerate_groups` is `True`.

### 3. [BLOCKER] `save_steps: 6` + `save_total_limit: 2` on 200 groups (13 steps) deletes `checkpoint-6`
- **Location:** `fund_terms/training/rl/config/grpo_arm_{a,b}.yaml:71-73`
- **Failure scenario:** 200 groups × 4 rows = 800 rows → 100 rows/rank on 8 GPUs → `ceil(100 / 8) = 13` steps (12 full 64-row steps + 1 half-sized 32-row step at `lr = 8.5e-8`). HF Trainer saves at steps 6, 12, and 13. Rotation with `save_total_limit: 2` then **deletes `checkpoint-6`** (the planned midpoint save), keeps near-identical `checkpoint-12` and `checkpoint-13`, wastes a third ~59 GiB write per arm, and makes `halo/checkpoint/parallel/disk_budget.py:104` require `3 × ~63 GB ≈ 189 GB` free per arm (~378 GB across `--arm both` + `v2-export`).
- **Fix:** Use **192 groups** (96/country → 768 rows → exact 12 steps; `save_steps: 6` saves at steps 6 and 12) or set `save_steps: 7` on 200 groups (saves at steps 7 and 13; both kept).

### 4. [BLOCKER] Intra-bucket `source_sha256` deduplication in `select_groups.py` is broken
- **Location:** `fund_terms/training/rl/select_groups.py:261-273` (masked by `seed=0` in `helper_tests/test_helper_select_groups.py:117-126`)
- **Failure scenario:** `candidates` is filtered against `used_sources` only before the `while len(picks) < need` loop. Inside the loop, `candidates.pop(index)` and `used_sources.add(row["_source"])` never prune remaining siblings sharing `row["_source"]`. Multiple versions of one filing in the same `(country, verdict)` bucket are selected together (reproduced locally: **7/20 seeds** pick duplicates in `test_helper_select_groups.py`'s fixture; `seed=0` passed by chance). Also: `select_groups.py:219-221` turns a missing path string in `flag_ids` into `set(path_string)` of characters instead of raising `FileNotFoundError`, and line 260 re-seeds `random.Random(seed)` identically per bucket.
- **Fix:** Inside the loop, add `candidates = [c for c in candidates if c["_source"] != row["_source"]]`; raise `FileNotFoundError` on missing `flag_ids` paths; test dedup across multiple seeds.

### 5. [BLOCKER] `preflight_gate.py` uses population std (`ddof=0`), overstating Halo's `z_norm` (`ddof=1`) by +15.5%
- **Location:** `fund_terms/training/rl/preflight_gate.py:56-63` (`config/grpo_arm_{a,b}.yaml:33`, `helper_tests/test_helper_preflight_gate.py:168-171`) vs `halo/trainers/grpo/objective/advantages.py:22-26`
- **Failure scenario:** Halo (`v1.3.0rc1` / `blackwell-1.3.0` and `HEAD`) computes sample std `np.std(rewards, ddof=1)` (`STD_EPS = 1e-4`). `preflight_gate.py:62` uses `ddof=0`. At `group_size = 4`, `sqrt(4/3) = 1.1547`, inflating all advantages and gaps by **+15.5%**. Borderline selections failing G3c/G3d in training (e.g., true `+0.18`, `-0.22`, gap `0.044`) falsely pass.
- **Fix:** Use sample std (`ddof=1` for `n > 1`, else `1.0`) in `z_norm_advantages`; update test and YAML comments.

### 6. [MAJOR] `warmup_steps: 1` wastes step 1 at `lr = 0`; `lr = 5e-6` over 12 active steps risks near-zero movement
- **Location:** `fund_terms/training/rl/config/grpo_arm_{a,b}.yaml:34-38, 49-52`
- **Failure scenario:** HF `get_cosine_schedule_with_warmup(1, 13)` sets step 0 to `lr = 0.0`, burning 64 long-context forward+backward+KL passes (~8% of GPU spend) for zero update. Over the 12 active steps, `sum(lr) = 3.25e-5` (150× below SFT's `~4.8e-3`, 18× below V3/V4's `~6e-4`). Combined with default `prob_weighted` PG, `kl_beta: 0.04`, and `min_log_prob: -1.0` (zeroing negative-advantage gradients on all tokens with `p < 36.8%`, muting wrong-finding content tokens), merged bf16 LoRA deltas risk being indistinguishable from V2 on the 100-case G8 eval, yielding an inconclusive ~$70 run.
- **Fix:** Set `warmup_steps: 0` (LoRA `B=0` starts at zero delta). Check step-1 log-prob shift, KL, and delta norm in G4 memtest; consider `lr: 1.0e-5`–`1.5e-5` and `min_log_prob: -2.0` if updates are near-noise.

### 7. [MAJOR] Arm B's `w = 0` formula (`0.40 + 0.60*soft`) disagrees with Arm A (`0.30 + 0.70*soft`), confounding A vs B
- **Location:** `fund_terms/training/rl/soft_reward.py:31-37, 215-225` (`tests/test_end_to_end.py:105-111` dropped `b <= a`)
- **Failure scenario:** With **zero** White Circle flags (`w = 0`), Arm B shifts 10 points from findings F1 (`0.70 → 0.60`) to verdict (`0.30 → 0.40`). For a zero-flag group `rewards_a = [0.30, 1.00, 0.0, 0.0]`, Arm A gives the `soft = 0` answer negative advantage (`-0.061`) while Arm B gives positive (`+0.122`), yielding `median_abs_gap = 0.062 > 0.05` in G3d with **zero flags**. Arm B vs A differences are confounded with non-WC reweighting. (`reward_b` is non-negative and monotone in `w`; `parse_answer` edge cases—`<think>`, malformed JSON, invalid/unknown/duplicate findings—are consistent.)
- **Fix:** Make `reward_b(..., w=0) == reward_a`, e.g., `0.30 * (1 - 0.33 * w) + 0.70 * soft * (1 - 0.7 * w)` (`>= 0.20`, monotone in `w`, equal to Arm A when `w = 0`).

### 8. [MAJOR] Cross-script consistency gaps (`select_groups` / `build_groups` / `preflight_gate`)
- **Location:** `fund_terms/training/rl/select_groups.py:145-151, 314-321`, `fund_terms/training/rl/build_groups.py:305-325`, `fund_terms/training/rl/preflight_gate.py:90-128, 227-246`
- **Failure scenarios:**
  1. `select_groups.flag_ids_from_rows` checks only `case_id` presence—not `transcript_hash`, `_valid_flags` (probe rows missing `UNRESOLVED`), `group_size == 4`, or length caps (`92160`/`6144`); selected cases can be dropped by `merge`, breaking the 100/100 quota.
  2. `build_groups.py:305-307` drops a group as `bad_flags` if a gated-out answer lacks an applicable policy key, while `preflight_gate.py:113` short-circuits in `reward_b` before `wc_share` and accepts it.
  3. `build_groups.py:323` calls `reward_b` outside `try/except` (unlike `_reward` at line 319), so unexpected scoring errors abort `merge` instead of counting `scoring_errors`.
  4. `preflight_gate.py:235-236` skips `resolve_generation` when `(root / "arm_a.jsonl").exists()`, bypassing `_check_content`; `_groups_dir_check` checks only sorted reward multisets (ignoring prompt/completion alignment and `report.json` `verified`/`reward`/`lengths`); `recompute` omits `split == "train"`, `prompt_mismatch`, `source_sha256` uniqueness, `BR`+`US` presence, and length-advantage correlation.
  5. `select_stratified` drops `_rank`'s version interleaving, weighting purely by Arm A spread (uniform `1.0` for `approvable`, biased toward mixed-verdict/simpler templates in `not_approvable`).
- **Fix:** Validate `transcript_hash`, `_valid_flags`, and `group_size` in `select_groups.py`; compute `score_answer` once inside `try/except` in `build_groups.py`; always call `resolve_generation` in `preflight_gate._groups_dir_check` and check `split == "train"`, `prompt_mismatch`, `_valid_flags`, `source_sha256` uniqueness, countries, and `report.json`.

### 9. [MAJOR] `cpu_checks` 16 GiB RAM risk in `param_check.compare`; cheap JSON guards still run on 8×B200
- **Location:** `fund_terms/training/rl/modal_app.py:74, 273-307, 353-386`, `fund_terms/training/rl/param_check.py:60-83`
- **Failure scenario:** `param_check.compare` keeps every `safe_open` handle open across both ~60 GiB checkpoints (~120 GiB mapped) and casts both tensors to `.float()` (`param_check.py:78`), adding ~4–6 GiB transient RAM on `lm_head`/`embed_tokens` plus PyTorch and Modal FUSE cache under an untested 16 GiB limit (previously ran on 8×B200's TB-scale RAM). Meanwhile `require_verified`, `reward_spec`, `lengths`, `--generation`, and `arm_guard` still run inside `train()` *after* booting 8×B200.
- **Fix:** Compare same-dtype tensors without `.float()`, close/evict shard handles (or bump `CPU_CHECK_MEMORY` to `32768`), and move JSON/`arm_guard` checks into `cpu_checks("export")`.

### 10. [MAJOR] `ep_buffer_backend` defaults to `elastic` at 92k tokens/rank (SFT required `legacy`)
- **Location:** `fund_terms/training/rl/config/grpo_arm_{a,b}.yaml:20` vs `fund_terms/training/sft/configs/nemotron-3.5-lightning-ep8-lora-fund-terms.yaml:34-39`
- **Failure scenario:** `halo/configs/parallelism_arguments.py:179-181` warns `elastic` EP8 deadlocks DeepEP combine against FSDP2 at ~64k+ tokens/rank. Unlike the 1-step KL-off memtest, V5 runs 13 steps × 8 microbatches × 2 forwards (policy + adapters-off KL ref, verified via `install_ep_aware_disable_adapter` at `halo/trainers/distributed_trainer.py:546-547`) up to 92k tokens.
- **Fix:** Set `ep_buffer_backend: legacy` in both arm YAMLs and verify in G4 memtest.

### 11. [MINOR] Dead `num_eval_examples: 10` maps 100 placeholder rows at startup
- **Location:** `fund_terms/training/rl/config/grpo_arm_{a,b}.yaml:82` (`scripts/training/grpo/offline.py:162-176`)
- **Failure scenario:** With `test_size: null` and `eval_strategy: "no"`, Halo builds a 100-row placeholder `ds["test"]` (`halo/data/sources/corpus.py:68`) and, with `generate_eval_examples=True` default, maps `prepare_generative_row` over 100 long prompts for a callback that never fires.
- **Fix:** Set `generate_eval_examples: false` and drop `num_eval_examples: 10`.

### 12. [MINOR] `reward_spec()` omits arm-B weights; `REPO_IGNORE` omits `**/.env.*`
- **Location:** `fund_terms/training/rl/soft_reward.py:47-56`, `fund_terms/training/rl/modal_app.py:106-107`
- **Failure scenario:** Editing `B_BASE`/`B_CLEAR`/`B_FINDINGS` without bumping `FORMULA` bypasses `modal_app.py:360`'s stale-group check; nested `.env.local` misses `.env.*` and `**/.env`.
- **Fix:** Include `b_base`/`b_clear`/`b_findings` in `reward_spec()`; add `**/.env.*` to `REPO_IGNORE`.

### 13. [MINOR] Test gaps and README drift
- **Location:** `fund_terms/training/rl/tests/test_task_score_round3.py:15-17`, `tests/test_local_smoke_checks.py:34`, `helper_tests/test_helper_*.py`, `fund_terms/training/rl/README.md:32, 182`
- **Failure scenario:** No assertions were covertly weakened (`skipif` guards untracked local fixtures; `test_end_to_end.py` dropped `b <= a` due to Finding #7), but missing tests missed Findings #1, #2, #4, #5, and #8 (`test_helper_modal_cpu.py` is AST-only; `resolve_generation` in `preflight_gate` is untested). `README.md:32` still describes old GPU `param_check` / `whitecircle` Secret flow, and line 182 shows `--per-country 500` (`--top` is cleanly removed).
- **Fix:** Add behavioral tests for multi-seed dedup, `ddof=1`, `preflight_gate` `resolve_generation`, `volume.reload()`, and `pilot_spec` + `drop_degenerate_groups`; update `README.md:32, 182`.

---

## Verdict: **GO AFTER FIXES**

Core V5 design (verdict+consistency gate, stratified quota, `z_norm` + `grpo` loss, adapters-off KL via `install_ep_aware_disable_adapter`, CPU preflight/checks, no remaining `a - wc_penalty` or `--top` paths) is sound. Hold paid Modal runs until Blockers **#1–#5** (and Majors **#6–#10**) are fixed and verified on CPU + G4 memtest.
