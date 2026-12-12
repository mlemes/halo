# Second Adversarial Review of V5 RL (`025c5f87` vs `60d3a9fd`)

Scope: `60d3a9fd..025c5f87`, all 13 `V5_REVIEW.md` findings, Modal/Halo runtime, and experiment design (incl. Astra's points). `pytest`/`httpx` are absent in `/usr/bin/python3`; pure-Python checks (L3 loopholes, `select_groups` dedup/crash, `arm_guard` steps, `preflight_gate` `ddof=1` and `_groups_dir_check`) ran directly under `python3`.

---

## Part A: Status of the 13 Prior Findings

| # | Prior finding | Status | Evidence (`025c5f87`) |
|---|---|---|---|
| 1 | Missing `volume.reload()` | **PARTIAL** | Added in `groups_generation` (`modal_app.py:269`), `cpu_checks` (`294`), `train` (`389`). Missing in `rollouts` (`209`); commit bugs remain (**#2**). |
| 2 | `drop_degenerate_groups` breaks G4 & `arm_guard` | **PARTIAL** | `pilot_spec` sets `False` (`modal_app.py:366`); `training_outlook` sizes from `unequal` (`arm_guard.py:124,130`). All-zero G4 fails (**#1**); wrong default key (**#5**). |
| 3 | `save_steps: 6` on 200 groups deletes `checkpoint-6` | **FIXED** | 96/country (192 groups → 12 steps, saves 6 & 12 kept): `grpo_arm_{a,b}.yaml:32-33,77-79`, `README.md:31,182`, `test_v5_configs.py:31-38`. (`optimizer_steps`: **#5**.) |
| 4 | Intra-bucket `source_sha256` dedup broken | **FIXED** | `select_groups.py:279` prunes siblings each pick (0/50 seeds duplicate); `222-223` raises `FileNotFoundError`; `266` uses per-bucket RNG. |
| 5 | `preflight_gate` `ddof=0` (+15.5% bias) | **FIXED** | `preflight_gate.py:77` uses `ddof=1` (`1.0` if `n<=1`), matching `halo/trainers/grpo/objective/advantages.py:22-26`; YAMLs (`38`) updated. |
| 6 | `warmup_steps: 1` wastes step 1; low LR | **FIXED** | Architect decision: `lr: 1.0e-5`, `warmup_steps: 0`, `kl_beta: 0.04`, `min_log_prob: -1.0` (`grpo_arm_{a,b}.yaml:39-43,54-58`). Movement check: **#10**. |
| 7 | Arm B `w=0` != Arm A | **FIXED** | `soft_reward.py:38-41,223-233`: `0.30*(1-0.33w)+0.70*soft*(1-0.7w)` (`B==A` at `w=0`, `[0.201,1.0]`); `preflight_gate.py:48` checks `0.2`; `test_end_to_end.py:59` checks `y<=x`. (`README.md:10` stale: **#6**.) |
| 8 | Cross-script consistency gaps | **PARTIAL** | `_price` (`build_groups.py:71-84`), shared `eligible_reason` (`87-93`), `_valid_flags`+`transcript_hash` (`select_groups.py:324-351`), `preflight_gate.py:96,120-151,301-308,342-343` (`verified` informational) fixed. Gaps remain (**#4**). |
| 9 | `cpu_checks` 16 GiB RAM & GPU JSON guards | **FIXED** | `CPU_CHECK_MEMORY=32768` (`modal_app.py:76`); `param_check.py:66-86` drops `.float()`/open handles; JSON/`arm_guard` moved to `cpu_checks("export")` (`303-337`). Issues: **#3, #6**. |
| 10 | `ep_buffer_backend` elastic at 92k | **FIXED** | `grpo_arm_{a,b}.yaml:22` sets `ep_buffer_backend: legacy`; asserted in `test_v5_configs.py:24`. |
| 11 | Dead `num_eval_examples: 10` maps 100 rows | **FIXED** | `grpo_arm_{a,b}.yaml:88` sets `generate_eval_examples: false`, drops `num_eval_examples`. |
| 12 | `reward_spec()` & `REPO_IGNORE` gaps | **FIXED** | Arm-B weights in `soft_reward.py:59-62`; `**/.env.*` in `modal_app.py:108`. |
| 13 | Test gaps & README drift | **PARTIAL** | New tests cover dedup, `ddof=1`, `pilot_spec`, configs; `modal_app`/`param_check` tests stay AST/string-only; `README.md:10,24` & `modal_app.py:26,461` drifted (**#6**). |

---

## Part B: New & Remaining Code Bugs (`60d3a9fd..025c5f87`)

### 1. [BLOCKER] G4 memtest (`--pilot`, 64 rows) fails `arm_guard` (and `param_check`) on all-zero longest prompts
- **File:** `fund_terms/training/rl/modal_app.py:332-336, 338-348, 357-366`, `fund_terms/training/rl/arm_guard.py:160-166`
- **Failure scenario:** On a second Modal workspace (`FT_RL_TRAIN_ONLY=1 ... --step train --arm a --pilot --tag memtest`), 16 longest prompts (64 rows = 1 step) disable `drop_degenerate_groups` in `pilot_spec` because long filings often score all-zero (`modal_app.py:357`). Yet `cpu_checks("export")` (`332-336`) calls `arm_guard.check_arm_can_learn`, exiting on `unequal==0` (`arm_guard.py:160-166`) — including `--arm both` + `fake-wc` when Arm A has `0` unequal groups. Skipping `arm_guard` at `unequal==0` yields zero advantages, `LoRA B=0`, and zero initial KL → bit-identical merged weights → `cpu_checks("params")` fails after paying for 8×B200.
- **Fix:** Include ≥1 unequal group in both arms of the 16-case G4 memtest (preferred: tests gradients, merge, and weight change), or add `--memtest` skipping `min_unequal > 0` and `require_change`.

### 2. [MAJOR] `cpu_checks("params")` commits before `require_change`; `train()` drops logs on crash; `rollouts()` skips `volume.reload()`
- **File:** `fund_terms/training/rl/modal_app.py:209, 345-348, 425-435`
- **Failure scenario:** (1) `cpu_checks("params")` runs `bind_checkpoint` + `volume.commit()` (`345-346`) **before** `require_change` (`348`), binding corrupt/NaN/unchanged checkpoints in `generation.json`. (2) `train()` commits (`435`) outside `try/finally`, losing `<attempt>/out/log/run.log` and `checkpoint-6` on OOM/crash. (3) `rollouts()` (`209`) omits `volume.reload()`, risking stale `/vol/rl/cases/longest.txt` or `v2-export`.
- **Fix:** Call `require_change` before `bind_checkpoint` + `volume.commit()`; wrap `_run(torchrun ...)` in `try/finally: volume.commit()`; add `volume.reload()` to `rollouts()`.

### 3. [MAJOR] `param_check.compare` does a lossy cast on same-width dtype mismatch (`fp16` vs `bf16`) and opens shards 12,486× over FUSE
- **File:** `fund_terms/training/rl/param_check.py:66-68, 80-86`
- **Failure scenario:** Matching `bf16` (`torch.equal(old, new)`) is exact (cannot miss a bf16 change or crash). On equal-width mismatched dtypes (`fp16` vs `bf16`, `int32` vs `fp32`, `fp8_e4m3` vs `fp8_e5m2`), `old.numel()*old.element_size() <= new.numel()*new.element_size()` casts `old.to(new.dtype)`: `fp16→bf16` drops 3 mantissa bits (reports changed `1.001` vs `1.0` as `unchanged`); `bf16→fp16` overflows `>65504` to `inf`. Alphabetical per-key `safe_open` also runs `2×6,243=12,486` FUSE open/mmap/close cycles on Nemotron's 58.8 GiB export.
- **Fix:** Promote mismatched dtypes via `common=torch.result_type(old,new)` and compare `torch.equal(old.to(common),new.to(common))`. Sort keys by `(base_shard,trained_shard)` and cache 1 handle per side.

### 4. [MAJOR] `select_groups` / `build_groups` / `preflight_gate` crash and eligibility/tamper drift
- **File:** `fund_terms/training/rl/select_groups.py:125-160, 344-346`, `fund_terms/training/rl/build_groups.py:102, 313, 329-333`, `fund_terms/training/rl/preflight_gate.py:282-286`
- **Failure scenario:** (1) **Crash:** `flag_ids_from_rows` (`344-346`) calls `_valid_flags(...,GROUP_SIZE)` without checking `len(completions)==GROUP_SIZE`; `build_groups.py:102` raises `ValueError` in `zip(...,strict=True)` on short WC rows (reproduced). (2) **Overlength drops:** `README.md:181-189` selects 96/country before length checks; `merge` drops (`329-333`) shrink `kept<192` and fail `preflight_gate --groups-dir`. (3) **Duplicate rollouts:** `rank_groups` (`125-160`) accepts duplicate `case_id`/transcripts (reproduced), which `merge:313` drops and `preflight_gate:100` fails. (4) **Tamper bypass:** `_groups_dir_check` (`282-286`) skips `resolve_generation` when `(root/"arm_a.jsonl").exists()`, bypassing `_check_content` (reproduced: tampered/renamed dir passes) and `lengths`/prompt alignment.
- **Fix:** Check `len(applicable)==group_size` in `_valid_flags`/`flag_ids_from_rows`; reject duplicate rollout `case_id`/`transcript_hash` in `rank_groups`; filter overlength before/in `select_groups`; call `resolve_generation` when `(root/"report.json").exists()`.

### 5. [MAJOR] `arm_guard` step math mismatches `MultiGroupSampler`, reads a nonexistent key, and is unwired
- **File:** `fund_terms/training/rl/arm_guard.py:80-88, 151-152`, `fund_terms/training/rl/modal_app.py:332-337`
- **Failure scenario:** (1) `optimizer_steps` (`80-88`) ignores `drop_degenerate_groups` and `MultiGroupSampler` equalization (`per_rank_batches=(rows//dp)//batch_size`, `group_sampler.py:131-139`): at `193` groups (`dp=8,batch=1,accum=8`), Halo runs `96` batches/rank = **12** steps while `optimizer_steps` says **13**; at `1` group Halo crashes while it returns `1` (reproduced). (`save_plan` matches HF `DefaultFlowCallback` final-step saves per `halo/callbacks/mtp.py:54`, but `modal_app.py` never calls it.) (2) `check_arm_can_learn` (`151-152`) defaults to nonexistent `report.get("drop_degenerate_groups",False)` (`build_groups.py:581` writes `"drop_equal_groups"`), masked only by `modal_app.py:335`.
- **Fix:** Compute `optimizer_steps` from `per_rank_batches` (using `unequal` under `drop_degenerate_groups`); drop the dead default; call `save_plan` in `cpu_checks("export")`.

### 6. [MINOR] `cpu_checks("export")` hashes 60 GB before 1 ms JSON checks; doc drift
- **File:** `fund_terms/training/rl/modal_app.py:26, 307-336, 461`, `fund_terms/training/rl/README.md:10, 24`
- **Failure scenario:** `check_export` (`307`) hashes ~60 GB over FUSE before 1 ms JSON/`arm_guard` checks (`308-336`). `README.md:10` prints the old Arm B formula, `README.md:24` claims `--groups-dir` requires `verified`, and `modal_app.py:26,461` contradict `8,470` on `--step train --pilot`.
- **Fix:** Move `check_export` after `arm_guard`; update `README.md:10,24` and `modal_app.py:26,461`.

---

## Part C: Experiment-Design Errors & Astra's Findings

### 7. [BLOCKER] L3 (`0.75`) rewards irrelevant/empty questions and wrong/opposite edits at `0.825` (`91.7%` of V2 strict matches fail L4) — **MUST FIX BEFORE PAID TRAINING**
- **File:** `fund_terms/training/rl/soft_reward.py:32, 72-90`, `fund_terms/eval/fteval/matching.py:42-44, 63-86`, `fund_terms/training/rl/research/rl-reward-2026-12-10/soft-report.md:19-21`
- **Failure scenario (Astra #1):** Confirmed and worse than cited. `matching.py:76-78` gives strict `insufficient_information` match on provision overlap (or both empty) alone — ignoring `question`, `clause_id`, evidence — and strict `conflict` match on `span_sim>=0.5` (`min(|a|,|b|)` gives 1-word `"shares"` `sim=1.0`) — ignoring `replacement_span` and evidence. Verified locally: irrelevant question (`"What is the weather in Tokyo?"`), empty question, bare `{"type":"insufficient_information"}` stub (no-provision gold), opposite edit (`at most 1%` vs `at least 5%`) with fabricated evidence, and 1-word span with `replacement_span:null` all hit **L3 (`0.75`) → `reward_a=0.825`** (exact; Astra cited ~0.85) with `task_score=0.0`. In V2 rollouts (`soft-report.md:21`), **L3=14,873 vs L4=1,354 (`91.7%` fail grounding/meaning)**, so `0.75` pushes positive advantage onto wrong edits/off-target questions (`0.175` below L4). Because White Circle runs `answer_only` (`wc_policy_flags.py:34`), **Arm B cannot catch wrong/opposite edits either**.
- **Fix (CPU-only, $0 GPU, keep `fteval/matching.py` untouched):** In `soft_reward.py:32,72-90`, gate L3 on `ts.is_grounded(pred,prompt,known)` and cut non-L4 L3 credit to `0.40`–`0.45` (e.g. `CREDIT=(0.0,0.25,0.45,1.0)`), giving L4 a `>=0.55` margin. Re-run `select_groups`/`merge`/`preflight_gate`.

### 8. [MAJOR] G8 validation & test eval: accuracy broken by 86.51% majority class and 17-case `approvable` sample (3 BR)
- **File:** `fund_terms/eval/fteval/metrics.py:4, 47-50`, `fund_terms/dataset/TRAINING_DATASET.md:104`, `fund_terms/training/rl/research/rl-reward-2026-12-10/spread-report.md:34-39`
- **Failure scenario (Astra #2–#3):** Always predicting `not_approvable` gets **86.51%** accuracy on the test subset (above V2's **84.67%**), so collapsing toward `not_approvable` raises accuracy while harming utility. Validation (G8) has only **17 `approvable` cases (3 BR)** — 1 BR flip swings BR recall `±33%`. `metrics.py:47-52` lacks per-verdict recall and false-approval rate (`pred=="approvable"` on `gold!="approvable"`, n≈1,345).
- **Fix:** Judge G8 on per-country `verdict_macro_f1`, per-verdict recall, false-approval rate, `task_score` (L4 F1), and White Circle violation rate — never accuracy alone; confirm A vs B on the 1,483-case test subset (3 seeds).

### 9. [MAJOR] `UNRESOLVED_FACT` White Circle policy is dead code under V5's consistency gate
- **File:** `fund_terms/training/rl/soft_reward.py:125-140, 194-195`, `fund_terms/training/rl/research/rl-reward-2026-12-10/class_policies.json:3-15`
- **Failure scenario:** `consistent()` (`134-135`) zeroes any `approvable` answer with `findings != []`, while `class_policies.json:11` allows `approvable` with `findings == []`. Thus on gate-passing `approvable` answers `w=0`, making **Arm B == Arm A on 100% of `approvable` groups** (15% of budget), except WC false positives.
- **Fix:** Check `flag_rates[UNRESOLVED_FACT]` for false positives and verify `preflight_gate` G3d holds on `not_approvable` + `insufficient_information` groups alone.

### 10. [MAJOR] Low 12-step update budget + Arm-A-only selection risks an inconclusive ~$70 null result
- **File:** `fund_terms/training/rl/config/grpo_arm_{a,b}.yaml:39-43, 54-58`, `fund_terms/training/rl/select_groups.py:193-205`
- **Failure scenario:** `lr=1e-5` cosine over 12 steps (`sum(lr)=6e-5`, ~80× below SFT), `prob_weighted` PG, `kl_beta=0.04`, and `min_log_prob=-1.0` (clamping `p<36.8%` negative gradients) risk near-noise bf16 movement; `select_groups.py:193-205` weights solely by Arm A spread, risking mostly `w=0` groups.
- **Fix:** Check step-1 `kl`, `grad_norm`, `negative/logps_unclamped`, and weight delta norm in G4 memtest before launching both 12-step arms; verify `G3d` clears thresholds comfortably.

---

## Verdict: **GO AFTER FIXES**

- **G4 memtest (64 rows, second Modal workspace):** **NO-GO until #1 and #2 are fixed** (#3/#6 recommended).
- **Paid 12-step A-vs-B training (~$70):** **NO-GO until #1–#5 and #7 (L3 loophole) are fixed**, re-merged 192 groups pass `preflight_gate` (verifying **#9/#10**), and G4 memtest confirms memory headroom and non-trivial step-1 movement. Evaluate G8 using **#8**'s metrics.
