# Third Review of V5 RL (`d994f758` vs `9e292234`), Sonnet

Method: read the full diff of `modal_app.py`, `param_check.py`, `arm_guard.py`, `soft_reward.py`, `select_groups.py`, `preflight_gate.py` and `build_groups.py`. I checked `arm_guard` against `halo/trainers/grpo/offline/group_sampler.py:19-58,118-139` and `group_rows.py:45`. I also read the changed test diffs.
**I could not run pytest or torch.** Both were denied in this non-interactive session, so every status below is from reading code, not from execution. The same applies to the `result_type` claim in N1.

## A. Status of the V5_REVIEW_2 findings

| # | Status | Evidence |
|---|---|---|
| A1 reload/commit | FIXED | `rollouts()` now calls `volume.reload()` (`modal_app.py:215`). `params` verifies before it binds and commits (`381-391`). `train()` commits in `finally` (`468-480`). |
| A2 `drop_degenerate_groups` | FIXED | The dead `report.get("drop_degenerate_groups")` default is gone (`arm_guard.py:166-172`). `cpu_checks` passes the spec's value (`modal_app.py:339-345`). `pilot_spec` still forces `False`. |
| A8 cross-script | PARTIAL | `_valid_flags` and `flag_ids_from_rows` check `len==GROUP_SIZE` (`build_groups.py:102`, `select_groups.py:385`). `rank_groups` rejects duplicate `case_id` and transcript hash (`select_groups.py:134-143`). `_groups_dir_check` resolves whenever `report.json` exists (`preflight_gate.py:305`). The overlength filter is opt-in (see N3). |
| A13 tests and docs | PARTIAL | README and docstrings were updated. I did not read the 268 new lines in `test_helper_modal_cpu.py` closely enough to say whether they are behavioural or AST-only. |
| B1 G4 all-zero | FIXED, by process | The memtest README now requires at least 1 unequal group per arm. `arm_guard` still hard-fails at `unequal==0` and nothing builds that ID list for you (N2). `--memtest` (`modal_app.py:384-387`) skips only `require_change`. |
| B2 | FIXED | See A1. `require_change` now runs before `bind_checkpoint` (`381-388`). |
| B3 `param_check` | FIXED | Matching dtypes use `torch.equal` (`param_check.py:119`). Mismatched dtypes promote through `result_type`, so `fp16→bf16` no longer drops precision. Keys sort by `(base shard, trained shard, key)` (`108`) and `_ShardReader` keeps one handle per side, which cuts the opens. A changed tensor cannot be reported unchanged on the same-dtype path. Caveat in N1. |
| B4 select/build/preflight | FIXED | Crash, duplicates and the resolve bypass are fixed. Residual: N3, N4. |
| B5 `arm_guard` | FIXED | `optimizer_steps` reproduces `per_rank_batches=(rows//dp)//batch`, then `ceil(/accum)` (`arm_guard.py:79-109`). `MultiGroupSampler` gives each rank `rows//dp` at minimum (`group_sampler.py:35-37`) and `rank_min` takes the minimum. Under `drop_degenerate_groups` only unequal groups reach the sampler (`group_rows.py:45`). The 192-group, 4-row, dp=8, accum=8 case gives 12 steps. `save_plan` is wired in (`modal_app.py:351-363`) and fails if the final step is unsaved or a save is rotated out. |
| B6 JSON before hashing | FIXED | `check_export` now runs last (`modal_app.py:369`). |
| C7 L3 loophole | FIXED | `CREDIT=(0,0.10,0.35,1.0)`, and L3 requires `is_grounded` (`soft_reward.py:84-91`). Strict implies lenient in `matching.py:63-86`, so an ungrounded strict match lands at L2 and never drops to L1. `is_grounded` is inside the `ts._MALFORMED` try, so malformed findings do not raise. The soft F1 formula is unchanged. The arm B formula is unchanged (`0.30*(1-0.33w)+0.70*soft*(1-0.7w)`). `FORMULA="v3"` invalidates old groups, which is intended and forces a rebuild. Residue: an irrelevant but non-empty question, or an opposite edit with a differing replacement, is still grounded and gets 0.35. That is now a 0.65 margin below L4 instead of 0.25. |
| C9 UNRESOLVED_FACT | PARTIAL | Only informational diagnostics were added (`preflight_gate.py:398-405`). The Arm B == Arm A overlap on approvable groups is measured but not gated, which is acceptable. |
| C10 low update budget | NOT FIXED (process) | Nothing automates the check of step-1 `kl`, `grad_norm` or weight delta. `--memtest` also disables the only weight-change check, so G4 cannot show that learning moves the weights. |

Not weakened. The removed test assertions were the old `report`-default behaviour and the old `bind<require` ordering, and both were replaced by the new semantics.

## B. New findings

**N1 [MAJOR, unverified] `param_check.py:117-119`: `torch.result_type` may raise on float8.** I could not run torch to confirm. My recollection is that `torch.promote_types` refuses to promote float8 types with anything other than themselves. If the V2 export holds float8 tensors and the trained save holds another dtype, `compare` raises a `RuntimeError` after the 8xB200 spend, instead of a clean `SystemExit`. The old `.to()` path did not fail this way.
Fix: wrap the promotion in `try/except`, compare `old.float()` with `new.float()` per tensor for that rare key, and add a CPU test with float8 vs bf16.

**N2 [MINOR] `modal_app.py:332-346` and `arm_guard.py:160-166`: the memtest unequal-group requirement is documentation only.** A memtest merge where an arm has `unequal==0` fails `cpu_checks("export")`. It fails before GPU spend, so it is safe but annoying. Nothing builds the 16-case ID list with ≥1 unequal group per arm, so the operator has to pick it by hand.
Fix: add a small helper to `longest_ids.py` or `select_groups.py`, or note the exact command in the README.

**N3 [MINOR] `select_groups.py:~404-426`: the length filter is opt-in.** If `--tokenizer`, `--max-prompt-tokens` and `--max-completion-tokens` are omitted, `merge` can still drop overlength groups. The result is `kept<192` and a `preflight_gate --groups-dir` failure. That is loud, so it is not silent.
Fix: make the caps required for the final selection run, or have `preflight_gate` print the remedy.

**N4 [MINOR] `preflight_gate.py:305`: deleting `report.json` selects the flat, unverified branch.** The tamper check is skipped when `arm_a.jsonl` exists without a `report.json`. That is documented as the local smoke layout. The Modal train path still re-checks `verified` and the generation in `train()`, so it is not exploitable there.

**N5 [MINOR] `modal_app.py:468-480`: a failing `volume.commit()` in `finally` can mask the training exception.** Low probability.

**N6 [MINOR, process] No GPU-side evidence in G4.** `--memtest` skips `require_change`. A step with all-zero advantages and a zero-initialised LoRA B would pass `require_finite`. Reading step-1 `kl` and `grad_norm` from `run.log` by hand is the only guard.

No BLOCKER found.

## Verdict: GO AFTER FIXES

- **Paid G4 memtest: GO**, provided the memtest merge contains ≥1 unequal group per arm and someone checks step-1 `grad_norm` and `kl` in `run.log`. Run pytest locally first, because I could not.
- **Paid 12-step training: GO AFTER** N1 is resolved (cheap, and it prevents a post-spend crash), the 192 groups are rebuilt under reward `v3`, `preflight_gate` passes with the length caps supplied, and the G4 step-1 movement is confirmed.
