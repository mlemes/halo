# Local smoke test of the SFT and RL frameworks

`run_local_smoke.sh` runs the whole Fund Terms training chain on one consumer GPU, with no paid compute and no external API:

1. Data preparation, including the overlength filter.
2. Halo LoRA SFT.
3. Best-checkpoint selection and the reload check.
4. vLLM serving with the Modal app's reasoning parser and serve flags.
5. Rollout collection: four single-turn answers per case, no tool declaration.
6. Faked White Circle flags (`build_groups.py fake-wc`).
7. The two matched arm files.
8. Halo offline GRPO on both arms.

It checks that the pieces fit together. It says nothing about model quality, memory or speed at the real scale.

## Model and data

- **Model:** a 17M-parameter random Nemotron-H, built by Halo's own test helper (`tests/common/tiny_models.py`) as `TINY_NEMOTRON_H_NO_LATENT_FAMILY`, "Nemotron 3.5 Lightning's shape: no latent". It has the module types Lightning has (Mamba, attention, routed and shared experts) and **no** latent projections (`moe_latent_size` is `null`; `build_tiny.py` asserts it and that no parameter name contains `latent`). It uses the pinned Lightning tokenizer and chat template (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`).
- **Data:** the 96 shortest train cases and the 16 shortest validation cases of the 2026-12-06 SFT build, unmodified. All are US cases of 5.2k–6.3k tokens.

## Run

```sh
export HALO_VENV=/mnt/hdd1/halo-local/venv          # uv sync --frozen --no-install-package causal-conv1d --no-dev --extra modal
export VLLM_VENV=/mnt/hdd1/halo-local/vllm-venv     # uv pip install vllm==0.27.1
export DATASET=/mnt/hdd1/fund-casegen/dataset WORK=/mnt/hdd1/halo-local/work-r7   # new or empty: the script refuses a used WORK
export HF_HOME=/mnt/hdd1/halo-local/hf-home
fund_terms/training/local_smoke/run_local_smoke.sh
```

## Asserted by the script (run of 2026-12-07, work-r8; RTX 3070 8 GB, Halo 1.3.0, torch 2.11.0+cu130, vLLM 0.27.1)

Latest run: 2026-12-09, work-r12, single-turn pipeline with LoRA GRPO arms, exit 0. If `/` is short of space, point `XDG_CACHE_HOME`, `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR` and `TRITON_CACHE_DIR` at a larger disk: vLLM's compile cache fails with `No space left on device` otherwise. Its merge kept 7 of 7 groups, the GRPO row had a one-message prompt (5,336 tokens) and completions of 22 to 539 tokens, and each arm changed 56 of 89 tensors versus V2, including all 48 routed experts. The table below is the 2026-12-07 run.

Values are from the run on the committed tree after review round 7 (`9d2d6ab6`). The script exits 0 in about 4 minutes. Each line below is one assertion; the run writes the measured values to `$WORK/asserted.json` and prints them last. The values are from that run; the assertions are the contract.

| Check (`checks.py` or inline) | Asserts | Value in the run |
|---|---|---|
| `build_tiny.py` | `moe_latent_size` is null and no `latent` parameter | 16,975,920 parameters |
| `prepare_data.py` | 96 + 16 cases kept at 7,168 tokens, none dropped; at 6,000 some are dropped, never truncated, and kept + dropped = 112 | at 6,000: validation 4 kept, 12 dropped |
| Base vs V2 routed experts (`param_check`) | every `mixer.experts.N.{up,down}_proj` of the base (3 MoE layers x 8 experts x 2 = the config's count) is in the V2 export with its shape and finite; at least one moved; a missing key fails | 48 of 48 present, 48 changed |
| SFT labels (`checks.py sft-labels`) | Halo's row path plus completion-only collator on a real row with findings: supervised labels equal their input ids, form one span, and decode to the assistant header, `<think></think>`, the exact gold answer and `<|im_end|>`, with no prompt text. Halo's span policy supervises the header too (`include_marker`) | 140 of 5,368 tokens |
| Near-miss reward (`checks.py near-miss`) | through `task_score.score_case_completions` on a real case with exactly one conflict finding: gold 1.0, gold plus a spurious finding strictly between 0 and 1, a worsening edit and a wrong verdict exactly 0 | 1.0, 0.667, 0.0, 0.0 |
| `merge` report | the merge runs with `--allow-unverified` (digest from the file itself) and `--export-dir` (rollout manifest and export digest still checked) and publishes `generations/<id>/` plus `CURRENT`; the report carries the export digest; lengths from Halo's renderer, prompt cap 16,384 and completion cap 1,024 respected, every kept group counted; both arms have an unequal-reward group (`arm_guard`) | 7 groups, max prompt 5,863, max completion 545 |
| GRPO labels (`checks.py grpo-labels`) | Halo's `render_offline_grpo_row` and `tokenize_prompt_completions` on a real arm row (one user turn): the row's columns are `prompt`, `completions` and `rewards`, the prompt ids hold the case prompt and no tool section, and the arm config declares no tool column; the completions go through Halo's `OfflineGRPODataCollatorWithPadding` together with one extra shortened completion, and each is read back through `completion_attention_mask`: the masked ids equal the completion ids, padding is masked and holds the pad id; each completion's ids decode to the header, `<think></think>`, the final answer once, and `<|im_end|>`; no final answer in the prompt, no history in a completion | prompt 5,779 tokens, completions 22 / 533 / 539 / 537 |
| Both GRPO arms (`param_check`) | every tensor present, shape equal, finite; some moved from V2, including routed experts; the arms differ from each other | 74 and 73 of 89 tensors moved, 48 of 48 routed experts; 74 differ between arms |

What also has to hold for the script to reach those lines: SFT trains 24 steps, the best checkpoint is selected and `RELOAD_CHECK` passes, vLLM serves with the Modal app's serve flags, four single-turn answers are sampled per case, and both GRPO runs complete.

### Historical numbers (not asserted)

Measured once, before this version of the script; not checked by it.

- Halo test suites in the Halo env on 2026-12-07: SFT 63 passed, RL 182 passed, fteval 22 unit and 39 acceptance tests. The RL suite is now run by hand: `pytest fund_terms/training/rl -q` (231 passed).
- SFT eval loss 11.74 to 11.70 over 24 steps (a random model; no meaning).
- The injected reference answer and the fake White Circle flags bypass reward discrimination, so the arms' reward spread in this run says nothing about it; the near-miss check above is the discrimination test.
- The earlier tiny model had latent projections; its numbers (59 of 95 tensors changed in the merged export, 35-37 tensors moved per arm) do not carry over.

## Local deviations from the Modal configs

None of these is in the committed configs. The script derives a local copy of each config.

| Change | Reason |
|---|---|
| Tiny model, `expert_parallel_size: 1`, `ep_buffer_backend` removed | One GPU |
| `attn_implementation: sdpa` | flash-attn is not installed locally |
| `packing: false` | Packed Mamba rows need the `causal_conv1d` kernels. Building them needs `nvcc` 13 (local 12.4). The Halo image ships them |
| vLLM: TP=1, 16k context, `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` | One GPU. The tiny config says 1024 positions, and Nemotron-H attention has no position encoding |
| vLLM: no `--mamba-backend flashinfer`, `VLLM_USE_FLASHINFER_SAMPLER=0` | flashinfer compiles kernels at startup, which needs `ninja` |
| GRPO through `modal_app.pilot_spec` (`warmup_steps: 0`, `test_size: null`, `eval_strategy: no`), short lengths | The pilot's own settings: every group trains |
| Reference answer swapped into completion 0 of each group, before scoring | A random model scores 0 everywhere, and equal-reward groups train nothing. **Smoke only** |
| Faked White Circle flags (`build_groups.py fake-wc`), arms guard at DP=1 | No API calls; Modal's guard assumes 8 ranks |

## What the run found

| Finding | Status |
|---|---|
| `build_groups.py` length count crashed: the Nemotron template calls `.items()` on tool-call `arguments`, which rollouts store as the served JSON string. Halo's trainer parses them (`halo/data/chat_render.py`), the counter did not | **Fixed**, then replaced: lengths now come from Halo's own renderer and prompt/completion split (`halo_measurer`), with tests on a stand-in tokenizer |
| `RELOAD_CHECK` required `model.safetensors.index.json` and rejected an unsharded export | **Fixed** (the release-size export is sharded), with a test |
| `fteval` did not set `enable_thinking`. The served prompt then opens `<think>\n`, while SFT trains `<think></think>{json}` directly, so V2 would be evaluated in a mode it was not trained in. The RL collector already disabled thinking | **Fixed**: requests send `chat_template_kwargs: {enable_thinking: false}`, which `sampling.chat_template_kwargs` can override. Test added |
| GRPO configs hold out `test_size: 0.05` of the groups from training in both arms. In an 8-group pilot that is at least one group | **Fixed** for the pilot: `pilot_spec` sets `test_size: null` (Halo's no-split value) with evaluation off. Checked on Halo: 7 of 7 groups train (14 steps, against 10 with a split). The full run keeps 0.05 |
| With a random model every negative answer's log-prob (−11.77 = ln 131,072) sits below the `initial_min_log_prob` floor, so only positive answers carry gradient | Expected for a random model; check the share of floored tokens on the real V2 |
| The collector rejects a case whose final turn has an inline `<think>` block (1 of 8 here) | Working as designed; watch the rate on the real V2 |

## Still not covered

- Real memory and speed at 54.6k–127k tokens.
- EP=8 and the DeepEP buffer backend.
- Packing with the real kernels.
- Modal image builds and jobs.
- White Circle policies and scoring.
- Anything about model quality.

Round 4 (2026-12-07): the injected rollouts get their own `rollouts_sha256` in the copied manifest (the injection edits the content on purpose; the merge still compares the file with it). The smoke merge stays `--allow-unverified` with `--cases-sha256` (a production merge takes the digest from `--release-sums`, the dataset release's `SHA256SUMS`, and needs `rollouts_sha256` in the manifest). `rl/tests/test_local_smoke_checks.py` reads `$WORK/tiny` and `$WORK/arms/CURRENT` as this script lays them out (`FT_SMOKE_WORK`, else `WORK`, default `/mnt/hdd1/halo-local/work`).
