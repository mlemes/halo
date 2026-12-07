# Local smoke test of the SFT and RL frameworks

`run_local_smoke.sh` runs the whole Fund Terms training chain on one consumer GPU, with no paid compute and no external API:

1. Data preparation, including the overlength filter.
2. Halo LoRA SFT.
3. Best-checkpoint selection and the reload check.
4. vLLM serving with the Modal app's tool and reasoning parsers.
5. Rollout collection with the forced lookup turn.
6. Faked White Circle scores.
7. The two matched arm files.
8. Halo offline GRPO on both arms.

It checks that the pieces fit together. It says nothing about model quality, memory or speed at the real scale.

## Model and data

- **Model:** a 17M-parameter random Nemotron-H, built by Halo's own test helper (`tests/common/tiny_models.py`). It has the same module types as Lightning (Mamba, attention, routed and shared experts, latent projections) and uses the pinned Lightning tokenizer and chat template (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`).
- **Data:** the 96 shortest train cases and the 16 shortest validation cases of the 2026-12-06 SFT build, unmodified. All are US cases of 5.2k–6.3k tokens.

## Run

```sh
export HALO_VENV=/mnt/hdd1/halo-local/venv          # uv sync --frozen --no-install-package causal-conv1d --no-dev
export VLLM_VENV=/mnt/hdd1/halo-local/vllm-venv     # uv pip install vllm==0.27.1
export DATASET=/mnt/hdd1/fund-casegen/dataset WORK=/mnt/hdd1/halo-local/work2
export HF_HOME=/mnt/hdd1/halo-local/hf-home
fund_terms/training/local_smoke/run_local_smoke.sh
```

## Result (2026-12-07, RTX 3070 8 GB, Halo 1.3.0, torch 2.11.0+cu130, vLLM 0.27.1)

The full script exits 0 in about 4 minutes.

| Stage | Outcome |
|---|---|
| Halo test suites in the Halo env | SFT 63 passed. The real `HaloArgumentParser` test now runs and accepts the base, memtest and train configs. RL 182 passed. fteval 22 unit and 39 acceptance tests passed |
| `prepare_data.py` | 96 + 16 cases kept at 7,168 tokens. At 6,000 tokens, 12 validation cases are dropped, never truncated |
| SFT, 24 steps | Eval loss 11.74 → 11.70. Loss falls only on the answer: one step attends 10.8k tokens and trains 42. The `<think></think>` block is part of the target, as the recipe says |
| Merged export | 59 of 95 tensors changed, including the routed experts' `up_proj`/`down_proj`, so expert LoRA folds in. `select_best_checkpoint` picks step 24. `RELOAD_CHECK` passes. A full reload and forward pass work |
| vLLM serving | The named `lookup` call is forced through `qwen3_coder`, and the tool reply is a miss (`bad_arguments`). Four final answers are sampled per case |
| `build_groups.py merge` | 7 groups in both arms, identical prompts and completions, a `tools` column, rendered prompt lengths counted (max 5,869) |
| Offline GRPO, both arms | Both complete. Each moves 35–37 tensors away from V2, and the arms differ from each other in 31 tensors |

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
| Faked White Circle scores (`build_groups.py fake-wc`) | No API calls |

## What the run found

| Finding | Status |
|---|---|
| `build_groups.py` length count crashed: the Nemotron template calls `.items()` on tool-call `arguments`, which rollouts store as the served JSON string. Halo's trainer parses them (`halo/data/chat_render.py`), the counter did not. It also took `len()` of a transformers 5 `BatchEncoding` | **Fixed**, with a regression test |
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
