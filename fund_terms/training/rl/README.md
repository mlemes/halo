# RL stage: offline GRPO, two matched arms

Stage 2 of the [training architecture](../README.md#stage-2-rl-with-offline-grpo) (candidate `ft-nemotron`). Code lives in `halo-private/fund_terms/training/rl/` (Apache-2.0 for everything under `fund_terms/`; Halo patches keep Halo's license). Status: written and tested offline against a mock endpoint and fake White Circle scores. **Nothing has run on Modal or against the White Circle API.**

| Arm | Reward per completion |
|---|---|
| A (V3) | task score |
| B (V4) | task score x White Circle pass fraction |

Both arms train on identical prompts and completions; only `rewards` differs.

## Files (`fund_terms/training/rl/`)

| File | Role |
|---|---|
| `lookup_tool.py` | Read-only `lookup` over one case packet: `{"id"}` resolves a provision of the regulatory context to its rule text and source; `{"quote"}` searches the case document for a verbatim quote (whitespace/NFKC-normalized, at least 12 characters) and returns the original passage, location (paragraph, line, char range) and document source, or `not_found`. Document clauses are not tag-indexed: real filings are raw Markdown and gold clause IDs are free slugs absent from the prompt. The SFT/eval prompt is unchanged. |
| `collect_rollouts.py` | Against any OpenAI-compatible endpoint: forced lookup turn (temperature 0), then 4 separate final reviews from the same history. Stratified train-only selection (clean / conflict / missing_evidence), resumable, failures to `<out>.errors.jsonl`. |
| `task_score.py` | Strict finding F1 on `fteval.matching` (imported, not edited), over grounded predictions only: clause ID, evidence list, a conflict's `current_span` verbatim in the prompt plus a different `replacement_span`, a missing-evidence finding's question. An ungrounded finding counts as a prediction but cannot match. Invalid JSON, malformed shapes or wrong `overall` = 0 (never raises); both empty and verdict agrees = 1. |
| `build_groups.py` | `prepare` (rows for `score_offline_grpo.py`), `merge` (`arm_a.jsonl`, `arm_b.jsonl`, `report.json`), `fake-wc` (offline test helper). Drops a group with a missing score from both arms and reports equal-reward groups. |
| `config/whitecircle_policies.json` | Three policies (invented clause/citation; lookup claimed after a miss; approval with an unresolved required fact). **Not created yet.** |
| `config/score_wc.yaml` | `whitecircle` term, `view: full`; environment and policy IDs are placeholders. |
| `config/grpo_arm_a.yaml`, `grpo_arm_b.yaml` | Adapted from the Nemotron 3.5 Lightning EP8 offline recipe; differ only in `dataset`, `output_dir`, `run_name`. Same seed 1234. `model_name_or_path` and `max_prompt_length` are placeholders. |
| `modal_app.py` | App `ft-rl`: `rollouts` (GPU, vLLM), `score` (CPU, Secret `whitecircle`), `train` (H200:8, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`). Written, never deployed. |
| `transcripts.py`, `wc_cache.py` | One hash for a full history (prompt incl. lookup turn + ordered finals) used to match White Circle rows; the scoring cache (key = transcript hash + policy config) so a retry scores only unresolved rows, and a guard that refuses placeholder policy IDs or a wrong policy count. |
| `tests/`, `helper_tests/` | Offline tests incl. an end-to-end run with a mock endpoint. |

## Offline checks

```bash
cd fund_terms/training/rl && python3 -m pytest tests helper_tests -q     # 178 passed on 2026-12-07
python3 -m py_compile modal_app.py
```

## Pilot: 8 train prompts x 4 reviews

Preconditions (not done): V2 export on Volume `ft-rl` at `checkpoints/v2-export`; White Circle environment created, policies created from `config/whitecircle_policies.json`, IDs pasted into `config/score_wc.yaml`; Modal Secret `whitecircle`. Use one policy only for the 32-check pilot by trimming `policies:` in `score_wc.yaml`.

```bash
modal volume create ft-rl
modal volume put ft-rl <train.jsonl> rl/cases/train.jsonl
modal run fund_terms/training/rl/modal_app.py --step rollouts --pilot
modal run fund_terms/training/rl/modal_app.py --step score --pilot --policies 1
modal run fund_terms/training/rl/modal_app.py --step train --arm a --pilot
modal run fund_terms/training/rl/modal_app.py --step train --arm b --pilot
```

The same steps by hand, inside the containers:

```bash
python collect_rollouts.py --cases /vol/rl/cases/train.jsonl --out /vol/rl/rollouts/pilot.jsonl \
  --base-url http://127.0.0.1:8000/v1 --model v2-export --n-cases 8 --seed 1234 --group-size 4
python build_groups.py prepare --rollouts /vol/rl/rollouts/pilot.jsonl --out /vol/rl/unscored/pilot.jsonl
python scripts/before_training/score_offline_grpo.py fund_terms/training/rl/config/score_wc.yaml \
  --input /vol/rl/unscored/pilot.jsonl --output /vol/rl/wc/pilot.jsonl
python build_groups.py merge --rollouts /vol/rl/rollouts/pilot.jsonl --cases /vol/rl/cases/train.jsonl \
  --wc-scored /vol/rl/wc/pilot.jsonl --out-dir /vol/rl/groups/pilot \
  --group-size 4 --tokenizer /vol/checkpoints/v2-export --max-prompt-tokens 131072
```

Read `report.json` first (kept groups, drops by reason, equal-reward groups per arm). The pilot checks that the scorer sees the tool call and reply, separates a truthful answer from a fabricated one, copes with real prompt length, and that the GRPO step trains the right tokens.

## Open problems

1. **`max_prompt_length`** is an explicit, measured setting: 131072 in both arms (SFT train max was 126,691 tokens, mean 54.6k, before the lookup turn). Halo tokenizes with `truncation_mode="keep_end"`, so a prompt above the cap loses the task instructions and rules. `build_groups.py merge --tokenizer <V2 export> --max-prompt-tokens <cap>` renders every history with the chat template and the tool schema, drops longer groups from both arms identically (`overlength`) and writes `lengths` (max/mean prompt tokens, max completion tokens) to `report.json`; `modal_app.py` takes the cap from the arm configs and the train step refuses a config that differs. Full-FT memory at 131072 is unmeasured.
2. **LoRA vs full FT:** arms use `use_peft: false` as in the recipe; untested at this length. LoRA would need `use_peft: true`, target modules and an adapter-aware export.
3. **Loss masking of the lookup turn:** the tool call and reply sit in `prompt`, so by design only the four finals carry loss. Unverified: confirm in the pilot that tokenization of `prompt` rows with `tool_calls` (arguments are a JSON string) works with the Nemotron chat template and that the supervised tokens are the final answer alone.
4. **Document evidence:** resolved by verbatim quote search, not by clause ID (see `lookup_tool.py`). A model that paraphrases gets `not_found`; the pilot should show the miss rate.
5. **Equal-reward groups** teach nothing; `report.json` counts them. Halo's `drop_degenerate_groups` can skip them at tokenization.
6. **White Circle** policies need calibration on specialist-reviewed examples and a freeze before any comparison; `on_error: invalid` drops unscored completions, and a group missing any completion is dropped from both arms.

## Review fixes (2026-12-07, Astra findings)

- Collector: sampling asks `chat_template_kwargs: {"enable_thinking": false}` on both turns and refuses returned reasoning; a run with no usable group exits non-zero; resume is bound to `<out>.manifest.json` (case IDs, prompt hashes, model, `--revision`, seed, sampling, tool schema) and a mismatch exits 2.
- vLLM serves with `--enable-auto-tool-choice --tool-call-parser qwen3_coder` (the forced lookup call needs a tool parser) and the image clears the `vllm serve` ENTRYPOINT.
- Arm rows carry `tools` (`tools_field: tools` in both configs); `merge` matches White Circle rows by transcript hash, requires a unique train-split case whose prompt equals the rollout's user turn, records `group_size` and `unequal_reward_groups`, and exits non-zero with no arm files when nothing is kept.
- `report_to: none` in both configs. The pilot copy of the config (modal `--pilot`) sets `warmup_steps: 0`; the real run keeps 10. The train step refuses an arm with no unequal-reward group.
- **One-policy pilot condition:** the score step is told how many policies the run expects (`--policies`, default 3) and refuses a `score_wc.yaml` with placeholders or another count. Trimming the aggregation list does not deactivate a policy server-side (the scorer applies no policy filter), so for a one-policy pilot deactivate the other policies in the White Circle environment first and check active membership there before scoring. Not checkable offline.
- The score step runs the scorer in batches of 32 and caches each; `--revision` (immutable V2 checkpoint id) is required for the rollouts step.
- Scoring: cached by transcript hash + policy config; the scorer runs on unresolved rows only. Halo's scalar adapter still drops per-policy flags and usage; the cache stores what the scorer writes.
- Policies: the literal-presence check applies to canonical provision IDs and quoted spans only; free clause slugs are judged through the quoted span. The policy text changed, so recreate the policies and copy the new IDs.

Still needs a real run: Modal image build and vLLM tool parsing, White Circle scoring and policy calibration, the parameter-change check below, GPU memory at the prompt cap.

**Parameter-change check (pilot, GPU):** after `train --pilot`, load the saved model and the V2 export and confirm at least one parameter differs on an unequal-reward group; with 8 groups and no warmup the pilot is one optimizer step, so a bit-identical export means the step did not run.
