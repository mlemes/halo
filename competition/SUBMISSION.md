# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, openrouter, firecrawl, baseten, white-circle
- Team lead: @mlemes
- Branch of the public fork that holds the final code: work (planned after review)

## What changed and why

Fund reviewers need to find a defective clause and decide what to ask or edit. We adapted Halo’s LoRA recipe to train on entire Brazilian and US filings with dated rules. V2 found more defects but also approved more drafts that needed action.

## Result

On 1,483 cases with seeds 0, 1 and 2, one H100 PCIe 80 GB per model and 262,144 tokens of context, **strict finding micro-F1 rose from 4.02% to 15.03%**. [Paired results](../fund_terms/results/eval-v1-v2-report-v2metrics.json)

| Measure | Base | V2 |
|---|---:|---:|
| Finding precision | 3.59% | 19.90% |
| Finding recall | 4.56% | 12.08% |
| Mean per-case finding F1 | 4.31% | 17.03% |
| Verdict macro-F1 | 26.89% | 52.73% |
| Verdict accuracy | 62.26% | 84.67% |
| False approvals in 4,338 adverse responses | 1 | 54 |

## How to reproduce

```bash
python3 fund_terms/training/sft/retrain.py --out "${TRAIN_OUT:-/tmp/fund-terms-v2}"
```

Allow 180 minutes on eight B200s for training and 480 minutes for both historical scoring windows combined. Training used seed 42, 98,304 tokens and a batch of 64 packed sequences. Run [finetune.eval_command](submission.yaml) for the base model and V2 using the [evaluation instructions](../fund_terms/eval/README.md#reproduce-one-command-per-model-version).

## What it builds on

[Halo’s LoRA recipe](https://github.com/whitecircle/halo/blob/4a6c0a60420262c1da8de11b32277a0d1bc1581b/examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml) and [NVIDIA Nemotron Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9).

## Platforms used

Modal ran Halo SFT and offline GRPO. OpenRouter routed case generation and review. Firecrawl checked filing tables and rule sources. Baseten hosted a judge calibration. White Circle scored V4 training answers and checked V6 policies. Both V6 calibrations failed. V2 used no RL reward.

## Limits

Always predicting rejection scored 86.51% accuracy. V2 needs human review. The [RL experiments](../fund_terms/training/rl/AUDITED.md) leave the policy effect unresolved. We lack expert and general retention checks. Agent logs await privacy review. V2 SFT stages used $198.17 on Modal. Brev allocations cost an estimated $28.40 for base and $5.85 for V2.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mlemes, 2026-12-07
- Rules read and accepted by: @yankaled, 2026-12-08
