# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo LoRA SFT teaches Nemotron to return a filing verdict, identify conflicting terms and cite the supporting text. The base and supervised checkpoints reviewed the same frozen Brazilian and U.S. cases. The two RL arms will test whether a shared set of sampled answers benefits from different rewards.

## Result

On 1,483 cases at three evaluation seeds, strict finding F1 rose from 4.02% to 15.03% and verdict accuracy from 62.26% to 84.67%. Strict precision rose from 3.59% to 19.90% and recall from 4.56% to 12.08%. Output caps fell from 753 to 1 in 4,449 responses per model. Both runs used one H100 PCIe 80 GB with the same serving recipe. [Paired evaluation and costs](../fund_terms/eval/README.md#paired-brev-evaluation)

## How to reproduce

Run `run.command` in [submission.yaml](submission.yaml) from the checkout root in the pinned vLLM image with access to the private artifacts. It scores both checkpoints in one output directory. For a single model, `finetune.eval_command` accepts `LABEL`, `MODEL` and `REVISION`; its defaults select the merged SFT checkpoint. The two scoring windows totaled about 480 minutes. [Training recipe](../fund_terms/training/sft/README.md) · [Evaluation recipe](../fund_terms/eval/README.md)

## Limits

Brev inference cost an estimated $27.59 for V1 and $3.86 for V2. Full allocations were $28.40 and $5.85. The separate Modal SFT stage metered $198.17. The separate eight-prompt training pilot froze 32 responses, all with zero task reward, and used an estimated $5.73 on Brev including the storage allowance. [Pilot receipt](../fund_terms/training/rl/config/v2-pilot-receipt.json)

The dataset and weights are private. Expert review, retention, full-size RL comparisons and public release are pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mlemes, 2026-12-07
- Rules read and accepted by: @yankaled, 2026-12-08
