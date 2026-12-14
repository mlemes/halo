# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, openrouter, firecrawl, baseten, white-circle, lovable
- Team lead: @mlemes
- Branch of the public fork that holds the final code: review/rl-b-submission (planned, private draft)

## What changed and why

Before a filing, fund counsel and administrators must decide whether to request an edit, ask for a missing fact or let the draft proceed. V6 RL B reviews Brazilian and US documents with dated rules. We adapted the [Halo LoRA recipe](../fund_terms/REPRODUCE.md) for supervised training, then used offline GRPO. White Circle reduced rewards for unhelpful questions or contradicted claims. It changed comparisons between answers with correct verdicts on 45 of 96 selected training cases.

## Result

Mean strict finding F1 per case rose from **4.47% to 22.61%** versus Base. Verdict accuracy rose from 29.00% to 39.44%. On the same 300 cases with seeds 0, 1 and 2 on one H100, B made **208 false approvals in 600 decisions needing action**, 93 more than SFT. Clean cases with empty answers drive much of the gain. A reviewer must check every decision. The evidence does not establish that White Circle prevented reward hacking on new filings.

## How to reproduce

From the checkout root on Halo 1.3.0, run the command below on eight B200s. The [reproduction guide](../fund_terms/REPRODUCE.md) gives all pins, the Base comparison and the single-GPU evaluation. See [results](../fund_terms/results/strict-oot-v6.md).

```bash
python3 fund_terms/training/rl/retrain_b.py --out "$(mktemp -d)/ft-v6-b"
```

## What it builds on

NVIDIA Nemotron 3.5 Lightning BF16, Halo’s Nemotron LoRA and offline GRPO recipes, CVM and SEC filings and dated rules. See the [data generation code](../fund_terms/dataset/audited/README.md).

## Platforms used

Modal trained the models. White Circle scored frozen answers. OpenRouter routed generation and screening, Firecrawl supported extraction and Baseten served a calibration. Brev ran inference, Hugging Face hosts B privately under gambitech and [Lovable](https://github.com/GambiTechnologies/fund-terms-review) hosts the private comparison and replay. The three examples were selected after scoring because B matched the reference.

## Limits

Private artifacts prevent anonymous reproduction. Independent question review and general capability checks remain open. No result certifies regulatory approval.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mlemes, 2026-12-07
- Rules read and accepted by: @yankaled, 2026-12-08
