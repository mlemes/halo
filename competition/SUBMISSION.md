# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): Not applicable
- Reference row (optimization tracks): Not applicable
- Best-use tracks: modal, openrouter, firecrawl, baseten, white-circle, lovable
- Team lead: @mlemes
- Branch of the public fork that holds the final code: review/rl-b-submission
- [Report](https://fund-terms-review.lovable.app/) · Posts by [Marcus](https://x.com/mlemeso/status/2132312716622602300) and [Yan](https://x.com/yan_kaled/status/2132314524762198148)

## What changed and why

Before a filing, fund counsel and administrators must decide whether to request an edit, ask for a missing fact or let the draft proceed. V6 RL B reviews Brazilian and US documents with dated rules. We adapted the [Halo LoRA recipe](../fund_terms/REPRODUCE.md) for supervised training, then used offline GRPO. White Circle reduced rewards for unhelpful questions or contradicted claims. It changed comparisons between answers with correct verdicts on 45 of 96 selected training cases.

## Result

Mean strict finding F1 per case rose from **4.47% to 22.61%** versus Base. Verdict accuracy rose from 29.00% to 39.44%. On the same 300 cases with seeds 0, 1 and 2 on one H100, B made **208 false approvals in 600 decisions needing action**, 93 more than SFT. An empty list alone scores 33.33% on this balanced test. On drafts with issues, Base scored 5.71% and B 9.58%. A reviewer must check every decision. The evidence does not establish that White Circle prevented reward hacking on new filings.

## How to reproduce

From the checkout root on Halo 1.3.0, run the command below on eight B200s. This replays the final stage from pinned SFT. The [reproduction guide](../fund_terms/REPRODUCE.md) gives all pins, the Base comparison and the single-GPU evaluation. See [results](../fund_terms/results/strict-oot-v6.md).

```bash
python3 fund_terms/training/rl/retrain_b.py --out "$(mktemp -d)/ft-v6-b"
```

## What it builds on

NVIDIA Nemotron 3.5 Lightning BF16, Halo’s Nemotron LoRA and offline GRPO recipes, CVM and SEC filings and dated rules. See the [data generation code](../fund_terms/dataset/audited/README.md).

## Platforms used

Modal ran SFT ($79.30) and both RL arms ($46.06). White Circle flagged 157 of 768 saved answers and lowered 88 scores. OpenRouter routed generation and screening. Firecrawl used 307 Parse and 13 retrieval credits. Baseten served a $0.0104 judge calibration. Brev ran evaluation. Hugging Face hosts the data and checkpoints. Lovable’s first two dashboard builds used 8.1 credits. [Platform details](../fund_terms/REPRODUCE.md#platform-evidence).

## Limits

Personal IDs are masked in the public training copies. We selected B after testing. An exploratory [blinded model review](../fund_terms/results/question-review.md) checked missing facts. General capabilities remain untested. No result certifies regulatory approval.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mlemes, 2026-12-07
- Rules read and accepted by: @yankaled, 2026-12-08
