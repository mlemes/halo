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

Halo LoRA SFT teaches Nemotron to return a filing verdict, identify conflicting terms and cite the supporting text. The base and supervised checkpoints reviewed the same frozen Brazilian and U.S. cases. V2 is a supervised bilingual fund reviewer. It improved finding F1 but increased false approvals. V3 and V4 collapsed. V5-A did not clear the promotion criteria.

## Platforms used

Modal ran Halo SFT and offline GRPO. OpenRouter routed case generation and review. Firecrawl checked filing tables and rule sources. Baseten hosted a judge calibration. White Circle scored V4 training answers. V2 used no RL reward.

## Result

On 1,483 cases at three evaluation seeds, strict finding micro-F1 rose from 4.02% to 15.03% and verdict accuracy from 62.26% to 84.67%. Strict precision rose from 3.59% to 19.90% and recall from 4.56% to 12.08%. Output caps fell from 753 to 1 in 4,449 responses per model. Both runs used one H100 PCIe 80 GB with the same serving recipe. [Paired evaluation and costs](../fund_terms/eval/README.md#paired-brev-evaluation)

Verdict macro-F1 went from 26.89% to 52.73%. A constant adverse verdict scored 86.51% accuracy. Per-case finding F1 rose from 4.31% to 17.03%. False approvals rose from 1 to 54 among 4,338 adverse case and seed pairs. [Paired scorecard](../fund_terms/results/eval-v1-v2-report-v2metrics.json)

## How to reproduce

Use the two commands in [the manifest](submission.yaml). Training runs on eight B200s in the pinned Blackwell 1.3.0 image. It uses seed 42, a 98,304-token limit and 300 validation cases. Pick the saved checkpoint with the lowest finite validation loss. The measured V2 run selected step 75 of 95. Set `TRAIN_OUT` to a fresh directory.

For evaluation use the Halo vLLM 0.32.0 image on one H100 PCIe 80 GB. Set `SEEDS` to one seed or `0,1,2`. Use the same `EVAL_OUT` for both labels. First use `LABEL=base`, `MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and `REVISION=a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. Then unset those three variables to score V2. The command starts vLLM unless `VLLM_SERVER_URL` points to an existing server including `/v1`. Append `--dry-run` to print the exact launch line. The model and datasets still require private access.

## Limits

Brev inference cost an estimated $27.59 for V1 and $3.86 for V2. Full allocations were $28.40 and $5.85. The separate Modal SFT stage metered $198.17. The separate eight-prompt training pilot froze 32 responses, all with zero task reward, and used an estimated $5.73 on Brev including the storage allowance. [Pilot receipt](../fund_terms/training/rl/config/v2-pilot-receipt.json)

V3 and V4 often returned empty approvals. We stopped their evaluation after 891 Brazilian responses per model. [V5-A](../fund_terms/results/eval-v2-vs-v5a-report.json) made 108 false approvals. V5-B never ran. The historical test set informed follow-up designs, so it cannot independently confirm them. Expert review and general capability checks remain open. We have not included raw coding sessions pending a privacy review.

A separate V6 supervised model got 113 of 300 verdicts right on audited validation at one seed. It approved 47 of 200 cases that needed action. The labels and splits changed, so this cannot rank V6 against V2. We then generated 768 training answers for 192 prompts. Even allowing every possible policy flag, only 12 Brazilian prompts could meet our minimum change in training signal. We required 16 per country and stopped before RL training. The out-of-time test stayed sealed. [Validation and replay](../fund_terms/results/rl-v6-signal.md)

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mlemes, 2026-12-07
- Rules read and accepted by: @yankaled, 2026-12-08

Public Halo images (resolved 2026-12-08): SFT used `halo:blackwell-1.3.0` = `sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c`; Historical Hopper image `halo:hopper-1.3.0` = `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`.
