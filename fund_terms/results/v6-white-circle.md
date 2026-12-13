# White Circle calibration and effect on V6 training answers

**Neither policy set qualified for training.** On December 13 we tested the three checks for vague questions, irrelevant questions and unsupported findings. The approved GPU budget covers the original estimate of about $71. Calibration and the small number of meaningful comparisons still prevent the planned experiment. No V6 RL weights were produced.

## What the policies caught

Each test included 20 original answers per country plus three deliberately flawed versions of each. Each individual check had 20 positive and 60 negative examples per language. The combined check had 60 positives and 20 negatives. The plan requires at least 90% precision and 80% recall for every individual check and their union in both languages.

| Country and check | First round precision | First round recall | Revised precision | Revised recall |
|---|---:|---:|---:|---:|
| BR vague | 17/34 | 17/20 | 5/5 | 5/20 |
| BR irrelevant | 18/27 | 18/20 | 11/11 | 11/20 |
| BR unsupported | 8/8 | 8/20 | 5/5 | 5/20 |
| BR any | 45/45 | 45/60 | 21/21 | 21/60 |
| US vague | 10/20 | 10/20 | 2/2 | 2/20 |
| US irrelevant | 19/19 | 19/20 | 6/6 | 6/20 |
| US unsupported | Undefined | 0/20 | 8/8 | 8/20 |
| US any | 32/32 | 32/60 | 16/16 | 16/60 |

The first policies often confused a vague question with an unrelated one. We clarified which requests had an identifiable subject and how to check allegations embedded in a question. We froze [the revised wording](v6-white-circle-policy-2.json) before scoring a fresh set. The second round had fewer cross-category flags but missed most planted errors. The rounds used different filings, so the change cannot be attributed to wording alone. Neither round estimates performance on natural answers.

## Did the penalty affect the training signal?

We kept the [original 192 prompts](rl-v6-signal.md) and all four completions per prompt. A subtractive penalty with a floor at zero cannot change any of the 667 answers already at zero. We therefore measured the revised policies on **all 101 positive answers**, with 82 distinct evidence receipts after caching. This diagnostic cannot be used as a complete paired training file. The service did not score the other 667 answers.

| Quantity | Pilot subset | Entire prefix |
|---|---:|---:|
| Prompts | 48 | 192 |
| Prompts with varying task scores | 17 | 62 |
| Positive answers | 30 | 101 |
| Answers penalized | 2 | 4 |
| Prompts with changed normalized advantages | 2 | 4 |
| Qualifying comparisons in Brazil | 2 | 3 |
| Qualifying comparisons in the US | 0 | 0 |

Every deduction came from the unsupported-finding policy. No deduction involved a clean approval. The original design requires 16 qualifying prompts **per country** before blind review. We have no evidence of a trained policy benefit. The 300 out-of-time cases stayed sealed.

## Reproduction

Use the private Halo checkout at `455c2696077cedea6a9604688d3a836d7f02faa3`, Halo 1.3.0, the pinned audited training split and the [frozen checkpoint and answers](rl-v6-signal.md#reproduce-the-bound). We ran Halo's `WhiteCircleScorer.score_one` on CPU with the full conversation view in the US region. The condition used only a second environment. After testing, we disabled the new condition and verified that the original conditions and eight prior policies were unchanged. Deployment identifiers, keys and raw responses stay private.

1. Run `audited_calibration.build` with all 384 RL IDs excluded. For each country it picks ten short and ten long single-gap cases from distinct families. Use the three original policies in `fund_terms/training/rl/config/audited_policies.json`. Score with `audited_wc.score`, verify every receipt and run `audited_calibration.report`.
2. For round two also exclude every case with a first-round source hash and matching prompt text for all exclusions. Among remaining eligible single-gap cases, keep families absent from round one. If fewer than 20 remain in a country, add the first previously seen families in ascending family ID order until 20 are available. Feed the original ordered rows for those families and all excluded IDs to the same builder. All 40 filings differed from round one. One US family recurred. Use the revised specification, the same scorer and thresholds.
3. For the influence check, compute `audited_score.task_score` for each frozen completion. Score every positive answer using round two. Preserve the original positions. Use `policy_reward` on those answers, keep all original zeros, and compare Halo's `compute_group_advantages(rewards, "z_norm", 1.0)` for both paths. Count any absolute change above 1e-8. Use `audited_preflight.contrast` for changes of at least 0.25 in the gap between two correct verdicts. The pilot is block three.

The [redacted record](v6-white-circle.json) includes hashes, confusion counts and Wilson intervals. For calibration, each row contains the original, vague, irrelevant and unsupported variants in order. The three bits in each observation indicate vague, irrelevant and unsupported flags. Influence rows contain zero-based prompt and completion indices and the same three bits. Live scores can vary. The saved observations allow an offline recount without a new service request.
