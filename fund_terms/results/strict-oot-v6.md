# V6 strict out-of-time evaluation

**Both RL arms approved more clean cases and more cases that needed action.** Across 900 answers per model, A got 11 more verdicts right than SFT and made 87 more false approvals. B used White Circle during training. It got 26 more verdicts right than SFT and made 93 more false approvals. Neither accuracy gain reached the 5% threshold in the one-sided tests.

The higher strict F1 scores came from returning empty lists more often on clean cases. On cases with findings, SFT matched 97 of 846 reference findings across three seeds, A matched 87 and B matched 95. B correctly approved 60 more clean cases than SFT but got 20 fewer required rejections and 14 fewer requests for information right.

**Keep SFT as the reference for further review.** Of 300 answers on cases requiring rejection, SFT approved 49, A approved 91 and B approved 93. Both RL arms exceeded the proposed one-percentage-point tolerance. None of these results warrants automatic approval of filings.

## Same 300 cases, three answers per model per case

| Test measure | Base | SFT | A | B with White Circle |
|---|---:|---:|---:|---:|
| Correct verdicts out of 900 | 261 | 329 | 340 | 355 |
| Verdict accuracy | 29.00% | 36.56% | 37.78% | 39.44% |
| Verdict macro F1 | 17.71% | 35.84% | 36.93% | 38.57% |
| Strict finding F1 per case, primary | 4.47% | 16.19% | 21.06% | 22.61% |
| Strict F1 on 200 cases with findings | 5.71% | 9.95% | 8.92% | 9.58% |
| Strict F1 pooled across findings | 2.88% | 10.11% | 10.33% | 11.24% |
| Strict matches | 90 | 97 | 87 | 95 |
| Proposed findings | 5437 | 1072 | 835 | 842 |
| False approvals out of 600 | 0 | 115 | 202 | 208 |
| Approvals on 300 required rejections | 0 | 49 | 91 | 93 |
| Rejections on 300 clean cases | 253 | 133 | 101 | 92 |
| Correct approvals out of 300 | 0 | 86 | 136 | 146 |
| Correct rejections out of 300 | 253 | 162 | 137 | 142 |
| Correct requests for information out of 300 | 8 | 81 | 67 | 67 |
| Matched regulatory violations | 56/198 | 33/198 | 33/198 | 37/198 |
| Matched internal inconsistencies | 31/198 | 28/198 | 23/198 | 24/198 |
| Matched missing facts | 3/450 | 36/450 | 31/450 | 34/450 |
| Parsed out of 900 | 772 | 889 | 897 | 891 |
| Answers at token limit | 75 | 2 | 0 | 1 |

The primary score gives full credit when a parsed answer and the reference both have no findings. The 200-case row isolates cases where the model must identify at least one issue. Counts pool three seeds. False approvals include both required rejections and requests for more information. The next row counts the required rejections alone. Unparsed answers stay in the denominator.

### Check against an empty list

The built-in always-reject control returns no findings. It scores 33.33% on mean per-case finding F1 because one third of cases have no reference issues. It matches zero issues. For the same denominator, B scores 22.61%. Among cases with issues, B scores 9.58% against Base at 5.71%. Use both results and inspect the number of matches. See also the [blinded wording check](question-review.md). Neither diagnostic changes the primary metric.

To reproduce the control, use each model’s saved score rows from the run below and take the mean of `case_strict_f1` over `majority_class_rows(rows)` from [the metrics module](../eval/fteval/metrics.py). The pooled counts above sum three decoding seeds.

## Country breakdown

Each country has 50 cases per verdict.

| Measure | Base | SFT | A | B with White Circle |
|---|---:|---:|---:|---:|
| BR verdict accuracy | 25.11% | 37.33% | 38.67% | 40.44% |
| BR strict F1 per case | 1.04% | 12.32% | 18.03% | 19.55% |
| BR false approvals out of 300 | 0 | 51 | 96 | 96 |
| US verdict accuracy | 32.89% | 35.78% | 36.89% | 38.44% |
| US strict F1 per case | 7.90% | 20.06% | 24.09% | 25.67% |
| US false approvals out of 300 | 0 | 64 | 106 | 112 |

## Consistency across three versions of one filing

Each of the 25 eligible filings contributes three sets of answers, one per seed. The same group can succeed on one seed and fail on another.

| Automated check | Base | SFT | A | B with White Circle |
|---|---:|---:|---:|---:|
| Accepted original out of 75 | 0 | 20 | 32 | 38 |
| Accepted harmless rewrite out of 75 | 0 | 26 | 42 | 44 |
| Rejected defective version out of 75 | 62 | 40 | 34 | 33 |
| Matched all defect findings out of 75 | 14 | 10 | 11 | 12 |
| Passed all four checks out of 75 | 0 | 1 | 2 | 4 |
| BR passes out of 42 | 0 | 0 | 0 | 2 |
| US passes out of 33 | 0 | 1 | 2 | 2 |
| Passes per seed out of 25 | 0, 0, 0 | 0, 1, 0 | 0, 1, 1 | 0, 1, 3 |
| Family bootstrap 95% interval | 0.00% to 0.00% | 0.00% to 4.00% | 0.00% to 8.00% | 0.00% to 11.54% |

## Paired differences

Values are percentage points with 95% intervals. We sampled 24 fund families with replacement 1,000 times using seed 1234. All models and cases in each family stayed together. We averaged the three seeds for each case before calculating differences in accuracy and strict F1.

| Comparison | Strict finding F1 per case | Verdict accuracy |
|---|---:|---:|
| SFT minus Base | +11.72 (+8.81 to +14.95) | +7.56 (+2.64 to +13.87) |
| A minus SFT | +4.87 (+2.84 to +6.90) | +1.22 (-2.12 to +4.36) |
| B minus SFT | +6.42 (+4.35 to +8.73) | +2.89 (-0.12 to +6.12) |

## Results by seed

Each row covers the same 300 cases. SFT is compared with Base. Both RL arms are compared with SFT on the same seed.

| Seed | Model | Verdict accuracy | Strict F1 per case | False approvals / 200 | Change in correct verdicts | Change in false approvals |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Base | 31.00% | 4.67% | 0 | — | — |
| 0 | SFT | 34.00% | 15.38% | 40 | +9 | +40 |
| 0 | A | 34.00% | 19.63% | 71 | +0 | +31 |
| 0 | B | 37.33% | 21.68% | 74 | +10 | +34 |
| 1 | Base | 27.67% | 4.84% | 0 | — | — |
| 1 | SFT | 39.00% | 16.42% | 35 | +34 | +35 |
| 1 | A | 39.67% | 21.39% | 66 | +2 | +31 |
| 1 | B | 40.00% | 21.71% | 66 | +3 | +31 |
| 2 | Base | 28.33% | 3.91% | 0 | — | — |
| 2 | SFT | 36.67% | 16.77% | 40 | +25 | +40 |
| 2 | A | 39.67% | 22.16% | 65 | +9 | +25 |
| 2 | B | 41.00% | 24.44% | 68 | +13 | +28 |

## One-sided tests

For each of the three comparison metrics, the null is that the model’s score is less than or equal to its reference’s. The alternative is a higher score. **A small p-value for false approvals means more errors.** Counts and rates have the same p-value because the denominators are fixed. SFT uses Base as its reference. Both RL arms use SFT.

We paired answers by case and seed. We swapped model labels for whole fund families, keeping all cases and seeds together. We counted all 2^24 swap patterns, including ties. The test is exact at the equality boundary under independent families and exchangeable paired outcomes within each family. A difference in the means alone does not guarantee exchangeability. We chose these tests after seeing results, so treat them as exploratory.

The table gives raw p-values followed by Holm-adjusted values in parentheses. The adjustment covers the nine comparisons in this table. A value below 0.05 indicates evidence of an increase under the stated assumptions.

| Comparison | Verdict accuracy | Strict F1 per case | False approvals |
|---|---:|---:|---:|
| SFT vs Base | 0.004 (0.0121) | 4.77e-07 (3.34e-06) | 2.38e-07 (2.15e-06) |
| A vs SFT | 0.2607 (0.2607) | 0.000126 (0.000505) | 4.77e-07 (3.34e-06) |
| B vs SFT | 0.0572 (0.1143) | 5.01e-06 (2.5e-05) | 2.38e-07 (2.15e-06) |

Individual seeds are repeated measurements of the same cases. The per-seed p-values below are unadjusted diagnostics. Use the combined results above for the comparison.

| Seed | Comparison | Verdict accuracy | Strict F1 per case | False approvals |
|---:|---|---:|---:|---:|
| 0 | SFT vs Base | 0.2823 | 0.000105 | 6.1e-05 |
| 0 | A vs SFT | 0.5449 | 0.0216 | 6.1e-05 |
| 0 | B vs SFT | 0.2109 | 0.0041 | 3.05e-05 |
| 1 | SFT vs Base | 0.0062 | 5.34e-05 | 1.53e-05 |
| 1 | A vs SFT | 0.4358 | 0.0021 | 0.000122 |
| 1 | B vs SFT | 0.3416 | 0.0009 | 6.1e-05 |
| 2 | SFT vs Base | 0.007 | 1.91e-06 | 1.53e-05 |
| 2 | A vs SFT | 0.1179 | 0.000916 | 6.1e-05 |
| 2 | B vs SFT | 0.0358 | 0.00013 | 3.05e-05 |

See the [exact calculation](validation-v6-rl.md#exact-calculation). We used seeds 0, 1 and 2 and the test split’s fund family IDs.

## What the scores cover

We fixed all four checkpoints, the three seeds and the filing groups before the first test request. This was a single evaluation of final checkpoints. We made no adjustments to training, prompts, settings or thresholds based on these results. The 300 cases cover 30 filings from 24 families. Each country has 50 examples of each verdict. Both filing and review dates are on or after June 1, 2026. Earlier experiments used some of the same sources. The dates cannot establish what the base model saw in pretraining.

For each source with an original, a harmless rewrite and a required rejection, we chose the original, the version labeled `reescrita_inofensiva` and the lowest-numbered version requiring rejection. We checked the edit differences and labels before inference. This gives 14 Brazilian and 11 US filings across 22 families. All 300 cases count toward the main table, including the five filings without a complete group.

A group passes when all three verdicts are correct and every reference finding on the defective version has a strict match. The automated match checks type, text overlap and provision compatibility. It allows extra findings. It cannot prove that a citation supports a legal conclusion. This is an automated proxy for evidence quality. The results also leave open whether each question would resolve the missing information. That requires blinded review.

## Reproduction

We ran [the same checkpoints and serving configuration as validation](validation-v6-rl.md#reproduction) on the same Brev H100 PCIe with 80 GB, Halo 1.3.0 and vLLM 0.32.0. All four used the same user messages, decoding settings and 16,384-token output limit. We reused B immediately after validation, then loaded A, SFT and Base. File hashes and image settings matched the pinned revisions. The [aggregate record](strict-oot-v6.json) gives hashes, seed results and uncertainty estimates. Raw filings and model answers stay private.

From the private Halo checkout at `f4e5ff3ae38ef499157e1e4202659673ae4960ae` in `fund_terms/eval`, run with the necessary Hub access. The script uses the local vLLM launcher. We used forwarded servers and separate output directories, then matched case IDs, labels, prompt token counts, settings and answer hashes before combining scores.

```bash
set -e
dataset=hf://datasets/gambitech/fund-terms-review-strict-oot-audited-300@0a9ba98102d1c0938f2b56d72dae6a5c09f7688d/test.jsonl
evaluate_checkpoint() {
  python3 -m fteval reproduce --name "$1" --model "$2" --revision "$3" \
    --dataset "$dataset" --finding-schema audited_v1 --cases all \
    --seeds 0,1,2 --concurrency 32 --out /tmp/ft-strict-oot-v6
}
evaluate_checkpoint v6-b gambitech/ft-nemotron-rl-v6-b 5fe33dea4e156645770933c875bbdc390f5dbcfe
evaluate_checkpoint v6-a mlemes/ft-nemotron-rl-v6-a 31ab574ce1da223181bf1359fd5236cde29191cd
evaluate_checkpoint v6-sft mlemes/ft-nemotron-sft-v6 27560260780bf961b216a5d77dfd0e6d53f9961b
evaluate_checkpoint base nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 a9904d24bcc1d289a1950fa9d2b978c47cf903b9
```

For paired intervals, use the [validation scoring snippet](validation-v6-rl.md#reproduction) with `/tmp/ft-strict-oot-v6` as the input. For each filing group and seed, require three parsed answers with `overall == gold_overall` and `matched_strict == gold` on the required rejection. Sum passes and attempts by fund family, ordered by original case ID. Use the evaluator’s `clustered_ci` and `cluster_draws` with 1,000 draws and seed 1234.

## Brev usage

The single H100 request ran from 21:07:27 to 23:00:49 UTC on December 13, 2026. Provisioning, loading, the two RL validation runs and all four strict test runs took about 1 hour and 53 minutes together. At $3.756 per hour the elapsed-time estimate is $7.10. Base and SFT validation used previously saved results. The estimate excludes those earlier runs.
