# Did the question ask for the missing fact?

After checkpoint selection we asked one independent model, GPT-6.1 Terra at high effort, to compare the reference and proposed questions in Portuguese and English. We hid the model names, scores, decisions and source filings. We used the same 150 cases with a missing fact and all three decoding seeds for each RL arm.

| Arm | Decisions | No question | Asked | Same fact | Same fact and strict match |
|---|---:|---:|---:|---:|---:|
| A | 450 | 255 | 195 | 52 | 15 |
| B | 450 | 252 | 198 | 59 | 18 |

The reviewer credited questions that clearly requested the same missing fact or document, including necessary dates, thresholds and context. It accepted equivalent requests and allowed extra details if the central request matched. It rejected vague, partial, unrelated or misdated requests. An omitted question received zero. Of 393 question pairs, 349 were distinct. We sorted distinct pairs by SHA-256 of the UTF-8 reference question, a tab and the proposed question. We applied the same blinded label to every repeat. B received credit 26 times in Brazil and 33 times in the US. A received credit 21 and 31 times respectively.

This exploratory check measures wording. The [official scorer](../eval/fteval/matching.py) checks finding type and provision compatibility for missing facts. It gave 31 strict matches to A and 34 to B. One model can misread context, especially without the filing. The seven additional credited B decisions do not establish that a policy prevented errors. No human expert rating, independent retraining or new White Circle grading was performed. No labels entered training or the official score.

## Replay

Use the original combined scores from the [three-seed run](strict-oot-v6.md#reproduction). Run from the checkout root.

```bash
python3 fund_terms/results/question_review.py /tmp/ft-strict-oot-v6/scores.jsonl
```

The [frozen labels](question-labels.json) are keyed by question-pair hash. The script rejects missing pairs, duplicate decisions and changed question text. New generations need new blinded labels. This analysis is separate from the official evaluation command.
