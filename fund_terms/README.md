# Fund Terms Review

Our Halo Competition entry (`ft-nemotron`) tests whether post-training helps Nemotron 3.5 Lightning 30B review Brazilian and U.S. investment fund filings against the rules in force on the review date. The model returns a verdict with evidence, proposed edits, or questions about missing facts.

1. **Supervised fine-tuning.** Build [labeled cases](dataset/TRAINING_DATASET.md) from fund filings and [fine-tune the base model in Halo](training/sft/README.md) to produce structured, evidence-backed reviews.
2. **Offline GRPO.** Collect four candidate reviews per case from the fine-tuned model after a shared evidence lookup. Train both variants on those same answers. **V3** uses the task score. **V4** scales it by the fraction of White Circle checks passed. The checks flag invented citations, false verification claims, and approval with unresolved facts. See the [RL runbook](training/rl/README.md).
3. **Evaluation.** Compare the base, fine-tuned, and RL checkpoints on the same held-out cases. Use `fteval` to measure verdict accuracy and finding-level precision, recall, and F1. See the [evaluation guide](eval/README.md).

Both RL variants completed a [local smoke test](training/local_smoke/README.md) with simulated White Circle scores. The live scoring pilot and full RL comparison are pending.

The [submission notes](../competition/SUBMISSION.md) track dataset and model releases. Code in `fund_terms/` is [Apache-2.0](LICENSE). Changes to Halo outside this directory use the [Halo License](../LICENSE).
