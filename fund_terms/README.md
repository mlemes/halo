# Fund Terms Review

Our Halo Competition entry (`ft-nemotron`) tests whether post-training helps Nemotron 3.5 Lightning 30B review Brazilian and U.S. investment fund filings against the rules in force on the review date. The model returns a verdict with evidence, proposed edits, or questions about missing facts.

1. **Supervised fine-tuning.** Build [labeled cases](dataset/TRAINING_DATASET.md) from fund filings and [fine-tune the base model in Halo](training/sft/README.md) to produce structured, evidence-backed reviews.
2. **Offline GRPO.** Collect four candidate reviews per case from the fine-tuned model, answering the same single-turn prompt as SFT and evaluation (no tool turn). Train both variants with LoRA on 8×B200 on those same answers; groups whose rewards are equal in both arms are dropped from both. **V3** uses the task score. **V4** scales it by the fraction of White Circle checks passed. The two checks flag invented citations and approval with unresolved facts. See the [RL runbook](training/rl/README.md).
3. **Evaluation.** Compare the base, fine-tuned, and RL checkpoints on the same held-out cases. Use `fteval` to measure verdict accuracy and finding-level precision, recall, and F1. See the [evaluation guide](eval/README.md).

The fine-tuned model (V2) is trained: Halo LoRA SFT on 8×B200 on Modal, best validation loss 0.4550 at step 75 of 95, published privately as `gambitech/ft-nemotron-sft-v2` (revision `c6cc4ff219bfa910c69b5f3478759f41f63679c9`). The SFT stage cost $198.17 on Modal, all covered by credits. [Run, metrics and costs](training/sft/README.md#run-lora-v1-2026-12-08).

On 1,483 held-out cases at three seeds, V1 and V2 scored 62.26% and 84.67% verdict accuracy and 4.02% and 15.03% strict finding F1. The Brev allocations cost an estimated $28.40 and $5.85, including $27.59 and $3.86 during scoring. [Paired evaluation](eval/README.md#paired-brev-evaluation)

Both RL variants completed a [local smoke test](training/local_smoke/README.md) with simulated White Circle scores. The shared train-only prompt order is frozen. The eight-prompt pilot produced 32 shared responses. All scored zero, so RL is on hold. Pilot compute cost an estimated $5.73 on Brev including the storage allowance. Live policy scoring and RL training are pending. [Prompt lock and reward check](training/rl/README.md#frozen-v2-training-prompts)

The [submission notes](../competition/SUBMISSION.md) track dataset and model releases. Code in `fund_terms/` is [Apache-2.0](LICENSE). Changes to Halo outside this directory use the [Halo License](../LICENSE).
