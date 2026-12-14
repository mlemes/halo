# Fund Terms Review

**Current entry · V6 RL B** · [Lovable report and demo source](https://github.com/GambiTechnologies/fund-terms-review)

Fund counsel and compliance staff check whether a draft needs an edit, a missing fact or no action. The model proposes a decision for human review. It must never clear filings on its own.

[Reproduce V6 RL B](REPRODUCE.md) · [Question review](results/question-review.md) · [Measured training groups](results/measured-v6.md) · [Validation](results/validation-v6-rl.md) · [Strict test](results/strict-oot-v6.md)

The final run used audited SFT step 29 and 96 groups of eight frozen responses. Only B used the White Circle penalty. Against SFT, B got 26 more verdicts right across 900 decisions but cleared 93 more cases that needed action.

## Earlier experiments and supporting instructions

V2 was the earlier candidate. The [frozen answers](results/rl-v6-signal.md) rule out the planned full comparison. Even if the policy could flag any answer, Brazil could supply at most 12 of the required 16 comparisons. Neither arm ran with that early pool. [Live calibration](results/v6-white-circle.md) failed twice. The revised policies changed normalized advantages on four of 192 prompts. Only three Brazilian and zero US prompts qualified for comparison.

Our Halo Competition entry (`ft-nemotron`) tests whether post-training helps Nemotron 3.5 Lightning 30B review Brazilian and U.S. investment fund filings against the rules in force on the review date. The model returns a verdict with evidence, proposed edits, or questions about missing facts.

1. **Supervised fine-tuning.** Build [labeled cases](dataset/TRAINING_DATASET.md), [replay the audited release](dataset/audited/README.md) from fund filings and [fine-tune the base model in Halo](training/sft/README.md) to produce structured, evidence-backed reviews.
2. **Offline GRPO.** The first matched comparison used a task score in V3 and a White Circle penalty in V4. Removing equal-reward groups eliminated all adverse cases from the training selection. Both models collapsed on a partial evaluation. The [audited design](training/rl/AUDITED.md) instead keeps a fixed prefix of balanced prompts and all four answers in each group.
3. **Evaluation.** Compare the base, fine-tuned, and RL checkpoints on the same held-out cases. Use `fteval` to measure verdict accuracy and finding-level precision, recall, and F1. See the [evaluation guide](eval/README.md).

The archival V2 model was Halo LoRA SFT on 8×B200 on Modal, best validation loss 0.4550 at step 75 of 95, published privately as `gambitech/ft-nemotron-sft-v2` (revision `c6cc4ff219bfa910c69b5f3478759f41f63679c9`). That repository has since been deleted from the Hub, so the revision pin is archival and cannot be downloaded. The SFT stage cost $198.17 on Modal, all covered by credits. [Run, metrics and costs](training/sft/README.md#run-lora-v1-2026-12-08).

On 1,483 held-out cases at three seeds, V1 and V2 scored 62.26% and 84.67% verdict accuracy and 4.02% and 15.03% strict finding F1. The Brev allocations cost an estimated $28.40 and $5.85, including $27.59 and $3.86 during scoring. [Paired evaluation](eval/README.md#paired-brev-evaluation)

V3 and V4 reached 10.55% and 11.56% verdict accuracy on 891 Brazilian responses each, versus 88.55% for V2 on that slice. No US comparison was completed for those runs. V5-A restored verdict coverage but doubled false approvals from 54 to 108. V5-B did not run. [Full V2 comparison](results/eval-v1-v2-report-v2metrics.json) · [V5-A comparison](results/eval-v2-vs-v5a-report.json). The historical evaluation informed further development. Use [fresh items](eval/README.md#fresh-items) for confirmation.

The [submission notes](../competition/SUBMISSION.md) track dataset and model releases. Code in `fund_terms/` is [Apache-2.0](LICENSE), except recipes adapted from Halo, which keep the [Halo License](../LICENSE); changes to Halo outside this directory use the Halo License.
