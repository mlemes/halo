# V6 paired offline GRPO runs

Both runs started from the [same SFT model](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b). We used Halo 1.3.0 on eight Modal B200 GPUs with seed 42. Both runs used all 96 groups from [the measured dataset](https://huggingface.co/datasets/gambitech/ft-nemotron-v6-measured-rl/tree/eff861389f6d947e1daaf5e4b2600c94a8ecbf1d). The learning rate and cumulative answer token count matched at every step. Both processed 193,483 unmasked answer tokens. We skipped the separate pilot.

| December 13, 2026 | [A · Task reward](https://huggingface.co/mlemes/ft-nemotron-rl-v6-a/tree/31ab574ce1da223181bf1359fd5236cde29191cd) | [B · Task reward with White Circle](https://huggingface.co/gambitech/ft-nemotron-rl-v6-b/tree/5fe33dea4e156645770933c875bbdc390f5dbcfe) |
|---|---:|---:|
| Answers used | 768 | 768 |
| Updates completed | 12 | 12 |
| GPU queue | 10m 24s | 11m 17s |
| GPU time including setup and saving | 20m 34s | 16m 51s |
| Tensors changed from SFT, out of 6,243 | 5,958 | 5,958 |
| Missing, non-finite or wrong shape | 0 | 0 |

The two runs took 70m 17s from launch through the last checkpoint check, including GPU queues and CPU checks. The December 13 Modal billing snapshot reported $41.25 for the training app and $4.81 for the two transfers, or $46.06 in metered usage before credits and allowances. The workspace showed $0.00 billed at the check.

White Circle changed how the training update weighted two different answers with the correct verdict on 45 selected cases. That measures the training signal. [Validation](validation-v6-rl.md) and [strict out-of-time results](strict-oot-v6.md) compare each arm with SFT. The two training losses use different rewards and cannot establish a winner.

## Verification

[Run metrics and tensor checks](rl-v6-runs.json) · [Modal log](https://modal.com/apps/yankaled/main/ap-Gr8Enk5XS2jgpeBn6XtlnK) · [Training source](https://github.com/mlemes/halo-private/tree/80e89c47cf20ce5d3263e8e36355b6187789f8b3/fund_terms/training/rl)

We checked each weight against SFT after training and verified all model files against their private Hugging Face revisions. All 19 files in each export matched their Hub revision. All 13 weight shards differed between the two exports. The Modal client timed out waiting for final log streaming after it returned the checkpoint checks. Modal recorded both GPU calls and all three CPU checks as successful. Both checkpoints inherit the base model’s OpenMDW 1.1 terms. We have kept them private pending release review.

## Reproduce

Use commit `80e89c47cf20ce5d3263e8e36355b6187789f8b3`. Follow the [dataset replay](measured-v6.md#reproduce-the-screen) to create `$OUT/paired`. Place the pinned SFT export under `checkpoints/audited-export` on the `ft-rl` Modal volume. Use the same Blackwell 1.3.0 image pinned in [the launcher](../training/rl/modal_app.py). These commands start GPU jobs. Set `TAG` to a fresh name for each rerun. The recorded tag was `v6-measured-465395d2`.

```bash
export FT_RL_TRAIN_ONLY=1
: "${TAG:?Set a fresh run tag}"
modal volume put ft-rl "$OUT/paired" "rl/groups/$TAG"
python -m modal run --detach fund_terms/training/rl/modal_app.py \
  --step train --audited --arm both --generation 465395d295ea2088cb12 --tag "$TAG"
```

Keep the local entrypoint running until both arms finish. It checks the generation and SFT export, runs A, verifies the saved weights, runs B and repeats the weight checks. New runs may differ because of GPU nondeterminism and scheduling. Use the pinned checkpoints for evaluation.
