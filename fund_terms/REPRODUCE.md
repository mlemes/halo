# Reproduce Fund Terms Review V6 RL B

We selected B for the White Circle Halo Competition after comparing the fixed checkpoints. The supervisor, A and B have different error costs. [Read the strict test](results/strict-oot-v6.md) before considering any use. None of these checkpoints should approve a filing automatically.

## Inputs

The repositories below are private during review. The default training command uses anonymous Hub downloads. For a private rehearsal, supply local copies of the pinned model and generation with `--model-dir` and `--data-dir`. Do not store credentials in the checkout. Release requires anonymous access to all inputs.

| Input | Revision |
|---|---|
| Original filings, cases and rules | [gambitech/whitecircle-halo-finance-2026](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/tree/4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b/fund-terms-review/sft-2026-12-06) |
| Base | [NVIDIA Nemotron 3.5 Lightning 30B-A3B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) |
| Supervised data | [3,486 train and 300 validation cases](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747) |
| Supervised checkpoint | [SFT step 29](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b) |
| Frozen GRPO inputs | [96 groups, eight completions each](https://huggingface.co/datasets/gambitech/ft-nemotron-v6-measured-rl/tree/eff861389f6d947e1daaf5e4b2600c94a8ecbf1d) |
| Control | [A, task score](https://huggingface.co/mlemes/ft-nemotron-rl-v6-a/tree/31ab574ce1da223181bf1359fd5236cde29191cd) |
| Submitted method | [B, task score with White Circle](https://huggingface.co/gambitech/ft-nemotron-rl-v6-b/tree/5fe33dea4e156645770933c875bbdc390f5dbcfe) |
| Evaluation | [Strict out-of-time test](https://huggingface.co/datasets/gambitech/fund-terms-review-strict-oot-audited-300/tree/0a9ba98102d1c0938f2b56d72dae6a5c09f7688d) |

The original run records preserve the personal namespace used during evaluation. The transfer to `gambitech` kept revision `5fe33dea4e156645770933c875bbdc390f5dbcfe` and all 20 files unchanged.

## Train B on one node

Use the pinned Halo 1.3.0 Blackwell image on eight B200s. Run from the checkout root with a fresh external destination. No Modal account, live White Circle call or tracking service is needed. The Blackwell GPU job trains the final stage starting at the exact frozen supervised checkpoint. It checks both arms’ input integrity but only trains B.

```bash
python3 fund_terms/training/rl/retrain_b.py --out "$(mktemp -d)/ft-v6-b"
```

Use `--dry-run` to see the plan without downloads, or `--prepare-only` to verify the inputs and write the effective config without launching GPUs. [The recipe](training/rl/config/grpo_v6_b.yaml) shows the settings after applying [the reviewed config generator](training/rl/targeted_guard.py). The launcher substitutes resolved directories and an isolated attempt path. The training and test sets stay separate. Offline GRPO uses seed 42, LoRA rank 32 and alpha 64, learning rate 0.00001, KL weight 0.04, normalized group advantages and 12 updates. The saved checkpoint must contain changed, finite weights.

For the original stages, [rebuild the audited splits](dataset/audited/README.md), then run the following on a separate eight-B200 allocation. The [run record](results/sft-v6-2026-12-13.json) shows the selected validation loss. A fresh retraining can change weights, so use the pinned SFT for exact replay of the frozen RL inputs.

```bash
python3 fund_terms/training/sft/retrain.py --audited --out /tmp/ft-v6-sft
```

[Replay selection and policy scoring](results/measured-v6.md#reproduce-the-screen) from the frozen SFT generations and White Circle receipts. Verify the two arm files and report byte for byte. [The original paired training run](results/rl-v6-runs.md) used Modal. The single-node entry point uses the same monitored Halo trainer, effective recipe and reviewed generation `465395d295ea2088cb12`.

## Evaluate

Run the following on one H100 PCIe 80 GB using the public Halo vLLM image identified in [the aggregate run record](results/strict-oot-v6.json). The evaluator only sends the user turn and scores against the held-out answer locally. Set a fresh output directory. The [complete command list](results/strict-oot-v6.md#reproduction) covers Base, SFT, A and B. Use the [validation instructions](results/validation-v6-rl.md#reproduction) for the separate seed-0 comparison.

```bash
cd fund_terms/eval
python3 -m fteval reproduce --name v6-b --model gambitech/ft-nemotron-rl-v6-b \
  --revision 5fe33dea4e156645770933c875bbdc390f5dbcfe \
  --dataset hf://datasets/gambitech/fund-terms-review-strict-oot-audited-300@0a9ba98102d1c0938f2b56d72dae6a5c09f7688d/test.jsonl \
  --finding-schema audited_v1 --cases all --seeds 0,1,2 --concurrency 32 --out /tmp/ft-v6-b-eval
```

Report the mean of per-case strict finding F1. Also report accuracy, false approvals, failures and country results. Empty matching lists get full finding credit on parsed answers. A missing or malformed response cannot earn that credit. See the [paired tests](results/strict-oot-v6.md#one-sided-tests) for uncertainty and the [scoring code](eval/fteval/metrics.py) for definitions.
