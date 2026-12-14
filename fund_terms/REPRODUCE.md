# Reproduce Fund Terms Review V6 RL B

We selected B for the White Circle Halo Competition after comparing the fixed checkpoints. The supervisor, A and B have different error costs. [Read the strict test](results/strict-oot-v6.md) before considering any use. None of these checkpoints should approve a filing automatically.

## Inputs

The commands below use public downloads. You can supply local copies with `--model-dir` and `--data-dir`. Keep credentials outside the checkout.

We masked personal identifiers in 12 supervised rows and one prompt shared by both RL arms after training. The public training inputs differ from the recorded run. The answers, rewards, validation and strict test files, checkpoints and reported scores are unchanged. For the affected lines and hashes see each release’s `redactions.json`. The submitted checkpoints support direct evaluation. A new training run can yield different weights.

| Input | Revision |
|---|---|
| Four source files for audited reconstruction | [Clean source snapshot](https://huggingface.co/datasets/gambitech/fund-terms-review-v6-source-public/tree/a92d7bd5f499ceb77f0c8dfecdcabc5b3606b178) |
| Base | [NVIDIA Nemotron 3.5 Lightning 30B-A3B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) |
| Supervised data | [3,486 train and 300 validation cases](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486-public/tree/d24873421f6d22138022c5457c70f8746075cdf3) |
| Supervised checkpoint | [SFT step 29](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b) |
| Frozen GRPO inputs | [96 groups, eight completions each](https://huggingface.co/datasets/gambitech/ft-nemotron-v6-measured-rl-public/tree/8ccd14050e9c23e176ddc813403f5bfaf7685d70) |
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

Verify the published pair with `sha256sum -c SHA256SUMS` in the RL snapshot. The [original paired run](results/rl-v6-runs.md) used Modal and generation `465395d295ea2088cb12`. The [screening record](results/measured-v6.md#reproduce-the-screen) describes selection before masking. The local entry point verifies the masked generation `e4073dce280ce56b518c` and uses the recorded rewards. It needs no new policy calls.

## Evaluate

Run the following on one H100 PCIe 80 GB using the public Halo vLLM image identified in [the aggregate run record](results/strict-oot-v6.json). The evaluator only sends the user turn and scores against the held-out answer locally. Set a fresh output directory. The [complete command list](results/strict-oot-v6.md#reproduction) covers Base, SFT, A and B. Use the [validation instructions](results/validation-v6-rl.md#reproduction) for the separate seed-0 comparison.

```bash
cd fund_terms/eval
python3 -m fteval reproduce --name v6-b --model gambitech/ft-nemotron-rl-v6-b \
  --revision 5fe33dea4e156645770933c875bbdc390f5dbcfe \
  --dataset hf://datasets/gambitech/fund-terms-review-strict-oot-audited-300@0a9ba98102d1c0938f2b56d72dae6a5c09f7688d/test.jsonl \
  --finding-schema audited_v1 --cases all --seeds 0,1,2 --concurrency 32 --out /tmp/ft-v6-b-eval
```

For an independent retrain, use the same evaluator with `--name rerun-b --model "$NEW_EXPORT" --revision "$NEW_REVISION"` and a fresh `--out` directory. Supply the retrained Hub repository and its exact commit. The convenience selector `--checkpoint v6-b` always loads our submitted checkpoint. For an already running server, specify its `--base-url` and `--served-model` as well.

Report the mean of per-case strict finding F1. Also report accuracy, false approvals, failures and country results. Empty matching lists get full finding credit on parsed answers. A missing or malformed response cannot earn that credit. See the [paired tests](results/strict-oot-v6.md#one-sided-tests) for uncertainty and the [scoring code](eval/fteval/metrics.py) for definitions.

## Judge rerun

Use the command in [the manifest](../competition/submission.yaml) from the checkout root. Set CHECKPOINT to `base` or `v6-b` (default). Each choice binds one repository, revision and server alias. SEEDS defaults to `0,1,2`. Set EVAL_DATA to an alternate audited JSONL file for fresh items. EVAL_OUT defaults to a new external directory. Use the same explicit directory for different models only when input and seeds match. TRAIN_OUT is a new directory for the training command.

The competition request is eight B200s for training and one visible GPU from that node for evaluation. Historical evaluation used one H100 PCIe. The 180 minutes are a scheduling allowance, not observed trainer time. B trained for 16m51s on Modal. A clean B200 evaluation has not been measured. Allow at most 30 minutes for preparation outside training and evaluation and two hours per tuned seed including scoring, excluding engine startup.

Run the evaluator without VLLM_SERVER_URL to start a local server automatically. For separate serving, use a fresh process for each checkpoint on the pinned vLLM image. Run this shell block on the serving host with CHECKPOINT set to the same value on both sides. Use a private network and forward the loopback endpoint to the evaluator. Never expose the endpoint publicly.

```bash
set -eu
case "${CHECKPOINT:-v6-b}" in
  base) repo=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
        rev=a9904d24bcc1d289a1950fa9d2b978c47cf903b9 ;;
  v6-b) repo=gambitech/ft-nemotron-rl-v6-b
        rev=5fe33dea4e156645770933c875bbdc390f5dbcfe ;;
  *) exit 2 ;;
esac
vllm serve "$repo" --revision "$rev" --host 127.0.0.1 --port 8000 \
  --served-model-name "${CHECKPOINT:-v6-b}" --max-model-len 262144 \
  --enable-prefix-caching --async-scheduling --mamba-backend flashinfer \
  --mamba-ssm-cache-dtype float16 --reasoning-parser nemotron_v3 --trust-remote-code
```

Set VLLM_SERVER_URL to `http://127.0.0.1:8000/v1` on the evaluator after forwarding. The preflight verifies the alias before any scoring request. The API does not attest the loaded weights. Check the launch log for the pinned revision. Use `--dry-run` on the evaluator without an external URL to inspect its exact launch command.

## Platform evidence

| Platform | Caller and result |
|---|---|
| White Circle | [Policy scoring](training/rl/redesign_wc.py) and [paired selection](results/measured-v6.md) |
| Modal | [SFT](training/sft/modal_app.py), [RL](training/rl/modal_app.py) and [paired jobs](results/rl-v6-runs.md) |
| OpenRouter | [Case generation](dataset/casegen-pipeline/casegen/run_generation.py) and [screening](dataset/audited/audit_requests.py) |
| Firecrawl | [Table alignment](dataset/markdown_pdf.py) and [source checks](dataset/casegen-pipeline/casegen/govcheck.py) |
| Baseten | [OpenRouter judge configuration](eval/configs/eval.example.yaml) and [request logic](eval/fteval/__main__.py). Calibration only. |
| Lovable | Private report built from [the report source](https://github.com/GambiTechnologies/fund-terms-review), with recorded output only. |

The team’s separate code is Apache-2.0. The adapted SFT recipe retains the [upstream Halo terms](../LICENSE) for the borrowed configuration. Model and data notices remain separate from code licensing.
