# Visible evidence IDs on V6 training prompts

**Stop before the RL pilot.** On December 13, 2026, the model used printed IDs in both citation fields for 611 of 867 findings. Only 113 of 474 edits quoted text found in a cited passage with all evidence IDs resolved. A real comparison between distinct correct answers was possible on at most 11 prompts in each country.

| Training diagnostic | Brazil | US |
|---|---:|---:|
| Prompts × samples | 96 × 4 | 96 × 4 |
| Valid answers | 371 | 365 |
| Correct verdicts | 143 | 124 |
| Prompts with at least two correct verdicts | 42 | 37 |
| Possible comparisons with unchanged scoring, any flags | 13 | 16 |
| Of these, clean approvals with identical correct answers | 10 | 11 |
| Optimistic ceiling including identical approvals | 21 | 22 |
| Optimistic ceiling with distinct correct answers | **11** | **11** |
| Of the distinct ceiling, requests for information | 2 | 0 |
| Cases with compatible findings citing printed IDs in both fields | 9 | 6 |

The [review protocol](../training/rl/audited_preflight.py) needs 16 comparisons per country and at least 24 wins across the 32, with ties counting as failures. Brazil misses 16 under unchanged scoring. Even perfect resolution of document aliases and wording could give at most 22 comparisons with different answer texts. A reviewer cannot prefer one of two identical answers on quality. We kept the threshold, recorded no votes and made no new White Circle calls.

[Aggregate counts](visible-v6.json) · [Private frozen answers](https://huggingface.co/datasets/mlemes/ft-nemotron-v6-visible-rollouts/tree/baf2a2067c8ed749bc73d8f763db495df38b7aee) · [Scoring code](visible_v6.py) · [Prompt builder](../training/rl/visible_ids.py)

The GPU was released after the batch. The first two attempts stopped before generation because the collector could not read the checkpoint and then could not resolve its container user. We assigned the private model copy to the collector user and supplied a matching local user entry. The successful run took 21 minutes including provisioning and shutdown. Across all attempts, elapsed time at listed rates estimates $3.49 in Brev credits. The observed balance moved from $19.33 to $16.50. Final billing may differ.

## What the numbers mean

We used blocks 5–8 of the [audited training pool](https://huggingface.co/datasets/gambitech/fund-terms-review-rl-audited-384/tree/d92498432bad1536e8bd3b9936d0d47d76e37229). Each country contributed 32 approvals, 32 rejections and 32 requests for information. These are new prompts relative to blocks 1–4. They share 85 source filing hashes and have different cases, so this cannot isolate the effect of numbering passages. No validation or test rows entered this check.

The script inserts a short instruction in the filing’s language and numbers whole lines in groups of roughly 800 characters. Removing the markers recovers the filing exactly. Rule IDs stay unchanged. A printed ID can exist and still point to the wrong text. We therefore count whether a quoted edit appears in the filing and whether it appears in any cited passage with all evidence IDs resolved. Neither check establishes legal correctness.

The `upper` count is a generous ceiling. A prompt needs at least two valid answers with the correct verdict. At least one must have a chance to earn points, since the 0.20 penalty stops at zero. We count clean approvals generously, even if a policy would never flag them. For other verdicts we require a finding of the right type with the same set of rule IDs. For edits we also require the original text or a substantial part of it in the document. This allows every wording review and document ID mapping to go in the model’s favor. The `distinct_upper` count also requires two different correct answer strings. These checks never change a label or pay a reward.

The stricter `printed_subset` counts only finding cases meeting those conditions with a printed clause and a nonempty list of resolvable document IDs on a compatible finding. It cannot rule out training on its own. Separately, `unchanged_possible` tries all 16 binary flag patterns with the existing offline scorer and a minimum shift of 0.25 in the gap between normalized advantages. That scorer still expects the original reference IDs. Neither figure measures actual White Circle detections.

## Reproduction

Use the private Halo checkout, Halo and whitehalo 1.3.0, and the exact [training file](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747). From the repository root, set `TRAIN` to its `train.jsonl` and `DATA` to the directory containing the frozen answers and their manifest. The CPU replay verifies the prompt order, model revision, seeds, file hashes, and four completed answers per case.

```bash
export PYTHONPATH="$PWD:$PWD/fund_terms/training/rl:$PWD/fund_terms/eval"
python fund_terms/results/visible_v6.py "$TRAIN" "$DATA/rollouts.jsonl" > /tmp/visible-v6.json
diff -u fund_terms/results/visible-v6.json /tmp/visible-v6.json
```

For collection, use one Brev H100 PCIe 80 GB and set `MODEL` to the local [checkpoint 29 export](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b). Use an empty `OUT` directory. The sampling settings are seeds 42–45, temperature 0.7, top-p 0.95, no thinking, and up to 6,128 generated tokens. New sampling can vary. Use the frozen answers for exact replay.

```bash
# Terminal 1, serving image public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name v6-sft \
  --tensor-parallel-size 1 --max-model-len 262144 --enable-prefix-caching \
  --async-scheduling --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 \
  --reasoning-parser nemotron_v3 --trust-remote-code

# Terminal 2, collector image public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
export PYTHONPATH="$PWD:$PWD/fund_terms/training/rl:$PWD/fund_terms/eval"
python fund_terms/training/rl/visible_ids.py export --train "$TRAIN" --out "$OUT/prompts.jsonl"
python fund_terms/training/rl/visible_ids.py collect --train "$TRAIN" --model-dir "$MODEL" \
  --prompts "$OUT/prompts.jsonl" --out "$OUT/rollouts.jsonl" \
  --base-url http://127.0.0.1:8000/v1 --concurrency 32 --timeout 600
```
