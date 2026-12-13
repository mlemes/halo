# Nemotron Lightning base versus V6 SFT

On December 13, V6 got **113 of 300 verdicts right**, up from **81 for base** on the same audited validation cases. Brazil accounted for 20 of the 32 additional correct verdicts. The US accounted for 12.

**V6 made 47 false approvals.** Base never approved a case and rejected 244 of the 245 cases for which we could parse a verdict. V6 correctly approved 35 clean cases and correctly requested more information in 30 cases, but it also missed 52 of 100 required rejections. Neither model is ready to clear filings automatically.

Base proposed 1,637 findings and matched 28 of 282 reference findings under the strict rule. V6 proposed 329 and matched 32. Much of the gain came from fewer unmatched findings. The balanced split gives each verdict equal weight. Production error rates could differ.

## Results

| Measure | Base | V6 SFT | Change |
|---|---:|---:|---:|
| Verdict accuracy | 27.00% | 37.67% | +10.67 pp |
| Verdict macro F1 | 15.70% | 37.48% | +21.79 pp |
| Strict finding F1 per case, primary | 3.18% | 18.66% | +15.48 pp |
| Strict finding F1 pooled across findings | 2.92% | 10.47% | +7.56 pp |
| Mean strict F1 on cases with findings | 4.77% | 10.48% | +5.71 pp |
| False approvals | 0/200 | 47/200 | +47 |
| Correct approvals | 0/100 | 35/100 | +35 |
| Correct rejections | 81/100 | 48/100 | -33 |
| Correct requests for information | 0/100 | 30/100 | +30 |
| BR correct verdicts | 34/150 | 54/150 | +20 |
| US correct verdicts | 47/150 | 59/150 | +12 |
| Parsed verdicts | 245/300 | 298/300 | +53 |
| Answers reaching the token limit | 40/300 | 0/300 | -40 |

Changes compare V6 with base. The unit pp means percentage points. Both models got 37 verdicts right on the same cases. V6 alone got 76 right, base alone got 44 right, and both missed 143. Each model had 16,384 output tokens available per case. Base generated 4,810 tokens per case on average and V6 generated 237. We kept unparsed answers and length cutoffs in the comparison.

The primary metric gives full credit when the answer parses and both finding lists are empty. Pooled F1 measures how well the model matched individual findings. The two scores answer different questions.

## How certain is the difference?

We resampled 21 fund families 1,000 times using bootstrap seed 1234. All cases in a family stayed together and each draw included both models. These paired 95% intervals describe uncertainty across families. With only sampling seed 0, they cannot measure variation across model runs.

| V6 minus base | Change | 95% interval |
|---|---:|---:|
| Verdict accuracy | +10.67 pp | +3.27 to +18.45 pp |
| Verdict macro F1 | +21.79 pp | +16.20 to +26.82 pp |
| Strict finding F1 per case | +15.48 pp | +12.04 to +19.20 pp |

## How to rerun the comparison

Both models saw the same 300 [audited validation cases](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747) with the same prompts and scoring rules. Each country has 50 cases of each verdict. The 300 strict out-of-time test cases stayed sealed. V2 used a different evaluation set and cannot be ranked here.

Use Halo 1.3.0 with vLLM 0.32.0 and one Brev H100 PCIe 80 GB per run. We verified both model snapshots and matched the image and serving flags. The image digest and revision pins are in the [run record](validation-v6-vs-base.json). We ran V6 at private Halo commit `949742f7641d3b9d72683cf645081bfeb2d6f556` and base at `4cc26413ddb6ad802545517f2844df7749734a78`. The evaluator code is identical in both commits.

From the latter checkout's `fund_terms/eval` directory, run these commands one at a time on the same GPU. They share an output directory so the evaluator computes the paired comparison. The original runs used separate servers with aliases `v6-base` and `v6-sft` forwarded to localhost and local copies of the pinned validation file. We checked that the case IDs, labels, input hashes and settings matched before combining the saved outputs with `fteval`. Sampling can vary with batch order even at the same seed.

```bash
dataset=hf://datasets/gambitech/fund-terms-review-sft-audited-3486@73f53b42554826c7451a8137bd59b792b331b747/validation.jsonl
python3 -m fteval reproduce --name base \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  --dataset "$dataset" --finding-schema audited_v1 --cases all \
  --seeds 0 --concurrency 32 --out runs/validation-v6-vs-base
python3 -m fteval reproduce --name v6-sft --model mlemes/ft-nemotron-sft-v6 \
  --revision 27560260780bf961b216a5d77dfd0e6d53f9961b \
  --dataset "$dataset" --finding-schema audited_v1 --cases all \
  --seeds 0 --concurrency 32 --out runs/validation-v6-vs-base
```
