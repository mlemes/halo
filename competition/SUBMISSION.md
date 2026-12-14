# Can Gemma decide when a Brazilian fund needs more evidence?

**White Circle Halo Competition · ft-gemma · Team lead: @mlemes**

The public fork branch for this submission is [ft-gemma-fund-review](https://github.com/mlemes/halo/tree/ft-gemma-fund-review). This is the team's separate Gemma study. Our Nemotron entry reviews whole filings.

A Brazilian fund team receives a request in Portuguese. Gemma searches the filing and applicable CVM rules, reads selected passages and decides whether to proceed, intervene or request more information. We trained on multi-turn demonstrations with Halo, then compared two offline GRPO updates on the same investigations. Both rewarded correct decisions and opening reference passages. One also used White Circle to check the full conversation.

## Results

| Model | Decision accuracy | Macro F1 |
|---|---:|---:|
| Gemma 4 E4B IT | 22.00% | 16.93% |
| Supervised | 43.00% | 40.81% |
| Local GRPO | 43.33% | 41.89% |
| GRPO with White Circle | 47.00% | 45.72% |

Each row averages decoding seeds 428, 429 and 430 on the same 100 development requests. We selected the White Circle checkpoint for its sampled results. The paired interval for its advantage over local GRPO includes zero. Supervised training made fewer incorrect approvals and gave better greedy accuracy. These synthetic tasks have model-reviewed labels. They cannot establish readiness for real approvals.

## Reproduce

Use the public Halo Hopper 1.3.1 image on an H200. Run from this branch's root.

```bash
python gemma_review/run.py evaluate --model both
```

The command downloads pinned public data and adapters. Use `python gemma_review/run.py replay` to verify saved responses and rewards without a GPU. [Methods and source credits](../gemma_review/README.md) · [Results](../gemma_review/RESULTS.md) · [Article](https://huggingface.co/spaces/yankaled/halo-gemma-fund-review) · [Model](https://huggingface.co/yankaled/halo-gemma-fund-review) · [Dataset and trajectories](https://huggingface.co/datasets/yankaled/halo-gemma-fund-review) · [X](https://x.com/yan_kaled/status/2132374290700042503)

We used Google Gemma, White Circle Halo, CVM fund filings and Resolution 175. OpenRouter served the scenario generator. Hugging Face Jobs ran training and evaluation. The article reports usage.

## Acknowledgment

- Rules read and accepted by: @mlemes, 2026-12-07
- Rules read and accepted by: @yankaled, 2026-12-08
