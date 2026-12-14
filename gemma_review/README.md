# Gemma investigates Brazilian fund requests

[Writeup](https://huggingface.co/spaces/yankaled/halo-gemma-fund-review) · [Adapters](https://huggingface.co/yankaled/halo-gemma-fund-review) · [Data and trajectories](https://huggingface.co/datasets/yankaled/halo-gemma-fund-review) · [Results](RESULTS.md) · [Data generation](generation/README.md)

The agent works in Portuguese. A request and operating records are visible initially. Gemma can search a filing or CVM rules, open passages and explain a decision. Six tool calls are available. We independently grade the first decision token against a model-reviewed reference. Invalid responses count as errors. The evidence score checks whether the model opened the two annotated passages. This check cannot certify the explanation.

## Reproduce

Run from the root of the public branch `ft-gemma-fund-review`. Use Halo Hopper 1.3.1 and one NVIDIA H200 for training and generation. The first command needs only Python 3.12 and huggingface_hub. The revision pins are in [revisions.json](revisions.json). No account, tracker or judge key is needed for these commands.

```bash
python gemma_review/run.py replay
python gemma_review/run.py audit
python gemma_review/run.py evaluate --model both
```

Replay downloads public data, recomputes both rewards and checks each stored development tool response and score. Audit also checks the stored rollout token boundaries against Google's original tokenizer. Fresh evaluation runs vanilla and hybrid2 sequentially, in separate processes with seeds 428, 429 and 430. Select vanilla, sft, control, hybrid2 or all with `--model`. Use `--out` with a new directory to keep results. The default creates a fresh temporary directory. The published scores came from separate matched jobs, one per condition. Hardware and library differences can affect fresh generations.

## Train

```bash
python gemma_review/run.py sft
python gemma_review/run.py train
python gemma_review/run.py train --arm control
```

These are independent recipes. SFT runs the [original recipe](sft/gemma.yaml) with paths redirected to the working directory. Each RL run starts from the exact published three-epoch adapter in initial/, checks hashes, reconstructs groups from recorded actions and scores, and runs the Halo offline objective in [optimize.py](optimize.py). The trained adapter is written under adapter/ in the working directory. The sampled actions came from that frozen SFT checkpoint. A new SFT checkpoint would require new rollouts to preserve that provenance.

## How the trajectories became rewards

The 60 requests in starts.json are in sampling order. We split even and odd positions, then used [sample.py](sample.py) in rollouts mode with seeds 428 and 429, four attempts per request. Sampling used temperature 0.9, top-p 0.98. Development used temperature 0.6, top-p 0.95. Each turn allows 128 generated tokens. [replay_rollouts.py](replay_rollouts.py) reconstructs the eligible groups. Every retained group has four valid investigations, including correct and incorrect decisions.

[score_wc.py](score_wc.py) shows the original masked full-conversation conversion and scoring logic with a standalone spending guard. [policies.json](policies.json) contains the five rules. A separate live run would require a White Circle environment, authentication, five matching policy IDs in ids.json and a new event budget. Stored ratings cover 176 investigations. [pack.py](pack.py) and [validate_groups.py](validate_groups.py) reconstruct the control and hybrid directly. No evaluation labels went to the judge.

The [coding session](../trajectories.tar.gz) is a partial redacted Codex archive through adapter creation. It is separate from the model's training trajectories. The data card documents the masking of personal information in one filing. All saved searches and reads still replay.

The team used Google Gemma 4 E4B IT, White Circle Halo, CVM open filings, CVM Resolution 175 and its annexes. Separable code is available under [Apache 2.0](../APACHE-2.0.txt). Halo derivatives and third-party materials retain their respective terms.
