# Targeted V6 training dataset

**Keep RL on hold.** White Circle flagged 87 answers. All 87 already earned zero, so the deduction changed no rewards. Both training files have the same SHA-256, `ecafeda60d1074c838efcb3d9105ff6080f54ad363bc2f4342ba12b351599552`. The launch check refused this exact generation. No pilot or RL training ran.

[Private training release](https://huggingface.co/datasets/mlemes/ft-nemotron-v6-targeted-rl/tree/bcf38752d9be04877b9ba8bf97a53459eb7702c0) · [Counts](targeted-v6.json) · [Release pin](../training/rl/config/targeted_release.json) · [Selection code](../training/rl/targeted_v6.py) · [Scoring code](../training/rl/targeted_score.py)

| December 13, 2026 | Brazil | US | Both |
|---|---:|---:|---:|
| Cases | 48 | 48 | 96 |
| Answers | 384 | 384 | 768 |
| Correct verdicts | 138 | 137 | 275 |
| Positive task scores | 42 | 51 | 93 |
| Flagged answers | 77 | 10 | 87 |
| Cases with any flag | 29 | 8 | 37 |
| Cases with a changed training signal | 0 | 0 | 0 |
| Distinct comparisons required | 16 | 16 | 32 |

On the same selected prompts the first four answers received 40 flags. The additional four received 47. Neither set triggered a deduction. The 22 retained prompts accounted for 26 flags across all eight answers. Only eight US cases had any flag, so changing the penalty floor alone cannot meet the US requirement.

The two policies flagged 26 unhelpful requests and 80 claims contradicted by evidence, with 19 answers flagged by both. The score came from 901 distinct White Circle packet checks. Cached replay reproduced both arm files and the entire report byte for byte. The original competition environment was restored to its previous inactive state and policy list. The two new policy definitions remain available.

The additional generation used one Brev H100 PCIe 80 GB for 18 minutes 31 seconds from request through release. At $3.756 per hour that is an estimated $1.16. The visible balance changed from $16.50 to $15.55. The White Circle usage endpoint reported $0 over its 13-day window after scoring. These are snapshots and estimates. No Modal training credits were spent on this experiment.

## What changed

We selected 96 of the 192 [numbered prompts](visible-v6.md) from the [audited training split](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747). We deliberately retained the 22 prompts identified by the earlier optimistic bound on distinct answers. These had potential for a comparison. No White Circle decisions were available for this selection.

Within each country and verdict, we filled the remaining places by sorting the SHA-256 of `v6-targeted-1:` followed by the case ID as UTF-8. After sorting the entire selected cell by that same key, we interleaved the six cells into two balanced blocks of 48. There are 16 cases per country and verdict, sharing 94 source filings across 96 prompts.

Both arms use the same eight answers per prompt. The [original four](https://huggingface.co/datasets/mlemes/ft-nemotron-v6-visible-rollouts/tree/baf2a2067c8ed749bc73d8f763db495df38b7aee) have seeds 42–45. We generated only seeds 46–49, using the [same SFT export](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b), temperature 0.7, top-p 0.95, thinking disabled, and up to 6,128 generated tokens. Every original answer remained in place. The experiment used no validation or test examples.

## What the policies can change

Arm A receives the [task score](../training/rl/redesign_score.py). Incorrect verdicts and malformed answers get zero. Correct approvals receive one. For other correct verdicts the scorer matches findings one to one, with partial credit for location or a close repair. We compare text against the original unmarked filing. The clause and all cited document IDs must resolve in the numbered prompt. An edit must start in the cited clause. Its text may extend into adjacent cited passages. This fixes a bug where the inserted markers could invalidate the very citations requested. Resolving a passage ID alone cannot prove a claim.

Arm B gets the same reward minus 0.20 once if either [White Circle policy](../training/rl/config/redesign_policies.json) fires, floored at zero. Halo's full-view scorer checks for an unhelpful request or a claim contradicted by the supplied evidence. The [evidence selector](../training/rl/audited_wc.py) can send separate packets for different cited rules. Identical deployment, context and answer combinations reuse a receipt. The task reward never supplies a policy flag.

A changed flag can leave the training signal unchanged. We compute Halo's normalized advantages separately for each arm. A comparison counts once per case if the advantage gap shifts by at least 0.25 between different answers with the correct verdict. The result describes this selected training batch only. A benefit to unseen cases would require evaluation after training.

## Safeguards for a direct run

The [targeted path](../training/rl/targeted_guard.py) skips a separate pilot. Before training it checks the paired files, approved configuration, checkpoint, token lengths and sampler order. It retains the agreed minimum of 16 distinct comparisons per country. It does not require a prior pilot memory record or 32 prior preference votes. The existing four-answer path retains its original checks.

Both arms keep all 768 answer positions, including equal-reward groups. Eight GPUs, one answer per device and eight accumulation steps give 64 answers per update and 12 updates per arm. We log from the first step, stop on non-finite training metrics or a failed process, and verify checkpoint parameters before continuing. Skipping the pilot leaves GPU memory fit unverified. These checks cannot guarantee quality on unseen cases.

## Reproduction

Use the private Halo repository at the commit containing this note. The [server command and container digests](visible-v6.md#reproduction) are unchanged. Set `TRAIN` to the pinned training file, `PRIOR` to the previous rollout JSONL beside its manifest, `MODEL` to the complete SFT export, and `OUT` to an empty private directory.

```bash
RL="$PWD/fund_terms/training/rl"
export PYTHONPATH="$PWD:$RL:$PWD/fund_terms/eval:$PWD/fund_terms/results"
source_args=(--train "$TRAIN" --prior "$PRIOR")
python3 "$RL/targeted_v6.py" export "${source_args[@]}" --out "$OUT/prompts.jsonl"
python3 "$RL/targeted_v6.py" collect "${source_args[@]}" --prompts "$OUT/prompts.jsonl" \
  --model-dir "$MODEL" --base-url http://127.0.0.1:8000/v1 --concurrency 32 --timeout 600 \
  --out "$OUT/rollouts.jsonl"
```

For an exact replay, use the frozen rollout file with its manifest and the operator's original deployment JSON and receipt directory. Re-sampling or using a different live deployment can produce different answers or flags. Offline publication needs no API key. The deployed scorer used the White Circle SDK 0.2.0 and Halo 1.3.0.

```bash
args=("${source_args[@]}" --rollouts "$OUT/rollouts.jsonl" --deployment "$DEPLOYMENT" --cache "$RECEIPTS")
python3 "$RL/targeted_score.py" "${args[@]}" --model-dir "$MODEL" --out "$OUT/paired"
```

A new live scoring pass needs the private competition environment, both exact assistant-only policies and an API key. The deployment JSON records the project, condition ID, environment, region, named policy IDs and the policy definition digest. Run the same scoring command with `--live` to populate private receipts first. After scoring, restore the original policy list and inactive state. The published training files contain no service credentials.

## Check the result without service access

Download the private snapshot, set `DATA` to its directory, and run these commands. The table counts an answer once even when both policies fire.

```bash
(cd "$DATA" && sha256sum -c SHA256SUMS && cmp arm_a.jsonl arm_b.jsonl)
python3 - "$DATA" <<'PY'
from collections import Counter
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
report = json.loads((root / "report.json").read_text())
rows = [json.loads(line) for line in (root / "arm_a.jsonl").read_text().splitlines()]
counts = Counter()
for g, row in zip(report["groups"], rows, strict=True):
    flags = [any(f.values()) for f in g["flags"]]
    country = g["country"]
    counts[country, "cases with flags"] += any(flags)
    counts[country, "flagged"] += sum(flags)
    counts[country, "first four flags"] += sum(flags[:4])
    counts[country, "positive"] += sum(r > 0 for r in row["rewards"])
    assert all(not flag or reward == 0 for flag, reward in zip(flags, row["rewards"], strict=True))
print(counts, report["counts"], report["contrasts"])
PY
```
