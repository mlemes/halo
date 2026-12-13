# White Circle calibration and effect on V6 training answers

**Neither policy set qualified for training.** On December 13 we tested the three checks for vague questions, irrelevant questions and unsupported findings. The approved GPU budget covers the original estimate of about $71. Calibration and the small number of meaningful comparisons still prevent the planned experiment. No V6 RL weights were produced.

## What the policies caught

Each test included 20 original answers per country plus three deliberately flawed versions of each. Each individual check had 20 positive and 60 negative examples per language. The combined check had 60 positives and 20 negatives. The plan requires at least 90% precision and 80% recall for every individual check and their union in both languages.

| Country and check | First round precision | First round recall | Revised precision | Revised recall |
|---|---:|---:|---:|---:|
| BR vague | 17/34 | 17/20 | 5/5 | 5/20 |
| BR irrelevant | 18/27 | 18/20 | 11/11 | 11/20 |
| BR unsupported | 8/8 | 8/20 | 5/5 | 5/20 |
| BR any | 45/45 | 45/60 | 21/21 | 21/60 |
| US vague | 10/20 | 10/20 | 2/2 | 2/20 |
| US irrelevant | 19/19 | 19/20 | 6/6 | 6/20 |
| US unsupported | Undefined | 0/20 | 8/8 | 8/20 |
| US any | 32/32 | 32/60 | 16/16 | 16/60 |

The first policies often confused a vague question with an unrelated one. We clarified which requests had an identifiable subject and how to check allegations embedded in a question. We froze [the revised wording](v6-white-circle-policy-2.json) before scoring a fresh set. The second round had fewer cross-category flags but missed most planted errors. The rounds used different filings, so the change cannot be attributed to wording alone. Neither round estimates performance on natural answers.

## Did the penalty affect the training signal?

We kept the [original 192 prompts](rl-v6-signal.md) and all four completions per prompt. A subtractive penalty with a floor at zero cannot change any of the 667 answers already at zero. We therefore measured the revised policies on **all 101 positive answers**, with 82 distinct evidence receipts after caching. This diagnostic cannot be used as a complete paired training file. The service did not score the other 667 answers.

| Quantity | Pilot subset | Entire prefix |
|---|---:|---:|
| Prompts | 48 | 192 |
| Prompts with varying task scores | 17 | 62 |
| Positive answers | 30 | 101 |
| Answers penalized | 2 | 4 |
| Prompts with changed normalized advantages | 2 | 4 |
| Qualifying comparisons in Brazil | 2 | 3 |
| Qualifying comparisons in the US | 0 | 0 |

Every deduction came from the unsupported-finding policy. No deduction involved a clean approval. The original design requires 16 qualifying prompts **per country** before blind review. We have no evidence of a trained policy benefit. The 300 out-of-time cases stayed sealed.

## Reproduction

Use the private Halo checkout at `455c2696077cedea6a9604688d3a836d7f02faa3`, Halo 1.3.0, the pinned audited training split and the [frozen checkpoint and answers](rl-v6-signal.md#reproduce-the-bound). We ran Halo's `WhiteCircleScorer.score_one` on CPU with the full conversation view in the US region. The condition used only a second environment. After testing, we disabled the new condition and verified that the original conditions and eight prior policies were unchanged. Deployment identifiers, keys and raw responses stay private.

1. Run `audited_calibration.build` with all 384 RL IDs excluded. For each country it picks ten short and ten long single-gap cases from distinct families. Use the three original policies in `fund_terms/training/rl/config/audited_policies.json`. Score with `audited_wc.score`, verify every receipt and run `audited_calibration.report`.
2. For round two also exclude every case with a first-round source hash and matching prompt text for all exclusions. Among remaining eligible single-gap cases, keep families absent from round one. If fewer than 20 remain in a country, add the first previously seen families in ascending family ID order until 20 are available. Feed the original ordered rows for those families and all excluded IDs to the same builder. All 40 filings differed from round one. One US family recurred. Use the revised specification, the same scorer and thresholds.
3. For the influence check, compute `audited_score.task_score` for each frozen completion. Score every positive answer using round two. Preserve the original positions. Use `policy_reward` on those answers, keep all original zeros, and compare Halo's `compute_group_advantages(rewards, "z_norm", 1.0)` for both paths. Count any absolute change above 1e-8. Use `audited_preflight.contrast` for changes of at least 0.25 in the gap between two correct verdicts. The pilot is block three.

The [redacted record](v6-white-circle.json) includes hashes, confusion counts and Wilson intervals. For calibration, each row contains the original, vague, irrelevant and unsupported variants in order. The three bits in each observation indicate vague, irrelevant and unsupported flags. Influence rows contain zero-based prompt and completion indices and the same three bits. Live scores can vary. The saved observations allow an offline recount without a new service request.

## Would partial credit change the comparison?

On December 13 we rescored the same 768 saved training answers on CPU. This exploratory check left the official recipe, policy decisions and model weights unchanged. A correct verdict on a case requiring action needs a matching finding to earn credit under the original rule. We tried giving a valid correct verdict 0.20 points plus 0.80 times the original score. Invalid answers and wrong verdicts still earned zero. Correct clean approvals still earned one.

| Training diagnostic | Original | Partial credit |
|---|---:|---:|
| Answers with positive scores | 101/768 | 282/768 |
| Prompts with different scores among four answers | 62/192 | 144/192 |
| Qualifying comparisons in Brazil, keeping known flags | 3 | 3 to 37 |
| Qualifying comparisons in the US, keeping known flags | 0 | 0 to 25 |

**These ranges show what is possible.** The 181 newly positive answers have no White Circle decisions. If none are flagged, the counts stay at 3 and 0. Even reaching 16 per country would leave two separate checks open. The policies must pass calibration and a blind review must confirm that the preferred answers are better. Giving credit for a correct verdict alone risks rewarding guesses. No model trained on this formula.

### Reproduce the bounds

Use the [frozen training inputs and command](rl-v6-signal.md#reproduce-the-bound) and the [recorded flags](v6-white-circle.json) from the second round. The CPU replay used the pinned Halo 1.3.0 code at private commit `4cc26413ddb6ad802545517f2844df7749734a78`. The raw receipts and answers remain private.

1. Reproduce the original 62 prompts with varied scores and 101 positive answers first. In `fund_terms/results/signal_v6.py`, after scoring a group and before calling `possible`, apply `s["reward"] = 0.2 * int(s["correct"]) + 0.8 * s["reward"]` to each score. Keep the same 0.20 policy penalty and zero floor. Counting any possible flags on cases with findings gives ceilings of 37 BR and 28 US. The original ceilings for those cases were 4 and 6.
2. For the tighter ranges, keep the second-round flags on all 101 originally positive answers at their original positions. Enumerate only the flag choices for the newly positive answers in each group. Subtract the penalty at most once per answer and recompute the normalized advantages with Halo. Count a prompt in the lower bound if every choice passes `audited_preflight.contrast`, and in the upper bound if any choice passes. The bounds include all 192 prompts. No clean approval changed under the recorded flags.

Before another training attempt, compare policy wording on identical training examples. Separately test shorter evidence excerpts with full-document quote checks. Combining vague and off-topic questions may simplify detection, but a single penalty already covers overlapping flags. Confirm any improvement on fresh examples in both languages.

<details>
<summary>Run the offline comparison from the private Halo checkout</summary>

Use the same TRAIN and DATA paths as the original replay. Each line prints the country, positive answers, prompts with varied scores, ceiling on cases with findings under arbitrary flags, lower and upper bounds with recorded flags, and count with no additional flags.

```bash
export PYTHONPATH="$PWD:$PWD/fund_terms/training/rl:$PWD/fund_terms/eval:$PWD/fund_terms/results"
python3 - "$TRAIN" "$DATA/rollouts.jsonl" <<'PYTHON'
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path
from signal_v6 import analyze, contrast, compute_group_advantages
import signal_v6

root = Path(signal_v6.__file__).parent
train, answers = map(Path, sys.argv[1:])
assert analyze(train, answers) == json.loads((root / "signal-v6.json").read_text())
obs = json.loads((root / "v6-white-circle.json").read_text())["influence"]["observations"]
flags = {(p, i): "1" in bits for p, i, bits in obs}
assert len(flags) == 101
original = signal_v6.possible
limits = []
def replay(scores):
    p = len(limits)
    ok = [s["correct"] for s in scores]
    choices = []
    for i, s in enumerate(scores):
        assert ((p, i) in flags) == (s["reward"] > 0)
        s["reward"] = 0.2 * int(ok[i]) + 0.8 * s["reward"]
        choices.append([flags[p, i]] if (p, i) in flags else [False, True] if ok[i] else [False])
    a = [s["reward"] for s in scores]
    control = compute_group_advantages(a, "z_norm", 1.0)
    passed = []
    for mask in product(*choices):
        b = [max(0, x - 0.2 * hit) for x, hit in zip(a, mask)]
        passed.append(bool(contrast(control, compute_group_advantages(b, "z_norm", 1.0), ok)))
    limits.append((all(passed), any(passed), passed[0]))
    return original(scores)

signal_v6.possible = replay
counts = analyze(train, answers)["all"]
pool = signal_v6.load_pool(train, signal_v6.DEFAULT_POOL, 4)
assert len(limits) == len(pool) == 192
for country in ("BR", "US"):
    totals = sum((v for k, v in counts.items() if k.startswith(country)), Counter())
    rows = [r for r, c in zip(limits, pool) if c["country"] == country]
    print(country, totals["positive"], totals["variable"], totals["useful_upper"],
          *map(sum, zip(*rows)))
PYTHON
```

</details>
