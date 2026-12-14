# V6 validation after reinforcement learning

**Both RL models approved more clean filings and more filings that needed action.** Compared with SFT on 300 cases, A gained four correct verdicts and made 21 more false approvals. B, trained with White Circle, gained nine correct verdicts and made 27 more false approvals. A and B each made 12 more false approvals in Brazil. In the US the increases were nine for A and 15 for B.

The overall finding score rose because the RL models more often returned an empty list on clean cases. On cases with issues, each matched 28 findings, down from 32 for SFT.

**Keep SFT as the reference.** On 100 required rejections, A approved 34 and B approved 36, up from 25 for SFT. Both exceeded the proposed one-point tolerance. Matching a missing fact automatically cannot establish whether a question would resolve it. That still needs independent, blinded review. The [strict out-of-time comparison](strict-oot-v6.md) uses the four fixed checkpoints.

## Same 300 cases, one answer per model

| Validation measure | Base | SFT | A | B with White Circle |
|---|---:|---:|---:|---:|
| Correct verdicts out of 300 | 81 | 113 | 117 | 122 |
| Verdict accuracy | 27.00% | 37.67% | 39.00% | 40.67% |
| Verdict macro F1 | 15.70% | 37.48% | 39.09% | 40.21% |
| Strict finding F1 per case, primary | 3.18% | 18.66% | 21.66% | 22.68% |
| Strict F1 on 200 cases with findings | 4.77% | 10.48% | 9.48% | 9.53% |
| Strict F1 pooled across findings | 2.92% | 10.47% | 10.16% | 10.00% |
| Strict matches out of 282 | 28 | 32 | 28 | 28 |
| Proposed findings | 1637 | 329 | 269 | 278 |
| False approvals out of 200 | 0 | 47 | 68 | 74 |
| Approvals on 100 required rejections | 0 | 25 | 34 | 36 |
| Rejections on 100 clean cases | 82 | 35 | 26 | 26 |
| Correct approvals out of 100 | 0 | 35 | 46 | 49 |
| Correct rejections out of 100 | 81 | 48 | 40 | 44 |
| Correct requests for information out of 100 | 0 | 30 | 31 | 29 |
| Matched regulatory violations | 20/66 | 6/66 | 5/66 | 5/66 |
| Matched internal inconsistencies | 8/66 | 12/66 | 11/66 | 10/66 |
| Matched missing facts | 0/150 | 14/150 | 12/150 | 13/150 |
| Parsed out of 300 | 245 | 298 | 295 | 300 |
| Answers at token limit | 40 | 0 | 1 | 0 |

The primary score gives full credit when a parsed answer and the reference both have no findings. The 200-case row isolates cases where the model must identify at least one issue. False approvals include both required rejections and requests for more information. The next row counts the required rejections alone. Unparsed answers stay in the denominator.

## Country breakdown

Each country has 50 cases per verdict.

| Measure | Base | SFT | A | B with White Circle |
|---|---:|---:|---:|---:|
| BR verdict accuracy | 22.67% | 36.00% | 37.33% | 39.33% |
| BR strict F1 per case | 0.35% | 16.42% | 19.04% | 19.78% |
| BR false approvals out of 100 | 0 | 22 | 34 | 34 |
| US verdict accuracy | 31.33% | 39.33% | 40.67% | 42.00% |
| US strict F1 per case | 6.00% | 20.89% | 24.27% | 25.59% |
| US false approvals out of 100 | 0 | 25 | 34 | 40 |

## Paired differences

Values are percentage points with 95% intervals. We sampled 21 fund families with replacement 1,000 times using seed 1234. All models and cases in each family stayed together. With one generation seed, the intervals do not capture variation across runs.

| Comparison | Strict finding F1 per case | Verdict accuracy |
|---|---:|---:|
| A minus SFT | +3.00 (+0.75 to +5.08) | +1.33 (-1.02 to +3.81) |
| B minus SFT | +4.03 (+1.59 to +6.37) | +3.00 (+0.51 to +5.49) |

## One-sided tests

For each of the three comparison metrics, the null is that the model’s score is less than or equal to its reference’s. The alternative is a higher score. **A small p-value for false approvals means more errors.** Counts and rates have the same p-value because the denominators are fixed. SFT uses Base as its reference. Both RL arms use SFT.

We paired answers by case and seed. We swapped model labels for whole fund families, keeping all cases and seeds together. We counted all 2^21 swap patterns, including ties. The test is exact at the equality boundary under independent families and exchangeable paired outcomes within each family. A difference in the means alone does not guarantee exchangeability. We chose these tests after seeing results, so treat them as exploratory.

The table gives raw p-values followed by Holm-adjusted values in parentheses. The adjustment covers the nine comparisons in this table. A value below 0.05 indicates evidence of an increase under the stated assumptions.

| Comparison | Verdict accuracy | Strict F1 per case | False approvals |
|---|---:|---:|---:|
| SFT vs Base | 0.0134 (0.0537) | 3.81e-06 (3.43e-05) | 6.1e-05 (0.000488) |
| A vs SFT | 0.2539 (0.2539) | 0.0164 (0.0537) | 0.000244 (0.0017) |
| B vs SFT | 0.0371 (0.0742) | 0.0051 (0.0256) | 0.000244 (0.0017) |

## Reproduction

We evaluated the two final checkpoints from the [paired GRPO runs](https://github.com/mlemes/halo-private/blob/f4e5ff3ae38ef499157e1e4202659673ae4960ae/fund_terms/results/rl-v6-runs.md) on December 13, 2026. Both used the same Brev H100 PCIe with 80 GB, Halo 1.3.0 and vLLM 0.32.0. All 19 files per checkpoint matched the respective private Hub snapshot. The [aggregate record](validation-v6-rl.json) includes the image digest, revisions, per-run hashes, settings, country results and paired comparisons.

The [Base and SFT results](validation-v6-vs-base.md) came from their original saved answers. We checked that evaluator code, serving flags, case IDs, reference labels, prompt token counts, dataset hash and sampling settings matched. Each run used the [audited validation split](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747) with thinking disabled, temperature 0.6, top-p 0.95 and a 16,384-token output limit. All four runs returned 300 answers without request errors. Batch order can affect sampling.

From `fund_terms/eval` in private Halo at `f4e5ff3ae38ef499157e1e4202659673ae4960ae`, run the following with access to the pinned files. The commands use the evaluator’s local server and shared output directory. We used separately forwarded servers with aliases `v6-a` and `v6-b` and combined their validated outputs for scoring.

```bash
dataset=hf://datasets/gambitech/fund-terms-review-sft-audited-3486@73f53b42554826c7451a8137bd59b792b331b747/validation.jsonl
python3 -m fteval reproduce --name v6-a --model mlemes/ft-nemotron-rl-v6-a \
  --revision 31ab574ce1da223181bf1359fd5236cde29191cd \
  --dataset "$dataset" --finding-schema audited_v1 --cases all \
  --seeds 0 --concurrency 32 --out /tmp/ft-validation-v6-rl
python3 -m fteval reproduce --name v6-b --model gambitech/ft-nemotron-rl-v6-b \
  --revision 5fe33dea4e156645770933c875bbdc390f5dbcfe \
  --dataset "$dataset" --finding-schema audited_v1 --cases all \
  --seeds 0 --concurrency 32 --out /tmp/ft-validation-v6-rl
```

For all four columns, also run the [Base and SFT commands](validation-v6-vs-base.md#how-to-rerun-the-comparison) with the same output directory. To reproduce the paired comparisons without regenerating answers, select each reference model in a temporary copy of the scoring inputs.

```python
from pathlib import Path
import json, shutil, tempfile
from fteval.__main__ import summarize

run = Path("/tmp/ft-validation-v6-rl")
for reference in ("base", "v6-sft", "v6-a"):
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for name in ("predictions.jsonl", "scores.jsonl"):
            shutil.copyfile(run / name, work / name)
        manifest = json.loads((run / "manifest.json").read_text())
        manifest["config"]["baseline"] = reference
        (work / "manifest.json").write_text(json.dumps(manifest))
        summarize(work)
        print(reference, json.loads((work / "report.json").read_text())["comparisons"])
```

## Exact calculation

Run this after the paired scoring step from the same directory. For OOT set `run` to `Path("/tmp/ft-strict-oot-v6")`. The evaluator stores separate score rows for each seed. Removing zero differences halves the number of equivalent swaps per zero and preserves the exact probability.

```python
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction
from math import lcm

def tail(differences):
    # Swapping any subset of families subtracts twice its sum.
    # A swap is at least as favorable as observed if the subset sums to <= 0.
    unit = lcm(*(x.denominator for x in differences))
    values = [int(x * unit) for x in differences if x]
    def sums(part):
        out = [0]
        for x in part:
            out += [s + x for s in out]
        return out
    middle = len(values) // 2
    left, right = sums(values[:middle]), sorted(sums(values[middle:]))
    return sum(bisect_right(right, -s) for s in left) / (1 << len(values))

def measures(r):
    n = r["gold"] + r["pred"]
    f1 = Fraction(2 * r["matched_strict"], n) if n else Fraction(1)
    return (int(r["overall"] == r["gold_overall"]), f1 if r["parsed"] else 0,
            int(r["overall"] == "approvable" and r["gold_overall"] != "approvable"))

def paired(model, reference, family, seeds):
    totals = defaultdict(lambda: [0, 0, 0])
    for case, group in family.items():
        for seed in seeds:
            x, y = measures(model[case, seed]), measures(reference[case, seed])
            for j in range(3):
                totals[group][j] += x[j] - y[j]
    return [tail(list(col)) for col in zip(*totals.values())]

import json
from pathlib import Path
from fteval.__main__ import current_scores

run = Path("/tmp/ft-validation-v6-rl")
manifest = json.loads((run / "manifest.json").read_text())
seeds = manifest["identity"]["seeds"]
with open(manifest["config"]["dataset"]) as source:
    family = {r["id"]: r["fund_family_id"] for r in map(json.loads, source)}
rows = current_scores(run, family, seeds)
assert len(rows) == 4 * 300 * len(seeds)
assert all(not row["error"] for row in rows.values())
models = defaultdict(dict)
for (name, case, seed), row in rows.items():
    models[name][case, seed] = row
for subset in [seeds] + [[s] for s in seeds]:
    tests = []
    for model, reference in [("v6-sft", "base"), ("v6-a", "v6-sft"), ("v6-b", "v6-sft")]:
        values = paired(models[model], models[reference], family, subset)
        print(subset, model, reference, values)
        tests.extend(values)
    if subset == seeds:
        adjusted = [0] * len(tests)
        previous = 0
        for i, (p, j) in enumerate(sorted((p, j) for j, p in enumerate(tests))):
            previous = adjusted[j] = min(1, max(previous, (len(tests) - i) * p))
        print("Holm", adjusted)
```
