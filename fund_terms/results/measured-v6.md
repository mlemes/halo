# Measured White Circle training sample

[Public paired dataset](https://huggingface.co/datasets/gambitech/ft-nemotron-v6-measured-rl-public/tree/8ccd14050e9c23e176ddc813403f5bfaf7685d70) · Public generation `e4073dce280ce56b518c` · Recorded generation `465395d295ea2088cb12` · [Launch pin](../training/rl/config/targeted_release.json)

White Circle changed the relative advantage of distinct answers with the correct verdict on **45 of 96 training cases** (46.9%). Brazil had 26 and the US had 19. Both passed the minimum of 16. [Both training runs completed](rl-v6-runs.md).

| Training cases | Brazil | US | Total |
|---|---:|---:|---:|
| Screened | 112 | 560 | 672 |
| Qualified before balancing | 43 | 36 | 79 |
| Selected | 48 | 48 | 96 |
| Selected with a qualifying change | 26 | 19 | 45 |
| Of those, missing information | 10 | 3 | 13 |
| Of those, defects | 16 | 16 | 32 |

Each country has 16 approvals, 16 cases with missing information and 16 with defects. All 768 answer positions and their order match across the arms. White Circle flagged 157 answers. Of these, 88 lost credit. 50 groups had at least one changed advantage. Only the stricter comparison above counts toward the minimum.

These counts describe a deliberately selected training sample. Model quality still needs an independent evaluation.

We verified 5,816 distinct White Circle packets across the screen. The final groups use 930 packets. The new generation job used one Brev H100 PCIe for 40 minutes and 29 seconds from request through release. At $3.96 per hour that is an estimated $2.67. The estimate includes the interrupted collection and recovery. Brev showed a $3.30 balance decrease from $15.55 to $12.25 across the window. That change may include earlier usage. This screening job ran no optimizer steps.

## How we selected the training cases

The [first 96 cases](targeted-v6.md) exposed a problem. White Circle flagged 87 answers and every one had already scored zero. With a floor of zero there was nothing to deduct. We tested a new task score on these same 768 answers. It gave us 14 qualifying Brazilian cases and one US case. We kept the requirement of at least 16 in each country.

The expanded search used only [SFT training rows](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486-public/tree/d24873421f6d22138022c5457c70f8746075cdf3). We excluded all 384 original pool IDs and 80 policy calibration IDs before adding cases. Repeated training IDs count once. The extra sample contains 64 Brazilian and 512 US cases. Each country contributes equal numbers of cases with missing information and cases with defects. The larger US search addresses the lower observed US rate. Correct approvals all have an empty findings list, so they cannot provide two different correct answers.

We limited additional prompts to 245,000 characters in Brazil and 100,000 in the US before inserting passage numbers. In each country and verdict we sorted the SHA-256 hashes of `v6-screen-1:` followed by the case ID. One US defect case hit the answer limit on seed 42. We excluded the entire group before scoring and used the next US defect case in hash order at zero-based position 176. We originally requested 768 new groups. A second answer hit the length limit on seed 49 at position 641. The job released its GPU before producing a final manifest. We used all nine complete 64-case batches saved locally, in their original order, and rebuilt the manifest from those 576 groups. We checked every answer against its case, seed, model, finish reason and token counts. All 576 new prompts fit the 92,160-token limit. The [SFT model](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b) generated eight answers per prompt using seeds 42 through 49. Every selected case keeps all eight answers.

| Step | Arm A | Arm B |
|---|---|---|
| Invalid answer or incorrect verdict | 0 | 0 |
| Valid, correct verdict | 0.20 plus 0.80 times the existing findings score | Same starting score |
| Correct approval without findings | 1 | Same starting score |
| Unhelpful question or contradicted claim | No deduction | Deduct 0.20 once, with a floor of zero |

We kept the [evidence and policy checks](targeted-v6.md). Within each group we computed Halo's normalized advantages for A and B. A case qualifies if two different parsed answers have the correct verdict, one receives a deduction, and the gap shifts by at least 0.25 in favor of the other. Differences in JSON whitespace do not count. A correct verdict can still have an inaccurate explanation.

We select 16 cases per country and verdict. We take qualifying cases first, then other cases with changed advantages, then fill any remaining positions. Ties use the original deterministic case hash. Neither arm sees the hidden references. This selection enriches the training data for policy effects. It cannot estimate how common the behavior is or show that training improves quality. Evaluate on the independently selected, out-of-time split.

## Reproduce the screen

For the public training replay, use [the verified arm files and retraining command](../REPRODUCE.md). One source prompt contains masked identifiers. The historical commands below require the original inputs because the saved policy requests and sampler bind to the original text. Recomputing them against the public copy will fail those checks.

Use Halo 1.3.0 with the [server settings and container digests](visible-v6.md#reproduction). Set `TRAIN` to the pinned training JSONL, `MODEL` to the verified V6 model directory, `DATA` to the private dataset snapshot and `OUT` to an empty directory. Run from the private Halo repository root. Offline replay uses saved model answers and actual Halo White Circle receipts. It needs only the five verified model and tokenizer configuration files from the checkpoint.

```bash
RL="$PWD/fund_terms/training/rl"
export PYTHONPATH="$PWD:$RL:$PWD/fund_terms/eval:$PWD/fund_terms/results"
(cd "$DATA" && sha256sum -c SHA256SUMS)
mkdir -p "$OUT/cache"
python3 - "$DATA/receipts.jsonl" "$OUT/cache" <<'PY'
import json, pathlib, re, sys
for line in pathlib.Path(sys.argv[1]).read_text().splitlines():
    key = json.loads(line)["key"]
    assert re.fullmatch("[a-f0-9]{64}", key)
    with (pathlib.Path(sys.argv[2]) / (key + ".json")).open("x") as stream:
        stream.write(line + "\n")
PY
python3 "$RL/measured_screen.py" --train "$TRAIN" --model-dir "$MODEL" \
  --base "$DATA/base.jsonl" --extra "$DATA/extra.jsonl" --deployment "$DATA/deployment.json" \
  --cache "$OUT/cache" --out "$OUT/paired"
GEN=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["generation"])' "$DATA/pin.json")
for f in arm_a.jsonl arm_b.jsonl report.json; do
  cmp "$DATA/$f" "$OUT/paired/generations/$GEN/$f" || exit 1
done
```

For a fresh collection, run `python3 "$RL/measured_screen.py" --collect --train "$TRAIN" --model-dir "$MODEL" --out "$OUT/extra.jsonl"` against the loopback V6 server. This step requires the full model. The `--live` option on the screen fills missing policy receipts using the isolated, active deployment. It does not publish a pair. New model generations or live decisions may differ from the frozen inputs.
