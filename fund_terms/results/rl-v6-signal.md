# December 13 · Audited SFT validation and RL decision

**Stop before full RL.** The plan requires 16 distinct prompts per country where the policy could change which correct answer gets more credit by a meaningful amount. Even allowing flags on every kind of answer, Brazil can supply at most 12. This is our research threshold. The competition accepts SFT alone.

## Validation

[Checkpoint 29](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b) got 113 of 300 verdicts right on audited validation at seed 0. Brazil had 54 of 150 correct and the US had 59 of 150. The model approved 47 of 200 cases that needed a rejection or a question. Strict finding F1 was 10.47% pooled across findings and 18.66% averaged over cases. Two responses failed parsing. See the [metrics](validation-v6-sft.json) and [evaluation command](../eval/README.md). V2 used different labels and splits. We kept the 300 out-of-time test cases sealed.

[Check the source quotations and reproduce the confusion table](#checking-the-validation-answers).

## How much could the policy change?

We sampled four answers per training prompt. Arm A scores the task. Arm B can subtract 0.20 once per answer, with a floor of zero. Four answers give 16 ways to apply the penalty. We considered every pattern necessary to decide whether any pattern could pass. For each pattern we used Halo's group normalization and checked for a change of at least 0.25 in the advantage gap between two correct-verdict answers. Even an erroneous flag on a clean approval was allowed in this upper bound.

| Training slice | Prompts | Task scores vary | Possible contrasts | Excluding clean approvals |
|---|---:|---:|---:|---:|
| Brazil | 96 | 25 | ≤12 | ≤4 |
| US | 96 | 37 | ≤20 | ≤6 |
| Pilot subset, Brazil | 24 | 7 | ≤3 | ≤2 |
| Pilot subset, US | 24 | 10 | ≤9 | ≤2 |

Only 26 of 512 answers on cases requiring action earned a positive task score. For Brazilian cases with missing information, 37 of 128 answers had the right verdict but none earned credit. A penalty cannot separate answers already at zero. The [counts](signal-v6.json) measure opportunity only. The original bound used no live judgments. [Subsequent live checks](v6-white-circle.md) measured three qualifying Brazilian prompts and none in the US. Neither RL arm ran.

Block 3 has the longest prompt and combined example. Its longest completion was 909 tokens, below the 1,665 in block 2. A pilot on block 3 alone would leave that completion length untested. The projected $22 for the pair of pilots and $49 for both full runs also exceed the [$60.77 SFT training cap](sft-v6-2026-12-13.json) together.

## Reproduce the bound

Use the private Halo checkout containing `fund_terms/results/signal_v6.py`, with Halo 1.3.0. The collector, scorer and normalization code ran at `14918f07a5b9506c1c8df744dbaae9560f06e971`. The validation checkout was `949742f7641d3b9d72683cf645081bfeb2d6f556`. Set TRAIN to [train.jsonl](https://huggingface.co/datasets/gambitech/fund-terms-review-sft-audited-3486/tree/73f53b42554826c7451a8137bd59b792b331b747) and DATA to the directory containing [the frozen answers and manifest](https://huggingface.co/datasets/mlemes/ft-nemotron-v6-rollouts/tree/dbb461b4055d1a5115bba07b26c2e5fe0caf5cab). The script verifies the rollout hash, model identity, prompt order and four outputs per prompt. Run from the private Halo root.

```bash
export PYTHONPATH="$PWD:$PWD/fund_terms/training/rl:$PWD/fund_terms/eval"
python3 fund_terms/results/signal_v6.py "$TRAIN" "$DATA/rollouts.jsonl" > /tmp/signal-v6.json
diff -u fund_terms/results/signal-v6.json /tmp/signal-v6.json
```

## Collection record

One Brev H100 PCIe 80 GB served validation and collection. The observed balance fell from $23.17 to $21.66 across the session. That difference is provisional. The GPU was released. Both images use the prefix `public.ecr.aws/whitecircle/halo@sha256:`.

- Server, vLLM 0.32.0, digest `d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`.
- Collector and offline replay, Hopper 1.3.0, digest `aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`.

Serve the recorded export at MODEL_DIR. Use a separate shell for collection in `fund_terms/training/rl`, with WORK pointing to an empty directory.

```bash
vllm serve "$MODEL_DIR" --host 127.0.0.1 --port 8000 --served-model-name v6-sft \
  --tensor-parallel-size 1 --max-model-len 262144 --enable-prefix-caching \
  --async-scheduling --mamba-backend flashinfer --mamba-ssm-cache-dtype float16 \
  --reasoning-parser nemotron_v3 --trust-remote-code

python3 audited_rl.py export --train "$TRAIN" --blocks 4 --out "$WORK/prompts.jsonl"
python3 audited_rl.py collect --train "$TRAIN" --blocks 4 --model v6-sft \
  --revision 27560260780bf961b216a5d77dfd0e6d53f9961b --model-dir "$MODEL_DIR" \
  --export-sha256 72d07e7e632d6417d57f4734e4999291b133b0c82cd32e3b04f41a9b2a61715e \
  --prompts "$WORK/prompts.jsonl" --out "$WORK/rollouts.jsonl" \
  --base-url http://127.0.0.1:8000/v1 --concurrency 32 --timeout 600
```

The first four blocks of the [prompt pool](https://huggingface.co/datasets/gambitech/fund-terms-review-rl-audited-384/tree/d92498432bad1536e8bd3b9936d0d47d76e37229) contain 32 prompts per country and verdict. Seeds 42–45, temperature 0.7, top-p 0.95, thinking disabled, 6,128 output tokens. Seed 45 reached the length limit for case `99d3852722dc6d211ac3d5031e03018ef771b4157cc8c6c86f611f9f372c5594-0`. We repeated that entire group with the same settings and verified the other 191 groups were unchanged. All 768 retained answers stopped naturally. Only one of four short same-seed probes reproduced the exact text. Use the frozen answers for exact comparisons.

## Checking the validation answers

For regulatory violations and internal inconsistencies, we checked whether the text to replace appeared in the filing. **103 of 188 defect findings** matched exactly. After normalizing Unicode, case and whitespace, 141 matched. All 132 reference edits matched exactly. Of the remaining 47, four lacked a source span and 43 supplied text we could not locate after normalization. This check measures whether a reviewer could locate the original text. It cannot tell us whether the proposed correction would work.

| Reference verdict | Approved | Rejected | Asked for information | Unparsed |
|---|---:|---:|---:|---:|
| Approve | 35 | 35 | 29 | 1 |
| Reject | 25 | 48 | 26 | 1 |
| Need information | 22 | 48 | 30 | 0 |

The evaluator matched all 282 reference findings when we scored the references against themselves. For every validation prompt, the training template started with the inference template followed by the target answer. Local prompt token counts matched reported server counts. These checks rule out a simple prompt-prefix mismatch on these inputs. They cannot verify that every training gradient or generated answer was correct.

To repeat the checks from the private Halo root, set VALIDATION to the pinned validation JSONL, SCORES to the evaluator's `scores.jsonl` and TOKENIZER to the base tokenizer directory at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. The December 13 [record](validation-v6-sft.json) pins both input hashes. The confusion table records a blank verdict when parsing fails.

```bash
PYTHONPATH=fund_terms/eval python3 - "$VALIDATION" "$SCORES" "$TOKENIZER" <<'PY'
import json, re, sys, unicodedata
from collections import Counter
from fteval.matching import current_span, match_findings
from transformers import AutoTokenizer

def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())

tok = AutoTokenizer.from_pretrained(sys.argv[3], local_files_only=True)
scores = {s['case_id']: s for s in map(json.loads, open(sys.argv[2]))}
confusion, counts = Counter(), Counter()
for row in map(json.loads, open(sys.argv[1])):
    s = scores.pop(row['id'])
    m = row['messages']
    u = m[0]['content']
    _, doc = re.split(r'^\[DOCUMENTO?\]$', u, flags=re.M)
    gold = json.loads(m[1]['content'])
    assert gold['findings'] == s['gold_findings'] and gold['overall'] == s['gold_overall']
    prefix = tok.apply_chat_template(m[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert tok.apply_chat_template(m, tokenize=False).startswith(prefix + m[1]['content'])
    assert len(tok(prefix, add_special_tokens=False)['input_ids']) == s['usage']['prompt_tokens']
    confusion[s['gold_overall'], s['overall']] += 1
    refs = gold['findings']
    counts['references'] += len(refs)
    counts['self_matches'] += len(match_findings(refs, refs, u)['strict'])
    for side in ('gold', 'pred'):
        for finding in s[side + '_findings']:
            if finding['type'] in ('regulatory_violation', 'internal_inconsistency'):
                text = current_span(finding) or ''
                counts[side + '_missing'] += int(not text)
                counts[side] += 1
                counts[side + '_exact'] += int(bool(text) and text in doc)
                counts[side + '_normalized'] += int(bool(norm(text)) and norm(text) in norm(doc))
assert not scores and sum(confusion.values()) == 300
print(confusion, counts)
PY
```
