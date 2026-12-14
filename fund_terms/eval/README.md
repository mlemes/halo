# fteval: Fund Terms Review evaluation

`fteval` evaluates one or more versions of the Fund Terms Review model on the case dataset and writes a full report: the score card, results per slice, paired comparisons against a baseline and the results of each partner service. A version is any entry in `models.yaml`. It can be the base checkpoint, a LoRA adapter, a merged checkpoint or a hosted model.

The partner services follow the [candidate plan](../../competition/SUBMISSION.md):

| Partner | Role in the evaluation |
|---|---|
| Modal | Optional: serves a model version with vLLM's OpenAI-compatible server (`fteval/modal_app.py`) |
| OpenRouter + Baseten | LLM judge for edit and question acceptability (score card rows T8 and T9): DeepSeek V4.1 Flash through OpenRouter, routed only to Baseten so the Baseten key added under OpenRouter BYOK pays from Baseten Model API credits |
| White Circle | Policy scoring of each answer through `whitehalo run score-offline-grpo` (score card row G3) |

The metric definitions and score card are specified in [SPEC.md](SPEC.md).

## Paired Brev evaluation

This section is archival history; the current rerun is [V6](#reproduce-the-v6-evaluation). V1 and V2 used the legacy `conflict` schema, and the V2 adapter `gambitech/ft-nemotron-sft-v2` at revision `c6cc4ff219bfa910c69b5f3478759f41f63679c9` and its merged export have been deleted from the Hub, so its commands can no longer run. The saved V1/V2 report is `fund_terms/results/eval-v1-v2-report-v2metrics.json`.

When related filings are resampled together, the paired 95% bootstrap interval for the mean per-case strict F1 gain is **11.18 to 14.60 percentage points** across 234 fund families. The point estimate is 12.72 points. The case-level interval below resamples individual cases. Neither interval estimates uncertainty for pooled micro-F1.

On December 8, 2026, V1 and SFT V2 completed the same 1,483 cases at seeds 0, 1 and 2. Each cell shows V1 → V2, averaged over seeds. Caps count responses that reached the 16,384-token output limit.

| Cases | Responses per model | Verdict accuracy | Strict precision | Strict recall | Strict F1 | Caps |
|---|---:|---:|---:|---:|---:|---:|
| Brazil | 2,481 | 52.08% → 81.14% | 0.58% → 14.89% | 0.66% → 8.77% | 0.62% → 11.04% | 683 → 1 |
| U.S. | 1,968 | 75.10% → 89.13% | 7.76% → 28.48% | 11.81% → 18.20% | 9.36% → 22.21% | 70 → 0 |
| All | 4,449 | 62.26% → 84.67% | 3.59% → 19.90% | 4.56% → 12.08% | 4.02% → 15.03% | 753 → 1 |

The bootstrap resampled cases after averaging over their seeds. V2 gained 22.41 percentage points in verdict accuracy (95% CI +20.61 to +24.16), 12.72 points in per-case strict F1 (+11.84 to +13.61) and 9.45 points in per-case strict recall (+8.48 to +10.39). The offline replay reproduced all 8,898 scores. External judges, White Circle and retention were disabled.

| One Brev H100 PCIe 80 GB per run | Hourly rate | Scoring time and estimated inference cost | Full allocation time and estimated cost |
|---|---:|---:|---:|
| V1 · Scaleway | $3.96 | 6 h 58 min · $27.59 | 7 h 10 min · $28.40 |
| V2 · Massed Compute | $3.756 | 1 h 02 min · $3.86 | 1 h 33 min · $5.85 |

Both GPUs were released. Estimates use unrounded elapsed time at each provider’s rate. The full allocation includes setup. The inferred cost of scoring the frozen workload fell by 86.0%.

Both runs used vLLM 0.32.0 in `public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db` with concurrency 32 and thinking off. Both checkpoints rendered all 1,483 prompts identically. The full-size run used the pinned merged V2 checkpoint, which is archival and no longer downloadable. When using a prestarted server, pass `--base-url` and the alias vLLM serves (`--served-model sft-v2` in the recorded run).

### Finding and approval examples in the write-up

The historical case IDs below use unique prefixes from `subsets/test-stratified-v1.txt`. Pair the final successful answers by case ID and seed in the original V1 and V2 evaluation. Use `fteval`'s last row per model, case and seed. The base run retried 896 failed requests. All 8,898 final answers have no outstanding request errors.

For each country, order by seed and then full case ID. Show the first single-defect case where the base had no strict match, V2 correctly rejected the draft with exactly one strict match and the proposed source span exactly matched the reference. Also show the first single-finding information gap approved by V2. We chose the criteria after scoring. These examples describe the saved answers and may change on regeneration.

| Country | Case prefix | Seed | What happened |
|---|---|---:|---|
| BR | `ef5a5ceb` | 0 | Correct source span, different investor class in the proposed repair. |
| US | `ef5e1949` | 1 | Source span and proposed replacement both matched. |
| BR | `de499c7d` | 0 | V2 approved despite a missing formation document. |
| US | `2ebb2613` | 0 | V2 approved despite a missing appendix. |

Count a false alarm when a clean case receives a rejection or information request. Keep unreadable verdicts separate. In the 111 clean case and seed pairs, V2 raised 18 alarms on 18 Brazilian responses and 60 on 93 US responses. Of the other 33 responses, 32 approved and one was unreadable. For adverse cases V2 approved 12 of 2,463 Brazilian and 42 of 1,875 US responses. See the paired report under `fund_terms/results/eval-v1-v2-report-v2metrics.json` in the private Halo checkout.

## Install

Use Python 3.11 or newer with `PyYAML` and `httpx`. Install `modal` only on the machine that deploys. Run these commands from the directory containing this README.

```sh
python3 -m pip install -e .
python3 fixtures/make_fixtures.py /mnt/hdd1/fund-casegen/dataset/test.jsonl   # local fixtures, not in git
```

## Reproduce the V6 evaluation

[Judge interface and external server launch](../REPRODUCE.md#judge-rerun). Select the pinned checkpoint with one argument. Use the matching model alias when supplying a server.

On a machine with one Hopper or Blackwell GPU, inside the public Halo vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`, which has vLLM, PyYAML, httpx and huggingface_hub). Both calls use the pinned 300-case strict test release, seeds 0, 1 and 2, and the same output directory so the report pairs them. The [complete list](../results/strict-oot-v6.md#reproduction) adds SFT and A.

```sh
cd fund_terms/eval
python3 -m fteval reproduce --checkpoint base \
  --dataset hf://datasets/gambitech/fund-terms-review-strict-oot-audited-300@0a9ba98102d1c0938f2b56d72dae6a5c09f7688d/test.jsonl \
  --finding-schema audited_v1 --cases all --seeds 0,1,2 --concurrency 32 --out /tmp/ft-v6-strict
python3 -m fteval reproduce --checkpoint v6-b \
  --dataset hf://datasets/gambitech/fund-terms-review-strict-oot-audited-300@0a9ba98102d1c0938f2b56d72dae6a5c09f7688d/test.jsonl \
  --finding-schema audited_v1 --cases all --seeds 0,1,2 --concurrency 32 --out /tmp/ft-v6-strict
```

Each call:

1. downloads the dataset from the Hub at a pinned revision (a local `--dataset` is used as-is); with `--cases` pointing at a case-ID file it also checks the dataset SHA-256 against that file's header, while `--cases all` skips that check;
2. downloads the adapter, if any;
3. starts `vllm serve` with the model card's recipe (pinned base revision, 262,144-token context, `nemotron_v3` reasoning parser, prefix caching, LoRA when an adapter is given);
4. runs every case in the dataset at the requested seeds (default 0, 1 and 2; temperature 0.6, top-p 0.95, up to 16,384 answer tokens);
5. writes `report.md` and `report.json`, then stops the server.

The second call reuses the base answers already in `/tmp/ft-v6-strict`, so the report shows both versions and their paired comparison. Useful options: `--seeds`, `--cases all` (every case in `--dataset`), `--dataset` (local path or `hf://datasets/REPO@REVISION/PATH`), `--extra-vllm-args '--tensor-parallel-size 2'`, `--base-url` (score an already running server), `--server-cmd` (replace the vLLM command; `{port}` is substituted) and `--dry-run`.

Tested locally on 2026-12-06 with `--server-cmd` running Nemotron 3 Nano 4B on llama.cpp (RTX 3070): Hub download and SHA check, server start and stop, 2 cases × 2 seeds, then a second version merged into the same run with its paired comparison. Inside the Halo vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`, pulled 2026-12-06): Python 3.12, vLLM 0.32.0, PyYAML, httpx and huggingface_hub are present, all 60 tests pass, and every vLLM flag `reproduce` passes is defined in that vLLM version (checked in its source, since this machine has no container GPU access). Both full-size Lightning checkpoints subsequently completed the V1/V2 paired run on Brev H100s (archival).

**On Hugging Face Jobs:** `hfjobs/run_eval_job.py` uploads the code and case lists and runs the same `fteval reproduce` in one GPU job on the Halo vLLM image (`--both` scores base and adapter in one job). `--finding-schema audited_v1` requires a pinned `hf://datasets/REPO@40hex/PATH` dataset and `--cases all` there. See the docstring.

## Fresh items

`--finding-schema audited_v1` accepts only `regulatory_violation`, `internal_inconsistency` and `insufficient_information`. It rejects the legacy `conflict` type, so convert the case-generation labels before scoring. The frozen conversion is [split_findings.py](../dataset/audited/split_findings.py) with [three-types-prompts.json](../dataset/audited/three-types-prompts.json): a conflict with provision IDs becomes `regulatory_violation`, one without becomes `internal_inconsistency`, and the prompt prefix is replaced. The [audited release procedure](../dataset/audited/README.md) applies the same conversion to the released rows.

Use `fund_terms/dataset/casegen-pipeline` for new cases. The staged snapshot already contains 2,000 Markdown rows, filing metadata and twelve rule inputs. The [manifest](../../competition/submission.yaml) also accepts a ready-to-score audited file via EVAL_DATA.

Follow the [source staging steps](../dataset/DATASET_PLAN.md#original-case-generation-inputs) to set SOURCE on a disposable copy. Check the original metadata before appending new filings. Each new item needs a distinct source hash, a fund ID and a filing date. Add the hashes to `new_filings.txt`, one per line. Use an empty output directory for each attempt. From the pipeline directory:

```bash
cd fund_terms/dataset/casegen-pipeline
set -eu
export CASEGEN_INPUTS="$SOURCE/casegen"
export CASEGEN_OUT="$(mktemp -d)"
pins="$PWD/rule-inputs.sha256"
(cd "$CASEGEN_INPUTS" && sha256sum -c "$pins")
# Append new filings and their metadata to the staged copy here.
python3 -m casegen.rules
python3 -m casegen.splits
python3 -m casegen.fresh --historical historical-sources.txt --only new_filings.txt
python3 -m casegen.run_generation --split test_oot --only new_filings.txt --dry-run
```

`casegen.splits` merges families and drafting templates over the combined input, and `casegen.fresh` refuses a fresh source that shares a `family_id` or `template_group` with `historical-sources.txt`. Keep every fresh source in `test_oot`; `--assembled` also requires each case's `fund_family_id` to match its split row.

The dry run stages requests without sending them. For authorized generation, rerun the last command without `--dry-run` using the generator credentials. A rejected or missing source stops the comparison.

```bash
python3 -m casegen.validate
python3 -m casegen.assemble
python3 -m casegen.fresh --historical historical-sources.txt --only new_filings.txt --assembled
```

Pair each draft with its original filing before scoring. The same label builder used for the audited test removes inherited findings and treats unchanged filings as compliant references. This checks introduced defects. It does not establish formal approval. Use new, independently screened filings, review the resulting labels and freeze the file before scoring Base and B. This fresh sample has no fixed quotas or extra rewrites.

```bash
cd ../audited
python3 - "$CASEGEN_OUT/dataset/test.jsonl" "$CASEGEN_OUT/dataset/test-audited.jsonl" <<'PY'
import json, sys
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from build_reference_test import candidates

prompts = json.loads(Path("three-types-prompts.json").read_text(encoding="utf-8"))
with open(sys.argv[1], encoding="utf-8") as source, open(sys.argv[2], "w", encoding="utf-8") as destination:
    rows = (json.loads(line) for line in source)
    seen = set()
    for sha, group in groupby(rows, itemgetter("source_sha256")):
        if sha in seen:
            raise ValueError("group versions of each filing together")
        seen.add(sha)
        versions = {}
        for row in group:
            if row["slice"] not in ("standard", "combination"):
                continue
            if row["version"] in versions:
                raise ValueError("duplicate version")
            versions[row["version"]] = row
        if 0 not in versions:
            raise ValueError("missing original filing")
        for case in candidates(versions, {}, prompts, versions=sorted(versions)):
            print(json.dumps(case, ensure_ascii=False), file=destination)
PY
cd ../../eval
FRESH="$CASEGEN_OUT/dataset/test-audited.jsonl"
python3 -m fteval reproduce --checkpoint base \
  --dataset "$FRESH" --finding-schema audited_v1 --cases all --seeds 0,1,2 --concurrency 32 --out /tmp/ft-fresh-base
python3 -m fteval reproduce --checkpoint v6-b \
  --dataset "$FRESH" --finding-schema audited_v1 --cases all --seeds 0,1,2 --concurrency 32 --out /tmp/ft-fresh-v6-b
```

Each `--out` above is a separate run, so each report covers one model. To get the paired comparison, run the second call into the first call's `--out` instead; the evaluator adds the model and withholds no comparison when both sides cover the same cases and seeds. Sampling can vary with batch order even at the same seed.

The offline rehearsal rebuilt eight rulesets, split the original source inventory plus one synthetic US filing and emitted a single generation request without calling a model. It provides no fresh accuracy estimate.

## Audited three-type evaluation

The historical case-generation output uses `conflict`. The audited three-type releases use `regulatory_violation`, `internal_inconsistency` and `insufficient_information`; `--finding-schema audited_v1` accepts only those three and rejects `conflict`. Use `--finding-schema audited_v1 --cases all` with an explicit non-legacy `--dataset`. Both launchers support a pinned full model. Use the release below only after validation has selected the checkpoints. The example prints the command without fetching test labels or starting inference.

```bash
python3 -m fteval reproduce --name base --finding-schema audited_v1 --cases all \
  --dataset hf://datasets/gambitech/fund-terms-review-strict-oot-audited-300@0a9ba98102d1c0938f2b56d72dae6a5c09f7688d/test.jsonl \
  --seeds 0,1,2 --out /tmp/ft-v6-test --dry-run
```

For validation, use `hf://datasets/gambitech/fund-terms-review-sft-audited-3486-public@d24873421f6d22138022c5457c70f8746075cdf3/validation.jsonl`, seed 0 and a separate output directory. T1 and T2 show per-case F1 and recall, matching the paired test. The pooled metrics remain in the slice tables.

## 1. Add a model version

Copy `configs/models.example.yaml` to `models.yaml` and add one entry per version. Pin `revision` and `adapter_revision` to commits, never to branches: the manifest records them as provenance.

```yaml
models:
  sft-v2:
    backend: openai
    base_url: https://<modal-workspace>--fteval-serve-sft-v2-serve.modal.run/v1
    api_key_env: FTEVAL_API_KEY
    served_model: nemotron-sft-v2
    hf_repo: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
    revision: a9904d24bcc1d289a1950fa9d2b978c47cf903b9
    adapter_repo: <hf-user>/<adapter>
    adapter_revision: <commit-sha>
```

## 2. Serve it on Modal

```sh
export FTEVAL_API_KEY=$(openssl rand -hex 24)   # the endpoint is public; vLLM requires this key
python3 -m fteval serve --models-file models.yaml --model sft-v2
# prints: FTEVAL_MODEL=... FTEVAL_REVISION=... modal deploy fteval/modal_app.py
```

Run the printed command, then paste the URL that `modal deploy` prints into `base_url`. Each version is deployed as its own app (`fteval-serve-<name>`), so versions can run side by side. The server follows the model card's validated single-H100 vLLM recipe on Halo 1.3.0's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`): reasoning parser `nemotron_v3`, prefix caching for the shared rules text and a 262,144-token context (the longest prompt is about 148k tokens). An idle container stops after 5 minutes (`scaledown_window=300`), and at most one container runs (`max_containers=1`).

**Cost:** deploying and evaluating uses paid GPU time. The pinned full test split has 4,697 cases. The official subset has 1,483, and each seed sends every selected case once. Measure throughput on a `limit: 20` run before a full run.

## 3. Run and report

```sh
cp configs/eval.example.yaml configs/eval.yaml   # set dataset, seeds, baseline, partner stages; keep it in configs/: its case_ids path is relative to the file
python3 -m fteval run --config configs/eval.yaml --models-file models.yaml --models base,sft-v2 --out runs/2026-12-07-sft-v2
python3 -m fteval report runs/2026-12-07-sft-v2      # rebuild offline, byte-identical
```

`run` sends requests concurrently (`concurrency`) and appends each answer to `predictions.jsonl` as soon as it arrives. It is resumable under a strict rule: an `--out` directory binds to one run identity (the bound config, the selected cases with a digest of each prompt, gold, country, slice and version label in order, the seeds, each judge's model, provider and base URL, and per model its effective settings, which include `hf_repo`, `revision`, `adapter_repo`, `adapter_revision`, the thinking mode and the sampling parameters (`sampling.seed` is ignored: the request seed is the case seed), plus a content hash of a local adapter's config and weight files, of a local full-model export's config, weight and tokenizer files (`hf_repo` a directory), of a mock predictions file, and of the chat template, and the extra vLLM args, that `reproduce --extra-vllm-args` records). Running into the directory again recomputes it: a difference (another `--cases`/`limit`/filter, other seeds, an edited case, another judge, a replaced local adapter or model export, other extra vLLM args or chat template content, other settings for a model already in the run) makes `run` and `reproduce` exit 2 before writing anything, and you start a new `--out`. Nothing is regenerated or repaired. To compare a new version, rerun into the same directory with the new version added to `--models` (or the second `reproduce` call): a model not yet in the run is added, and its provenance enters `manifest.json` once its rows are complete; a model already in the run with the same identity only fills its missing rows, and a failed request is sent again. Every score row records `prediction_sha256`, and the report uses only rows that match the saved prediction. A model missing any `(case, seed)` row has no metrics (`complete: false`, `missing_rows`), and a comparison is withheld (`withheld`) unless both sides are complete over the same cases and seeds. The comparison partner is the baseline recorded in the run; the models file is not read at report time. `concurrency`, `whitecircle` and `retention` may change between calls. The report publishes a judge mean only when every pair in that judge's capped sample has a verdict without an error. The sample consists of the first `max_cases` matched pairs per model. A saved White Circle result carries the digest of the answers it scored and of the policy (command and the files it names); the report withholds it when either differs from the run's current ones, and withholds its mean when `whitecircle_scored` is below 1.

Outputs in the run directory:

| File | Content |
|---|---|
| `report.md` | Run metadata, score card (T1–T10, G1–G4, R1–R6) with one status per model, slice tables, paired comparisons, partner-stage status |
| `report.json` | The same, machine-readable |
| `manifest.json` | Config and its SHA-256, the run identity and each model's identity, dataset SHA-256, git commit, model provenance (once a model's rows are complete), hardware (`FTEVAL_HARDWARE`) |
| `predictions.jsonl` | Raw answers with usage and latency |
| `scores.jsonl` | Parsed verdict, match counts and flags per model, case and seed |

## Official test subset

Official base-vs-tuned comparisons run on a frozen stratified subset of the out-of-time test split: [`subsets/test-stratified-v1.txt`](subsets/test-stratified-v1.txt). It has 1,483 of 4,697 cases (BR 827, US 656) and covers all 234 fund families and every version type, including the new-rule cases. `subsets/select_test_subset.py` rebuilds it deterministically from a fixed salt. The file header records the dataset SHA-256. `configs/eval.example.yaml` selects it with `filter: {case_ids: ...}`. The full split costs about 3x more GPU time, and by a rough estimate only lowers the detectable F1 gain from about 1.6 to 1.2 points. Run it with 1 seed only if credits remain.

## Partner stages (off by default)

- **Judge:** set `judge.enabled: true`, `judge.model` and `OPENROUTER_API_KEY`. `judge.provider` is passed to OpenRouter as provider routing; the example config routes only to Baseten. Checked on 2026-12-06: gold answers score 1.0 (6 of 6) and the same findings with wrong fixes or off-topic questions score 0.0 (6 of 6). Responses are cached in `judge.jsonl` by judge identity and request hash, so reruns and `report` cost nothing. Verdict rows carry the judge identity and the digest of the answer they judge; `report` aggregates only verdicts of the recorded judge for each model's current answers (primary and second judge). An optional `judge.second` block (for example Nebius Token Factory, OpenAI-compatible: `model`, `base_url`, `api_key_env`, optional `provider`) sends the same prompts to a second judge, caches them in `judge_second.jsonl`, and adds per-model `*_second` means, `judge_agreement`, `judge_agreement_n` and `judge_kappa` to `report.json` plus a `### second judge` status section to `report.md`. Its `provider` is never inherited from the primary judge, and it stays off when its API key is unset. The judge stage records each model's selected pairs and its `max_cases` in `judge_sample.json`. If the dataset is missing or changed, `report` uses that model's saved selection when its cap matches the current cap. An older selection with only a run-wide cap can be used if it fills the current cap and the saved cap matches. If membership is unknown, the report withholds judge means, agreement and kappa.
- **White Circle:** create the environment and policies (`docs/participant-guide/white-circle.md`), fill in `configs/whitecircle.example.yaml` and set `whitecircle.enabled: true`. The command runs in the eval config's directory. Put the policy YAML at the path named by `whitecircle.command`. For the example `whitehalo` command on the host, put `WHITECIRCLE_API_KEY` in the `.env` file in that directory so the scorer container receives it.
- **Retention:** set `retention.command_template` to a command that writes an lm-eval results JSON to `{out}`. Placeholders: `{base_url}`, `{served_model}`, `{tasks}`, `{out}`.

A partner failure is recorded in the report and does not stop scoring.

## Scoring rules

These are summaries; SPEC.md §5–7 has the full definitions.

- A predicted finding matches a gold finding when the two have the same type and either:
  - for a conflict, the edit spans share at least half their tokens;
  - for missing information, the provision sets agree.
- Provision sets agree when they intersect or when both are empty. Internal contradictions cite no provision.
- A strict match also needs agreeing provisions, and every cited provision must exist in the prompt as `[id]`. Matching is one-to-one and greedy.
- Clause slugs are never used for matching, because the generator invented them and they do not appear in the prompt.
- An answer that does not parse gets no credit.
- The paired comparison uses a 95% bootstrap CI over cases, with each case averaged over seeds.

## Verdict, baseline and clustered-bootstrap additions

`report` adds these to `report.json` without changing any value it already wrote (`report.md` gains matching sections):

| Where | Field | Content |
|---|---|---|
| top level | `primary_finding_metric` | `strict_f1_case_mean` — the mean over cases of the per-case strict finding F1, averaged over seeds, unparsed answers scoring 0. This is the measure the paired bootstrap resamples. |
| top level | `bootstrap` | Labels the two units: `ci95` is the case-level interval (kept as it was), `clustered` is the resampling of whole fund families (`unit`, `families`, or `withheld` with the reason). |
| `models.<model>.breakdown` | `all`, `country:BR`, `country:US` | `verdicts` (per verdict: `gold` = recall denominator, `predicted` = precision denominator, `correct`, `recall`, `precision`; a rate with an empty denominator is `null`), `verdict_accuracy`, `verdict_macro_f1`, `false_approval` (gold not approvable, answered approvable, rate with its denominator), `approvable_zero_findings` (share of answers that say approvable and cite no finding), `strict_f1_micro` and `strict_f1_case_mean`, each with `per_seed`, `mean` and `std`. |
| `models.<model>.majority_baseline` | `label`, `description`, `slices` | A pseudo-model that answers every case `not_approvable` with no findings, scored on the same cases and seeds with the same functions (verdict accuracy, macro-F1, per-verdict recall, false-approval rate, both strict F1s). Its strict F1 is computed from its zero findings, not hardcoded. |
| `comparisons.<model>.<metric>` | `ci95_fund_family`, `fund_family_clusters` | The same paired delta, with a 95% CI that resamples whole fund families (case field `fund_family_id` of the run's dataset) instead of individual cases, so cases of one family move together. `ci95` stays the case-level interval. `verdict_macro_f1` is added as a fourth comparison whose interval recomputes macro-F1 from the resampled rows of both sides. `ci95_fund_family` is `null` when the dataset is gone or changed or a case has no `fund_family_id`; the reason is in `bootstrap.clustered.withheld`.

Both bootstraps draw from `bootstrap.seed` in the eval config and are deterministic, so `report` stays a byte-identical rebuild.

Notes on reading the breakdown. Rates pool the rows of every seed, so their denominators are case × seed rows. Under this codebase's convention a case with no gold finding answered with no finding is perfect (precision and recall 1), so the majority-class baseline's `strict_f1_case_mean` is above 0 wherever the slice has clean cases, while its `strict_f1_micro` is 0 whenever the slice has a gold finding; both are computed from its rows. A verdict with no gold case and no answer has an empty denominator, so its recall and precision are `null`, not 0.

## Tests

```sh
python3 -m pytest -q tests tests_acceptance
```

`tests_acceptance/` holds the black-box acceptance suite. A separate test-writer model wrote it from SPEC.md before the implementation existed. It needs the local fixtures. `tests/test_review_metrics.py` covers the breakdown, the majority-class baseline, the primary metric and both bootstrap units, and builds its own rows from the real schemas so it needs no fixtures.

An earlier harness benchmark used mock answers (1,570 cases × 3 seeds × 2 models, no network): `run` took 105 s at 1.9 GB peak memory, and `report` took 1.9 s. Answers equal to gold score 1.0 on every metric.

## V6 validation on December 13

[Same 300 cases against the untuned model](../results/validation-v6-vs-base.md) · Accuracy rose from 27.00% to 37.67% and strict finding F1 per case rose from 3.18% to 18.66%. Base never approved a case. V6 made 47 false approvals.

[Source quotation checks and verdict counts](../results/rl-v6-signal.md#checking-the-validation-answers) use the same validation answers.

The supervised model correctly classified 113 of 300 validation cases. It incorrectly cleared 25 of 100 rejections and 22 of 100 cases with missing information. Only 35 of 100 clean cases were approved. There were two unparseable responses and no length cutoffs. This is a one-seed diagnostic. The V2 test used different labels, cases and class frequencies. Do not compare their percentages as a paired experiment.

| Validation set | Correct verdicts | Macro-F1 | Strict finding micro-F1 | False approvals |
|---|---:|---:|---:|---:|
| Brazil | 54/150 | 35.06% | 8.33% | 22/100 |
| United States | 59/150 | 39.49% | 12.71% | 25/100 |
| Both | 113/300 | 37.48% | 10.47% | 47/200 |

[Evaluation record](../results/validation-v6-sft.json) with input, output and config hashes. Private Halo commit `949742f7641d3b9d72683cf645081bfeb2d6f556`. Halo 1.3.0, the Halo vLLM 0.32.0 image, one Brev H100 PCIe 80 GB, 262,144 tokens, thinking disabled. Serve the [selected checkpoint](https://huggingface.co/mlemes/ft-nemotron-sft-v6/tree/27560260780bf961b216a5d77dfd0e6d53f9961b) using the standard vLLM flags in `fteval/reproduce.py` and the served name `v6-sft`. Run from the private checkout's `fund_terms/eval` directory with the server forwarded to the address below. The original run used a local copy of the pinned validation file. Sampling can vary across serving batches even with the same seed.

```bash
python3 -m fteval reproduce --name v6-sft --model mlemes/ft-nemotron-sft-v6 \
  --revision 27560260780bf961b216a5d77dfd0e6d53f9961b --served-model v6-sft \
  --base-url http://127.0.0.1:18779/v1 --finding-schema audited_v1 \
  --dataset hf://datasets/gambitech/fund-terms-review-sft-audited-3486-public@d24873421f6d22138022c5457c70f8746075cdf3/validation.jsonl \
  --seeds 0 --cases all --concurrency 32 --out runs/validation-v6-sft
```
