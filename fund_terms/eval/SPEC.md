# fteval: evaluation framework for Fund Terms Review

Python 3.11+ package `fteval` that evaluates one or more versions of the Fund Terms Review reviewer model (NVIDIA Nemotron 3.5 Lightning base, LoRA adapters, merged checkpoints) on the case dataset and writes a full report. Partner services: Modal serves the model (vLLM, OpenAI-compatible), OpenRouter runs the LLM judge, and White Circle scores policies through `whitehalo run score-offline-grpo`. Everything except the network backends must run offline and deterministically.

Dependencies: standard library, `pyyaml`, `httpx` (network clients only). `modal` is imported only inside `fteval/modal_app.py`. Do not import `modal`, `vllm`, `lm_eval` or `numpy` anywhere else.

## 1. Data

`fixtures/cases.jsonl` holds six real test records. Each record has the keys `id`, `split`, `country` (`BR`|`US`), `category`, `fund_family_id`, `source_sha256`, `version`, `version_label`, `review_date`, `ruleset_id`, `slice` (`standard`|`combination`|`real_amendment`|`fictional_amendment`|`unchanged_control`) and `messages`. `messages[0]` is the user prompt. `messages[1].content` is the gold answer as a JSON string:

```json
{"overall": "approvable|not_approvable|insufficient_information",
 "findings": [{"type": "conflict|insufficient_information", "clause_id": "slug",
   "document_evidence_ids": ["slug"], "provision_ids": ["cvm175-pg-art40-inc1"],
   "explanation": "text", "edit": {"current_span": "verbatim document text", "replacement_span": "text"} | null,
   "question": "text" | null}]}
```

Provisions appear in the prompt as `[provision-id]` (for example `[cvm175-pg-art40-inc1]` or `[sec-23c-3-b-5]`). A conflict's `edit.current_span` is verbatim text from the prompt. `clause_id` and `document_evidence_ids` are free slugs that do NOT appear in the prompt, so they are never used for matching.

## 2. Configuration

### models.yaml: named model versions

```yaml
models:
  base:
    backend: openai            # openai | mock
    base_url: https://ORG--fteval-serve-base.modal.run/v1   # or env ref, see below
    api_key_env: FTEVAL_API_KEY                             # optional; env var holding the key
    served_model: nemotron-base                             # "model" field sent to the endpoint
    hf_repo: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
    revision: a9904d24bcc1d289a1950fa9d2b978c47cf903b9
    adapter_repo: null                                      # optional LoRA
    adapter_revision: null
  sft-v1:
    backend: mock
    mock_predictions: fixtures/preds_sft.jsonl
```

`hf_repo`, `revision`, `adapter_repo` and `adapter_revision` are provenance that is copied into the report manifest. They also feed `modal_app.py`.

### eval.yaml: one evaluation run

```yaml
dataset: fixtures/cases.jsonl
limit: null                 # optional int: first N cases after filtering
filter: {case_ids: null, country: null, slice: null}   # optional; case_ids = file with one case ID per line
seeds: [0, 1, 2]
sampling: {temperature: 0.6, top_p: 0.95, max_tokens: 16384}
concurrency: 8
baseline: base              # model name that every other model is compared against
judge: {enabled: false, base_url: https://openrouter.ai/api/v1, api_key_env: OPENROUTER_API_KEY, model: "pinned/model-id", provider: null, max_cases: 200}   # provider: optional OpenRouter routing object, sent as-is
whitecircle: {enabled: false, command: ["whitehalo", "run", "score-offline-grpo", "--", "configs/whitecircle.yaml"]}
retention: {enabled: false, tasks: [mmlu_pro, ifeval], command_template: null}
bootstrap: {samples: 1000, seed: 1234}
```

Relative paths are resolved against the directory that holds the config file.

## 3. CLI

```
python -m fteval run    --config eval.yaml --models-file models.yaml --models base,sft-v1 --out RUN_DIR
python -m fteval report RUN_DIR
python -m fteval serve  --models-file models.yaml --model base     # prints the modal command; no network in tests
```

`run` performs generate, then score, then the optional judge, White Circle and retention steps, then report. It exits 0 on success. A config error (unknown model, missing file, unknown backend) exits 2 with a one-line message on stderr. `report` rebuilds the report from the files in `RUN_DIR` with no network access. `run` is resumable under a strict rule: an `--out` directory binds to a run identity, recorded in `manifest.json` as `identity` and `model_identities`. The run identity is the bound config (the eval config without `concurrency`, `sampling`, `judge`, `whitecircle`, `retention`, `dataset`, `filter`, `limit` and `seeds`, which the other parts cover or which do not change answers), the selected cases (`case_ids`, in order, and `cases`, a SHA-256 over each case id and the digest of its prompt and gold), the `seeds` list and each judge (model, provider, base_url, temperature). Each model has its own identity: its effective settings (served model, declared `hf_repo`/`revision`/`adapter_repo`/`adapter_revision`, thinking mode, `chat_template_kwargs`, sampling without `seed`), the content hash of its `mock_predictions` file, and, when `adapter_repo` is a local directory, a content hash of its `adapter_config.json` and weight files. Running into an existing `--out` recomputes the identity; if the run identity, a recorded judge or a recorded model differs, `run` exits 2 before writing anything and asks for a new `--out`. Nothing is regenerated or repaired. A model or judge not yet recorded may be added; a recorded model with the same identity only fills its missing `(case, seed)` rows (a request that failed is sent again). `manifest.models[name]` (provenance) is written when that model's rows are complete. Each `scores.jsonl` row carries `prediction_sha256` of the prediction it scores; a row is rescored on resume when it does not match, and `report` uses only rows whose digest matches the saved prediction.

## 4. Backends

- `openai`: POST `{base_url}/chat/completions` with `model=served_model`, `messages=[messages[0]]`, `chat_template_kwargs={"enable_thinking": false}` (the mode SFT trains; `sampling.chat_template_kwargs` overrides it, and a `chat_template_kwargs` key in the model's `models.yaml` entry overrides both; `null` omits the field for endpoints that reject it), the sampling parameters and `seed`. Store `choices[0].message.content` as `raw`, plus `usage`, latency and `settings` (served model, `thinking_mode`, effective `chat_template_kwargs` and sampling). The report lists each model's `thinking_modes`. On a transport error or HTTP status >= 500, retry up to 3 times with backoff. After that, store `raw=null` and `error`.
- `mock`: read `mock_predictions`, a JSONL with rows `{"case_id": str, "seed": int, "raw": str}`. A row with `"seed": null` applies to every seed. A missing case/seed gives `raw=null` and `error="missing"`. This is how tests run.

## 5. Parsing

Take `raw`. Remove any `<think>...</think>` block. If a fenced block contains a JSON object, use that block. Otherwise use the substring from the first `{` to the last `}`. A parse succeeds when the result is a JSON object with a valid `overall` value and a `findings` list. An invalid finding (unknown `type`) is dropped and counted in `invalid_findings`. A failed parse counts as `overall=null` with no findings, so its verdict is wrong and every gold finding is missed.

## 6. Matching findings (deterministic)

Normalize text by applying NFKC, lowercasing, collapsing whitespace and stripping punctuation at the edges of tokens. `tokens(s)` splits the normalized text on whitespace. `span_sim(a, b) = |tokens(a) ∩ tokens(b)| / min(|tokens(a)|, |tokens(b)|)`, computed on token sets, and 0 if either is empty.

A predicted finding p and a gold finding g are *compatible* when they have the same `type` and either:
- **conflict**: both have `edit.current_span` and `span_sim(p, g) >= 0.5`; or
- **insufficient_information**: the provision sets *agree*.

Two provision sets *agree* when they intersect, or when both are empty. Gold findings for internal contradictions, and some missing facts, cite no provision.

A compatible pair is *strict* when, in addition, the provision sets agree (for a conflict) and p's provision IDs all exist in the prompt.

Match one-to-one greedily: sort the compatible pairs by (span_sim descending, provision overlap count descending, gold index ascending, pred index ascending) and take each pair whose p and g are both unused. Do this separately for `lenient` (compatible) and `strict`.

## 7. Metrics per (model, seed), then mean and sample std over seeds

Micro-averaged over all cases:

| key | definition |
|---|---|
| `parse_rate` | parsed answers / cases |
| `verdict_accuracy` | predicted `overall` == gold `overall` |
| `verdict_macro_f1` | macro-F1 over the three verdict classes, counting only classes that are present in gold or predictions; a null prediction counts as a wrong class |
| `finding_precision_strict`, `finding_recall_strict`, `finding_f1_strict` | matched / predicted, matched / gold, harmonic mean (0 when both are 0). If there are no predicted and no gold findings across the slice, precision = recall = f1 = 1.0 |
| `finding_precision_lenient`, `finding_recall_lenient`, `finding_f1_lenient` | same with lenient matching |
| `recall_conflict_strict`, `recall_insufficient_strict` | strict recall restricted to gold findings of that type |
| `citation_existence` | predicted provision-ID occurrences (count every ID in every finding, duplicates included) present as `[id]` in the prompt / all predicted provision-ID occurrences (1.0 if none) |
| `clean_case_false_alarm_rate` | among cases whose gold findings are empty: share where the prediction has ≥1 finding |
| `edit_length_ratio` | median of len(replacement_span)/len(current_span) over strict-matched conflict pairs with a prediction edit (null if none) |
| `invalid_findings` | count |
| `errors` | count of predictions with `raw=null` |

Compute every metric for `all` and for these slices: `country:BR`, `country:US`, `slice:<value>`, `version_label:<value>`, `n_gold:0`, `n_gold:1-2`, `n_gold:3+`. A slice with no selected case is omitted, and `new_rule_f1_strict` (T10) is `{}` when no `real_amendment` or `fictional_amendment` case is selected: a metric over no cases is not measured, so the 1.0 rule above never applies to an empty selection.

**Paired comparison.** For each non-baseline model and each of `finding_f1_strict`, `verdict_accuracy` and `finding_recall_strict`, take the per-case value averaged over seeds. Per-case F1 uses the case's own matched, predicted and gold counts, with the same 1.0 rule for an empty case, except that an unparsed answer (failed parse or `raw=null`) always scores per-case F1 = 0.0 and per-case recall = 0.0. Report `delta` = mean(model) − mean(baseline) and a 95% paired bootstrap CI over cases (`bootstrap.samples`, `random.Random(bootstrap.seed)`, percentile 2.5/97.5). The partner is the baseline recorded in this run (no fallback to another model, and the models file is not read at report time). A model's metrics are available only when every `(case, seed)` of the run has a current score row; otherwise `slices` is `{}`, `complete` is false and `missing_rows`/`missing_seeds` say what is missing. Deltas are computed only when both sides are complete over the identical case x seed set; otherwise the comparison is `{"withheld": {"baseline_missing_rows": n, "missing_rows": n}}` and its score card statuses are N/A.

## 8. Optional partner stages (off by default; tests mock them)

- **Judge (OpenRouter)**: for strict-matched conflict pairs (edit acceptability) and insufficient_information pairs (question quality), up to `max_cases` cases, send a rubric prompt that contains the gold and predicted spans, the edit or question, and the provision text found in the prompt after `[id]` (at most 1,500 characters per provision). Ask for JSON `{"acceptable": true|false, "reason": str}`. Metrics: `edit_acceptability`, `question_acceptability`. Cache results in `RUN_DIR/judge.jsonl`, keyed by sha256 of the judge identity plus the request, so another judge or provider never reuses a verdict. One row is appended per (model, case, seed, matched pair) with the digest of the answer it judges (`prediction_sha256`) and the judge hash; `report` aggregates (primary and second judge) only rows whose judge hash is the recorded judge's, whose digest matches the model's current score row and whose pair is in the current capped sample (the first `max_cases` matched pairs per model, in score-row order). A mean is published only when every pair of that sample has a verdict without error; otherwise `partner.judge_error` (or `judge_second_error`) says coverage is incomplete. There is no `judge_keys.json`. The judge identities are in `manifest.identity.judges`. The judge stage writes the (case, seed, pair) keys it selected under `max_cases` to `RUN_DIR/judge_sample.json`; `report` without the dataset reads them, and without them withholds `judge_agreement`/`judge_kappa` (noted in `judge_second_error`).
- **White Circle**: write `RUN_DIR/whitecircle/<model>.input.jsonl` in the input shape of Halo's `score-offline-grpo` (`halo/entrypoints/offline_reward_scoring.py`): rows `{"id": "<case_id>:<seed>", "prompt": messages[0].content, "completions": [raw]}` (one completion per answer; a missing answer is `""`). Run `command + ["--input", in, "--output", out]`, with no `--answer_field` (the policy terms read only prompt and completion; an `accuracy` term in the config is refused by Halo). Halo writes each scored row back with its `id` and `rewards`, one value per completion; fteval reads `rewards[0]` of every row whose `id` it sent. A completion Halo could not score is dropped from the output, so its row is absent and counts as unscored. Metric: `whitecircle_policy_score` (mean) and `whitecircle_scored` (share of rows scored), stored as `report.json` → `models.<name>.partner.whitecircle_policy_score` (a number) etc. The input holds only the model's own current answers. `<model>.result.json` also stores `input_sha256` (digest of the prediction set scored) and `policy_sha256` (the command and the content of the files it names, recorded in `manifest.whitecircle_policy`); `report` withholds a result whose digests differ (`partner.whitecircle_error`) and withholds the mean when `whitecircle_scored` < 1. A nonzero exit stores `partner.whitecircle_error` (a string) and does not fail the run.
- **Retention**: when `command_template` is set, format it with `{base_url}`, `{served_model}`, `{tasks}` (comma-joined) and `{out}`, run it, and read the lm-eval results JSON at `{out}`. Report the `results.<task>` metrics that are numeric. A failure is recorded and does not fail the run.

## 9. Outputs in RUN_DIR

- `manifest.json`: `{"created_utc", "fteval_version", "git_commit" (or null), "config": <resolved eval config of the latest run>, "config_sha256" (of that config file), "identity": {"config", "case_ids", "cases", "seeds", "judges": {"primary", "second"}}, "model_identities": {name: identity}, "dataset_sha256" (sha256 of the dataset file bytes), "models": {name: provenance+backend, written when the model's rows are complete}, "hardware": <string from env FTEVAL_HARDWARE or null>, "whitecircle_policy": {"command", "files"} (when White Circle is enabled)}`. The case digest in `identity.cases` covers prompt, gold, country, slice and version label; a model identity also holds `model_sha256` (local `hf_repo` directory: config, weight and tokenizer files), `adapter_sha256`, `extra_vllm_args` and `chat_template_sha256` when set
- `predictions.jsonl`: `{"model", "case_id", "seed", "raw", "error", "usage", "latency_s"}`
- `scores.jsonl`: one row per (model, case_id, seed) with the parsed verdict, the counts (`pred`, `gold`, `matched_strict`, `matched_lenient`) and the case-level flags
- `report.json`:
  ```json
  {"baseline": "base", "seeds": [active seeds], "models": {"<name>": {"slices": {"all": {"<metric>": {"mean": x, "std": y, "per_seed": [..]}}, "country:BR": {...}}, "partner": {...}}},
   "comparisons": {"<name>": {"<metric>": {"delta": x, "ci95": [lo, hi]}}},
   "scorecard": [{"id": "T1", "metric": "finding_f1_strict", "gate": "...", "status": "PASS|FAIL|N/A", "values": {"<model>": x}}]}
  ```
  The `std` of a single seed is 0.0. Round floats to 6 decimals.
- `report.md`: human report with run metadata, a score-card table (rows T1–T10, G1–G4, R1–R6 from `docs/research/2026-review-fund-terms-eval-metrics.md`, one column per model, `—` when not measured), slice tables, paired comparisons and partner-stage status.

**Score-card gates computed automatically:** T1 PASS when `comparisons[m].finding_f1_strict.ci95[0] > 0`. T2 PASS when the delta in `finding_recall_strict` is ≥ 0. T3 PASS when the `finding_precision_strict` mean is ≥ baseline. T5 PASS when the `verdict_macro_f1` mean is > baseline. G1 PASS when `citation_existence` ≥ 0.99. Every other row is `N/A` unless its metric was measured. Each status is computed for every non-baseline model, and the baseline row shows values only.

## 10. modal_app.py

A Modal app `fteval-serve` that serves one model version with vLLM's OpenAI-compatible server. It reads `FTEVAL_MODEL`, `FTEVAL_REVISION`, `FTEVAL_ADAPTER`, `FTEVAL_ADAPTER_REVISION`, `FTEVAL_SERVED_NAME`, `FTEVAL_GPU` (default `H100:1`) and `FTEVAL_MAX_MODEL_LEN` (default `262144`). It uses the Modal Secret `huggingface` and a Volume for the HF cache. It uses `--trust-remote-code` and adds `--enable-lora --lora-modules NAME=PATH` when an adapter is set. `fteval serve` prints the exact `FTEVAL_*=... modal deploy fteval/modal_app.py` command for the named model, and the endpoint URL pattern to paste into models.yaml. Tests never import this file.

## Reproduce

`fteval reproduce` (fteval/reproduce.py) scores one model version end to end on the local machine: resolve the dataset (local path or `hf://datasets/REPO@REVISION/PATH`), check its SHA-256 against the `dataset_sha256` header of the case-ID file unless `--cases all`, download a LoRA adapter (`--adapter-repo` with a required `--adapter-revision`, or `--adapter-path`), start a model server (default `vllm serve` with the model card's flags, `--enable-lora --max-lora-rank r --lora-modules NAME=PATH` for an adapter; `--server-cmd` replaces it; `--base-url` skips it), wait for `GET /v1/models`, write `config/eval.yaml` and merge the version into `config/models.yaml` (an existing entry keeps its other keys, including a `chat_template_kwargs` override, null meaning omit; `--omit-chat-template-kwargs` sets that null), call `run`, and stop the server's process group. A tuned version must not be named `base`. Exit 2 on a dataset mismatch or configuration error.

