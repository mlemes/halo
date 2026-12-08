# Fund Terms Review — case-generation pipeline

Offline, standard-library-only Python pipeline that turns the 2,000 released fund
filings into generation requests and then into supervised training pairs for the
fund-document reviewer described in `inputs/docs/CASE_GENERATION_PROMPT.md`.

No paid API call was made while building this. `run_generation` is ready for the
operator; everything up to and including `--dry-run --pilot 10` has been run.

## Layout

```
casegen/
  common.py           paths, JSONL, hashing, dates, prices, ruleset ids
  rules.py            provisions + fixed rulesets (python3 -m casegen.rules)
  splits.py           families, template merge, train/validation/test (python3 -m casegen.splits)
  prompts.py          generator request + reviewer prompt (python3 -m casegen.prompts)
  run_generation.py   OpenRouter runner, receipts, resume, retries (python3 -m casegen.run_generation)
  validate.py         every check from "After generation" (python3 -m casegen.validate)
  assemble.py         versions 0-11 + new-rule cases (python3 -m casegen.assemble)
tests/test_pipeline.py  end-to-end with a fake client (2 synthetic filings)
```

`CASEGEN_INPUTS` and `CASEGEN_OUT` override the default `./inputs` and `./out`
(all modules also accept `--inputs/--out`; the tests use a temp workspace).

## Inputs used

- `inputs/release/filings.jsonl` (2,000 rows, markdown included)
- `inputs/release/filing-meta.json` (`source_sha256 -> fund_id, filed_on`)
- `inputs/rules/` — `ParteGeral.txt`, `Anexo01..05.txt`, `resol240.txt`,
  `resol247.txt`, `r240.html`, `r247.html`, `sec-23c-3-2026-03-04.txt/.xml`
- `inputs/docs/` — the plan, the case-generation prompt and the three research
  notes. The generator/reviewer instructions are embedded in `prompts.py`
  (identical wording; placeholders are resolved from the metadata block).

## Commands

```bash
# 1. Rules: split texts into provisions, build the 8 fixed rulesets
python3 -m casegen.rules
#   -> out/rules/<ruleset_id>.md, out/rules/provisions.jsonl, out/rules/RULESET_NOTES.md

# 2. Splits: families, template merge, train/validation/test_oot
python3 -m casegen.splits
#   -> out/splits.jsonl, out/split_summary.md

# 3. Prompts: check prompt sizes and count them
python3 -m casegen.prompts [--limit N] [--split train|validation|test_oot]
#   -> out/prompts/index.jsonl

# 4. Generation (dry run first: no network, no key)
python3 -m casegen.run_generation --dry-run --pilot 10
#   -> 20 request bodies in out/requests/<source_sha256>.json

# 5. Validation and assembly (after real generation)
python3 -m casegen.validate     # -> out/validation.jsonl, out/rejected.json
python3 -m casegen.assemble     # -> out/dataset/{train,validation,test}.jsonl,
                                #    out/dataset/summary.md, out/dataset/assembly.json

# 6. Tests (stdlib unittest, fake client, no network)
python3 -m unittest discover -s tests
```

### `rules`

- Parses article / paragraph / inciso / alínea structure from the pdftotext
  output (and the eCFR XML for Rule 23c-3). IDs are stable, e.g.
  `cvm175-pg-art5-par7`, `cvm175-a2-art2-inc13-ale-e`, `sec-23c-3-b-4-i-A`.
- One fixed set per fund type, identical for every document of that type:
  Parte Geral + the whole annex (Anexo I for the four FIF categories, II FIDC,
  III FII, IV FIP, V ETF); US = the whole Rule 23c-3.
- Parte Geral drops only CVM supervision/registration procedure, record-keeping,
  sanctions and final/transitional provisions. Every dropped section, with its
  provisions and reason, is listed in `out/rules/RULESET_NOTES.md`.
- FIDC versions (see notes): `cvm175-fidc@2026-03-04` (before 240/26, reverses both
  240 and 247), `@2026-03-05` (240 in force, 247 reversed), `@2026-11-01` (both).
  The consolidated Anexo II prints both variants; the old text is used verbatim.

Ruleset sizes (chars/3.6, from `RULESET_NOTES.md`):

| Ruleset | Provisions | Est. tokens |
|---|---:|---:|
| `cvm175-fif@2026-03-04` | 1,234 | 65,626 |
| `cvm175-fidc@2026-03-04` | 999 | 53,540 |
| `cvm175-fidc@2026-03-05` | 998 | 53,459 |
| `cvm175-fidc@2026-11-01` | 1,008 | 53,998 |
| `cvm175-fii@2026-03-04` | 953 | 51,376 |
| `cvm175-fip@2026-03-04` | 911 | 49,704 |
| `cvm175-etf@2026-03-04` | 994 | 54,099 |
| `sec-23c-3@2021-08-01` | 62 | 5,098 |

### `splits`

- Unit = fund family (CNPJ/CIK). Families are merged with union-find when two of
  their documents share a drafting template: word 5-shingle Jaccard >= 0.9 on the
  normalised markdown (lowercase letters only, digits removed), within a country.
  Candidates come from a bottom-64 shingle sketch and are always verified exactly.
- `test_oot`: any filing dated >= 2026-06-01, or a FIDC filing >= 2026-03-05.
- `validation`: ~10% of the remaining families **per category**, deterministic by
  `sha256(family_id)`, at least 1 when the category has >= 3 families.
- `train`: the rest. Train/validation review dates are capped at 2026-03-04;
  test uses the filing date. US filings > 100k estimated tokens (chars/4) are
  excluded (319 filings here).
- `out/splits.jsonl` has one row per included filing with split, family,
  template group, category, country, filed_on, review_date, ruleset and model.

This snapshot: **1,681 filings in 579 families (328 train / 37 validation /
214 test), 1,018 template groups, 319 US filings excluded.** Nominal cases:
8,868 train, 912 validation, 12,990 test. See `out/split_summary.md`.

`out/prompts/index.jsonl`: 1,681 prompts, ~86.6M characters/4 tokens in total;
median ~51.5k tokens, p90 ~87k, max ~128k. With a 90% cached ruleset and ~6k
output tokens, the full run is about **$49** (luna ~$3.4, terra ~$45.9); without
caching it would be materially higher. Confirm with the pilot.

### `prompts` and prompt ordering

Cache-friendly order, for both the generator and the reviewer:

1. instructions (system message; identical bytes for every filing),
2. the ruleset text (identical bytes for every filing that shares the ruleset;
   the user message starts with it),
3. filing metadata, related documents of the family, then the document.

The reviewer prompt is the Portuguese template for BR and an English
translation with the same rules for US. `out/requests/*.json` are the exact
HTTP bodies (`--model`/`--provider` override the first two fields, see "Other
hosts"): `{model, provider:{only:["OpenAI"], allow_fallbacks:false},
response_format:{type:"json_object"}, max_tokens:20000, messages}`.

`generator_model`: train `openai/gpt-6-luna`, validation/test_oot
`openai/gpt-6.1-terra`.

### `run_generation`

```bash
export OPENROUTER_API_KEY=...          # never printed, never written
python3 -m casegen.run_generation --pilot 10          # 10 per model, 20 calls
python3 -m casegen.run_generation --split train --concurrency 8
python3 -m casegen.run_generation --retry-rejected
```

- Reads the key from the environment at call time only; receipts contain the
  request hash, model, raw response, usage and timestamps — never the key.
- One receipt per filing in `out/receipts/<source_sha256>.json`. An existing
  successful receipt is never requested again (resumable). Requests are sent
  grouped by ruleset; `--concurrency` defaults to 8.
- Retries 429/5xx/timeouts with exponential backoff (honours `Retry-After`).
  `--retry-rejected` resends only filings listed in `out/rejected.json`, appends
  the validator errors as feedback and allows at most 2 retries per filing.
- Appends one row per call to `out/usage.jsonl` and prints calls, prompt/cached/
  completion tokens and estimated USD: luna $0.10/$0.01/$0.50 per M, terra
  $1.00/$0.05/$5.00 per M (input/cached/output).

### Other hosts

`--model` sends every selected filing to another model and `--provider` routes
the request to one OpenRouter provider, both included in the request body and in
the receipt:

```bash
export OPENROUTER_API_KEY=...          # still the OpenRouter key
python3 -m casegen.run_generation --split test_oot --only new_filings.txt \
  --model <openrouter-model-id> --provider baseten
```

For fresh test items on Baseten Model API credits (OpenRouter BYOK with the
Baseten key), pick an open model that Baseten serves on OpenRouter and that is
not the `fteval` judge (DeepSeek V4.1 Flash), so the judge never grades answers
against references it wrote. Fresh items from a third model family also never
share a generator with the training split (GPT-6 Luna).

- The body becomes `{model: <ID>, provider: {only: [<slug>], allow_fallbacks:
  false}, ...}`; prompt, cache key, `response_format` and `max_tokens` stay as
  they are. Without the flags nothing changes: the split row's
  `generator_model` and `provider: {only: ["OpenAI"], allow_fallbacks: false}`.
- `--model` needs `--provider`: without it OpenRouter would route a non-OpenAI
  model to OpenAI and fail, so the run stops before writing anything.
  `--provider` alone only changes routing.
- `--dry-run` writes the routed bodies to `out/requests/*.json`, and every
  receipt records `model` and the `provider` dict it was sent with.
- The key is always `OPENROUTER_API_KEY`; a Baseten BYOK key registered in the
  OpenRouter account pays for the calls, and `out/usage.jsonl` reports the model
  ID with cost 0 for models missing from `common.PRICES`.

### `validate`

Applies the checks from "After generation": JSON parses; metadata/split/review
date match; every `original_span` occurs exactly once; every cited provision is
in the filing's fixed ruleset; versions 3/4 add nothing; 1/2/5/6 add exactly one
flagged finding of the right type; edits and touched clauses are disjoint;
`baseline` and version 0 agree; new-rule cases only in `test_oot`, one fictional
provision, `gold` vs `gold_under_old_wording` differ for became-invalid/valid and
match for control; no 240/26 or 247/26 wording in train/validation. It writes
`out/validation.jsonl` and `out/rejected.json`, and prints the coverage check
(cited provision IDs outside the fixed ruleset, and unknown IDs).

### `assemble`

Builds versions 0-6, combinations 7-11 (skipped and recorded when edits overlap,
share a clause/provision, interact, or a single version was skipped), and the
test-only new-rule cases (amendment text replaces the provision in the ruleset,
document edit applied when present). Each row:

```json
{"id","split","country","category","fund_family_id","source_sha256","version",
 "version_label","review_date","ruleset_id","slice",
 "messages":[{"role":"user","content": reviewer prompt},
             {"role":"assistant","content": answer JSON string}]}
```

`version` is 0-11 for standard/combinations and 12+ for new-rule cases;
`slice` is `standard`, `combination` or the new-rule slice. The test split is
written to `out/dataset/test.jsonl` (the split value stays `test_oot`). Annotations
(`original_span`, `introduced_by_edit`, `baseline_findings`, `ambiguity_note`)
stay out of the prompts. `out/dataset/summary.md` has cases per split × country
× category × version and chars/4 token estimates.

## Pilot and full-run procedure

1. **Dry run** (free): `python3 -m casegen.run_generation --dry-run --pilot 10`
   → 20 request files. Inspect one or two; the ruleset must precede the document.
2. **Pilot** (20 paid calls, one per model spread over categories/countries):
   `python3 -m casegen.run_generation --pilot 10`, then `validate` and `assemble`.
   Check `out/usage.jsonl`: output length, cached tokens, cost per call. Prompt
   sizes are ~70-90k tokens for BR; confirm the model context limit and the
   $34 estimate before continuing.
3. **Full run**, resumable, ruleset by ruleset:
   `python3 -m casegen.run_generation` (or `--split train` first, then
   `validation`, then `test_oot`, `--concurrency 8`).
4. `python3 -m casegen.validate`; for every rejection run
   `python3 -m casegen.run_generation --retry-rejected` (max 2 retries) and
   validate again. Rejections are not repaired.
5. `python3 -m casegen.assemble`; review `out/dataset/summary.md` and
   `out/dataset/assembly.json`. Validation and test labels still need the fund
   specialist review required by the plan.

## Status and known uncertainty

- Run here: `rules`, `splits`, `--dry-run --pilot 10` (20 request files), and a
  no-receipt `validate`/`assemble` (0 cases). No paid inference.
- FIDC pre-240 wording is reconstructed from the consolidated PDF layout; the
  changed IDs and the pre-amendment text used are listed in
  `out/rules/RULESET_NOTES.md`. No text was paraphrased.
- Only ruleset-level validity windows are recorded, not a per-provision vigência
  date.
- Split counts differ from the tables in `TRAINING_DATASET.md`: those assumed a
  hash-based validation choice and an earlier snapshot. Here validation is per
  category (decision 1) and template merging (decision 2) produced one 302-filing
  Brazilian group spanning four FIF categories, which the test rule sends to
  `test_oot`. BR Ações/Multimercado/Renda Fixa therefore have few train filings
  (25/14/20).
- `openai/gpt-6-luna` and `openai/gpt-6.1-terra` are the names from the plan;
  confirm they are available on the account before the full run.
- The pilot measures output length and cache hits; the $34 estimate assumes
  cached rulesets and ~6k output tokens per call.
