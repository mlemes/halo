# Fund Terms Review: training dataset plan

Status on 2026-12-06: **generated, ready for SFT (silver labels, not yet audited).** The pipeline is in [`casegen-pipeline/`](casegen-pipeline/README.md). The split tables below are the plan from before the run. The [generation run](#generation-run-2026-12-06) section records what changed. No label has been reviewed and no model has been trained. The prompts, output formats and validation rules are in the [case-generation prompt](CASE_GENERATION_PROMPT.md).

## What the model learns

NVIDIA Nemotron 3.5 Lightning 30B-A3B learns, through Halo 1.3.0 LoRA supervised fine-tuning, to decide whether a fund document is **valid and would be approved** on a review date.

- **Input:** instructions, the rules in force on the review date, the whole document and the review date. There is no per-issue question, term sheet or manager goal.
  - Brazil: Resolução CVM 175, general part plus the annex for the fund type (I for the four FIF strategies, II FIDC, III FII, IV FIP, V ETF).
  - US: SEC Rule 23c-3.
- **Output:** JSON with an overall verdict (`approvable`, `not_approvable` or `insufficient_information`) and a list of findings. Each finding gives:
  - its type (`conflict` or `insufficient_information`);
  - the clause;
  - the supporting document and rule IDs;
  - a short explanation;
  - the smallest compliant edit, or one question for missing information.

  An empty list means the document would be approved.
- **Language:** Portuguese for Brazil, English for the US.

## Cases per filing

| Group | Versions | Answer |
|---|---|---|
| Original | 1 | The original's own problems (the baseline), often none |
| Single changes | 6: breaks a rule, contradicts itself, harmless rewrite, look-alike, missing document, missing fact | Baseline plus or minus the planted problem |
| Combinations | 5: rule + look-alike, two conflicts, conflict + missing document, rule + harmless rewrite, three problems + look-alike | Baseline plus several findings |
| New rules (test only) | 3: became invalid, became valid, unchanged control; FIDC also gets real-amendment cases where they apply | The answer under the new wording |

Training and validation filings give 12 cases each. Test filings give 15.

## Splits

- **By fund family.** All documents and versions of one fund stay in one split. Brazil uses the CNPJ or CVM fund ID; the US uses the SEC CIK.
- **Out-of-time test.** It contains:
  - families with any filing dated on or after 2026-06-01, after Nemotron's May 2026 post-training cutoff;
  - FIDC families with any filing dated on or after 2026-03-05, so that Resolução CVM 240/26 never reaches training.
- **Rule cutoff 2026-03-04.** No training or validation case contains rule wording that came into force after this date. The test adds new rules:
  - real amendments: [Resolução CVM 240/26](../../../docs/research/2026-cvm-240.md) and [247/26](../../../docs/research/2026-cvm-247.md), both FIDC only;
  - fictional amendments for every category and the US, because [Rule 23c-3](../../../docs/research/2026-sec-rule-23c-3-history.md) has not changed since 2021.
- **Validation and training.** Validation takes 10% of the remaining families. Training takes the rest.
- **Excluded.** The 282 US prospectuses over 100k tokens.

### Brazil (917 families)

| Category | Train filings | Train cases | Validation filings | Validation cases | Test filings | Test cases |
|---|---:|---:|---:|---:|---:|---:|
| Ações | 117 | 1,404 | 10 | 120 | 19 | 285 |
| Cambial | 41 | 492 | 4 | 48 | 4 | 60 |
| ETF | 49 | 588 | 2 | 24 | 34 | 510 |
| FIDC | 51 | 612 | 6 | 72 | 89 | 1,335 |
| FII | 61 | 732 | 8 | 96 | 76 | 1,140 |
| FIP | 94 | 1,128 | 10 | 120 | 42 | 630 |
| Multimercado | 113 | 1,356 | 4 | 48 | 20 | 300 |
| Renda Fixa | 110 | 1,320 | 13 | 156 | 23 | 345 |
| **Total** | **636** | **7,632** | **57** | **684** | **307** | **4,605** |

### US (122 families, 718 filings up to 100k tokens)

| Category | Train filings | Train cases | Validation filings | Validation cases | Test filings | Test cases |
|---|---:|---:|---:|---:|---:|---:|
| Alternative Funds of Funds | 64 | 768 | 0 | 0 | 29 | 435 |
| Credit | 64 | 768 | 10 | 120 | 5 | 75 |
| Derivatives / Insurance-linked | 103 | 1,236 | 0 | 0 | 0 | 0 |
| Equity | 25 | 300 | 0 | 0 | 79 | 1,185 |
| Multistrategy | 74 | 888 | 0 | 0 | 16 | 240 |
| Other | 41 | 492 | 1 | 12 | 36 | 540 |
| PE / Venture Capital | 58 | 696 | 8 | 96 | 9 | 135 |
| Real Estate | 75 | 900 | 18 | 216 | 3 | 45 |
| **Total** | **504** | **6,048** | **37** | **444** | **177** | **2,655** |

Training has 13,680 cases, 56% of them Brazilian.


## Generation run (2026-12-06)

Changes from the plan, made during the pilot and the first calls:

- **Template families.** Funds whose documents have a word 5-shingle Jaccard similarity of at least 0.9 share one family. A threshold of 0.6 chained 293 Brazilian funds into one family, because CVM regulamentos share boilerplate.
- **Validation.** About 10% of families per category. Splits: 1,078 train, 137 validation and 466 out-of-time filings, from 1,681 filings. 319 US filings over 100k tokens are excluded.
- **Smaller test set.** Generation covers at most 20 out-of-time filings per category, 30 for FIDC: 265 filings. The other 201 out-of-time filings are an unused reserve, listed in `out/test_reserve.txt`. They never enter training. This keeps generation near the $50 budget, because GPT-6.1 Terra calls cost about $0.09 each.
- **Rules text.** One fixed rules set per fund type, 49k–66k tokens for Brazil and 5k for Rule 23c-3. The header of each set names no later amendment, so training prompts never mention Resoluções CVM 240/26 or 247/26.
- **Prompt caching.** The provider caches only the system message. The instructions and the rules set now both sit there, and about 98% of prompt tokens are read from the cache.
- **Validation of responses.**
  - Spans are matched after HTML tags, markdown markup and whitespace are ignored, because the source markdown contains `<br>` and `<p>` tags.
  - A version that fails validation is dropped, together with the combinations that need it. The rest of the filing is kept.
  - A deletion edit (empty replacement) is valid.
  - Version 0 always uses the baseline findings.
- **Blocked at 06:00 UTC.** The OpenAI project reached its enforced spend limit after about $12 of generation. 297 calls succeeded and 276 filings passed validation, giving a partial dataset of 2,476 cases: 1,622 train, 169 validation and 685 test. About 1,190 calls remain, estimated at about $30. `resume.sh` probes every 10 minutes and finishes generation, one retry of rejected responses, validation and assembly once the limit is raised.
- **Result (16:32 UTC).**
  - **Accepted:** 1,366 of the 1,369 generated filings passed validation.
  - **Cases:** 11,827 in chat format (`messages`: user prompt, assistant JSON answer).

    | Split | Brazil | US | Total |
    |---|---:|---:|---:|
    | Train | 5,678 | 3,229 | 8,907 |
    | Validation | 826 | 524 | 1,350 |
    | Test | 1,039 | 531 | 1,570 |

  - **Training tokens:** about 426M for train (estimated at 4 characters per token), with actual runtime and cost awaiting the Modal pilot.
  - **Checks passed:** no family appears in two splits, no train or validation prompt or answer mentions Resoluções CVM 240/26 or 247/26, and every row has a user message followed by an assistant message.
  - **Prompt fix (2026-12-06, after assembly).** The reviewer prompt said "answer only with the JSON below" but showed no JSON, so an untuned model had to guess the keys (a local pilot parsed 0% of answers). The template in `casegen/prompts.py` now shows the answer schema and the rule for `overall`. `python3 -m casegen.reprompt` rewrote `messages[0]` of every case in train, validation and test with the new template. It checks that each old prompt is the old header plus an unchanged rest, so answers, IDs and metadata are identical. The old build is kept at `/mnt/hdd1/fund-casegen/dataset-v1-noschema/`. New `test.jsonl` SHA-256: `6d6c45cd879c36adba20802db191530c1448dbce3567fedb0357e10a408bc216`.
  - **Approvable share:** only 8% of training answers are "approvable" (an empty findings list). By design, most versions plant a problem.
  - **Filings:** 1,075 train, 136 validation and 155 test. Generation was capped at 80 more test filings to finish in time, so 312 out-of-time filings are an unused reserve.
  - **Cost:** about $33.50 in logged calls on the user's OpenAI key, plus calls cut off when runs were stopped. OpenAI's dashboard is the authoritative figure.
  - **Where the files are:** `/mnt/hdd1/fund-casegen/dataset/{train,validation,test}.jsonl`, about 2.3 GB, not in git. The case counts are in [`casegen-pipeline/DATASET_SUMMARY.md`](casegen-pipeline/DATASET_SUMMARY.md).
- **Completed (20:07 UTC).** The 304 reserve out-of-time filings were generated: 22 through the batch API, 282 live. The rest of the batch route was blocked by OpenAI's limit on queued tokens: 1,350,000 tokens for Terra, about 15 requests.
  - **Accepted:** 1,665 of 1,681 filings, and 16 were rejected after one retry.
  - **Final dataset:** 14,976 cases.

    | Split | Filings | Brazil | US | Total |
    |---|---:|---:|---:|---:|
    | Train | 1,076 | 5,688 | 3,229 | 8,917 |
    | Validation | 137 | 838 | 524 | 1,362 |
    | Test | 452 | 2,619 | 2,078 | 4,697 |

  - **Checks passed:** no family overlap between splits, no mention of 240/26 or 247/26 in train or validation, and the format is valid.
  - **Cost:** about $57 in logged calls (the batch calls had no cache hits). Earlier tallies missed calls cut off when runs were stopped, so the OpenAI dashboard is the authoritative figure.
  - **Files:** `/mnt/hdd1/fund-casegen/dataset/`, about 2.9 GB. Published to the private Hugging Face dataset `gambitech/whitecircle-halo-finance-2026` at revision `7124749721ec586f3cd35d0381e58abe4e3e64ac`, under `fund-terms-review/sft-2026-12-06/`, configuration `fund-terms-sft`. Revision `4ef6fc69794dc2bbe639ec5e9a8f3f20fd713d5b` re-uploads the same cases with the answer schema in the reviewer prompt; SFT training and evaluation both read it.
- **Pilot.** 20 filings: 16 accepted after these fixes. The run is billed to the user's OpenAI key: OpenRouter reported `is_byok: true` and $0.

## Labels, cost and time

- **Generators.** GPT-6 Luna writes training cases and GPT-6.1 Terra writes validation and test cases. Both run through OpenRouter on the user's OpenAI key, with no fallback to OpenRouter-billed capacity. A live test on 2026-12-05 returned `is_byok: true` and $0 on OpenRouter. A one-request batch test was still in progress after 40 minutes.
- **Mode.** Live requests, chosen for speed before the 2026-12-10 deadline. The estimated cost is **about $34**: twice the batch estimate of about $17, assuming caching on the rules text and about 6k output tokens per call. A 10-filing pilot per model measures output length and cost before the full run.
- **Time.** About 8–12 hours to a training-ready dataset:
  - build the pipeline: 4–8 h;
  - pilot: about 1 h;
  - generate 1,718 calls: 1–3 h;
  - retry rejected responses: about 1 h;
  - assemble the cases locally: minutes.
- **Quality control.** A validator rejects any response with a missing or duplicated span, an unknown rule ID, the wrong split, overlapping edits or wrong finding counts. A fund specialist checks validation and test labels, including every fictional amendment, before scoring. Training labels are silver labels; a sample is audited.

## Training compute plan

The [training architecture](../docs/ARCHITECTURE.md#modal-training-and-white-circle-rewards) defines the Modal jobs, policy scoring, comparison and budget gates. The generated training split has 8,907 examples and an estimated 426M tokens before tokenization. The earlier $160 SFT and $40 memory-test figures assumed 790M tokens and a nominal $200 grant. Verify actual credits and measure the 128k step before sizing the epoch and reward experiment.

Use Modal for the memory test, one supervised epoch, train-only review generation and the two matched offline reinforcement-learning jobs. White Circle grades whole interactions, including evidence lookups. Both jobs see the same reviews. One learns from correctness alone and the other from correctness adjusted by policy violations. Keep Hugging Face Jobs and NVIDIA Brev available for evaluation and a retry. Select on validation and report the frozen comparisons on the out-of-time test.

## Evaluation

The untuned and tuned checkpoints get the same prompts, rules text and sampling settings, across three seeds. The official comparison uses the frozen stratified test subset of 1,483 cases (all 234 families, every version type), defined in [`eval/subsets/test-stratified-v1.txt`](../eval/subsets/test-stratified-v1.txt). The full split is an optional 1-seed confirmation. Results are reported per country, with Brazil as the headline:
- problems found (recall) and false alarms (precision);
- `overall` accuracy;
- results per version and by number of findings in a document;
- the new-rule slices (`real_amendment`, `fictional_amendment`, `unchanged_control`), with "became valid" cases on their own.

## Open decisions

1. Decided 2026-12-06: choose about 10% of families per category for validation. The split tables above still show the hash-based choice and will be recomputed.
2. Decided 2026-12-06: group funds that share a drafting template into one family.
3. Look up the filing dates of the 19 Brazilian filings whose IDs have none.
4. Accept or rebalance the uneven US test set (Equity 79 filings, Derivatives 0).
5. Set the training sequence length and confirm the compute budget. The Brazilian rules text alone is 70k–90k tokens per case. Lightning accepts up to 1M tokens (`max_position_embeddings` 262,144 in the config), but White Circle's LoRA SFT measurement used 16,384-token sequences, and the planning allowance is about 1.10B processed tokens. Decided 2026-12-06: each fund type gets one fixed rules set, the same for every document of that type. It keeps definitions, mandatory regulamento content, prohibitions, limits, fees, disclosure and the whole annex, and drops supervision procedures, sanctions and transitional provisions. Its size is unmeasured, estimated at 35–50k tokens. The pilot checks that every rule ID cited in an answer falls inside the set.
6. Download Anexo V (ETF) and build the pre-2026-03-05 wording of Anexo II.
