# Fund Terms Review dataset plan

Build dated clause-review cases from eight Brazilian fund groups and U.S. interval funds. Brazilian and U.S. cases each supply training, validation and an out-of-time test; see the [training dataset plan](TRAINING_DATASET.md). The six pilot variants are reserved for developing the method. The current Brazilian Step 1 edition contains 1,000 unique source filings, 125 in each of eight groups, not labeled cases. The earlier 1,008-source balanced cohort is historical. [Dataset guide and pipeline](README.md#dataset-pipeline)

## 1. Collect filings and dated rules

The current Brazilian Step 1 edition uses a common quota of **125 unique filings in each of eight groups**: FIF fixed income, FIF equities, FIF multimarket, FIF foreign exchange, FII, FIDC, FIP and ETFs. All 125 ETFs are distinct fund parents selected from the official CVM registry by `Tipo_Fundo` FIIM and `Tipo_Classe` “Classes de Cotas de Fundos FIIM”. These are source counts, not counts of labeled cases or training examples. The private Hub pins the cohort's [documents.csv](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/03dac0e8a1755da24bb177615bc9a5324054dc4d/fund-terms-review/sources/br-1000-eight-categories-2026-12-03/documents.csv) and [manifest.json](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/03dac0e8a1755da24bb177615bc9a5324054dc4d/fund-terms-review/sources/br-1000-eight-categories-2026-12-03/manifest.json). [CVM source catalogue](https://dados.cvm.gov.br/)

| Brazilian group | Active originals |
|---|---:|
| Fixed income (FIF) | 125 |
| Equities (FIF) | 125 |
| Multimarket (FIF) | 125 |
| Foreign exchange (FIF) | 125 |
| Real estate (FII) | 125 |
| Receivables (FIDC) | 125 |
| Private equity (FIP) | 125 |
| ETFs | 125 |

The earlier balanced cohort selected **840 Brazilian originals** (120 in each of seven groups) and **168 U.S.** (21 in each of eight strategies), 1,008 total. Its [documents.csv](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/3014d6f3f5e78a925e4e2b1541fd2b79d2210806/fund-terms-review/sources/balanced-2026-12-03/documents.csv) and [manifest.json](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/3014d6f3f5e78a925e4e2b1541fd2b79d2210806/fund-terms-review/sources/balanced-2026-12-03/manifest.json) remain historical. Its seven-group selection used the CVM register and filing receipts from January 1 through November 27, 2026, keeping the latest eligible receipt bundle and parent regulation, excluding the Itaú pilot family, and sampling up to 100 different parent funds per group. That earlier inventory retained the 951-file heterogeneous Brazilian reserve.

The U.S. archive contains **950 SEC filings from 153 interval-fund registrants**, dated January 11, 2019 through September 21, 2026. The earlier balanced cohort selected 21 originals in each of eight strategy groups, producing 168; that inventory is historical. The current U.S. target is **125 filings in each of eight strategy groups within Rule 23c-3**. The broader **Alternative Funds of Funds** group requires dated affirmative fund-of-funds proof; real estate funds of funds take a single group. The archive and the 41 added U.S. originals remain reserves where applicable. Their filing-document inventories and filing-date rule text are verified; expert applicability review remains open. The U.S. selection remains provisional. A separate reserve contains 173 issuer PDFs from 17 funds.

| U.S. strategy group | Target |
|---|---:|
| Credit | 125 |
| Real estate | 125 |
| Private equity / venture capital | 125 |
| Multistrategy | 125 |
| Equity | 125 |
| Derivatives / insurance-linked securities | 125 |
| Other | 125 |
| Alternative Funds of Funds | 125 |

All source files are local under `.cache/fund-terms-step1/batch/`. That cache is Git-ignored and is not part of the checkout, so the wrapper commands below replay the build and cannot run from a clean clone. The earlier pinned Brazilian source snapshot is under `balanced/country-1000/`; earlier files remain in `balanced/active/`, `br-diverse/by-stratum/`, `us/filings/files/` and `us/issuer-pdfs/by-fund/`. The batch `manifest.json` links the detailed manifests and their file hashes. Initial source acquisition used official SEC and CVM sources, no Firecrawl credits and no LLM calls. The 191-credit Firecrawl pilot and paused selected-page run are accounted for separately from source acquisition. [Selected-page results](#3-consolidate-markdown-and-audit-source-fidelity) Raw regulator files stay in the Git-ignored local cache. Raw filing redistribution is pending rights review. [Firecrawl Parse docs](https://docs.firecrawl.dev/features/scrape#pdf-parsing) · [Firecrawl credits docs](https://docs.firecrawl.dev/usage)

Run the archived local wrappers from the Halo root against an existing batch cache. Set `MODULE` to the directory that holds them. The U.S. collector uses `SEC_USER_AGENT` if set and needs no contact in the command.

```bash
BATCH=.cache/fund-terms-step1/batch
MODULE=fund_terms/dataset
python3 "$MODULE/collect_currency_filings.py" --batch "$BATCH" --module "$MODULE" --target 120
python3 "$MODULE/collect_us_strategy_filings.py" --batch "$BATCH" --target 21
python3 "$MODULE/collect_us_filing_context.py" --batch "$BATCH" --verify
python3 "$MODULE/balance_documents.py" --batch "$BATCH" --output "$BATCH/balanced/active" --target 120 \
  --br-extra "$BATCH/balanced/br-extra/manifest.json" \
  --us-extra "$BATCH/balanced/us-extra/manifest.json"
```

`collect_currency_filings.py` adds older dated official CVM filings for foreign exchange. `collect_us_strategy_filings.py` fills each U.S. strategy to the common quota. `balance_documents.py` writes the active selection of original documents and keeps the archive in place.

For the current Brazilian 1,000-document release, collect the ETF top-up and rebalance the expanded categories:

```bash
BATCH=.cache/fund-terms-step1/batch
MODULE=fund_terms/dataset
python3 "$MODULE/collect_br_topup.py" --batch "$BATCH" --module "$MODULE" \
  --out "$BATCH/balanced/br-etf" --include-etf --target 125
python3 "$MODULE/balance_documents.py" --batch "$BATCH" \
  --output "$BATCH/balanced/country-1000" \
  --expanded-categories --br-total 1000 \
  --br-extra "$BATCH/balanced/br-extra/manifest.json" \
  --br-extra "$BATCH/balanced/current/br-extra/manifest.json" \
  --br-extra "$BATCH/balanced/br-etf/manifest.json"
```

The top-up collector adds the ETF group and raises each group to 125. `balance_documents.py --expanded-categories` merges the previous and current `br-extra` selections plus `br-etf` into `balanced/country-1000`.

To reproduce the earlier 632 class selections offline, use the two archived CVM inputs. The selector fixes the registration join and the order in which managers and classes are sampled. [Class selector](select_br_classes.py)

```bash
batch=.cache/fund-terms-step1/batch
module=fund_terms/dataset
python3 "$module/select_br_classes.py" \
  --registry "$batch/br-diverse/objects/f248b29c9e896fad5cd450f377ecc4ea5de94e2192c772be3f3d0b23e282418d" \
  --index "$batch/br-diverse/objects/66bb31c0c891ea308c08f19da9e7a09894463c8670e3322a34fd127f6aa75dd1" \
  --start 2026-01-01 --end 2026-11-27 > "$batch/selected-br-classes.json"
```

### Original case-generation inputs

[Download the pinned source snapshot](../REPRODUCE.md#inputs) to an external directory. The four JSONL files in its root reproduce the audited splits with the receipts from each release. The `casegen` subdirectory contains the original metadata, twelve rule sources and 2,000 filings. Use Python 3.12 and a previously downloaded snapshot or download the snapshot as follows once accessible.

```bash
export SOURCE="$(mktemp -d)"
hf download gambitech/fund-terms-review-v6-source-public --repo-type dataset --revision a92d7bd5f499ceb77f0c8dfecdcabc5b3606b178 --local-dir "$SOURCE"
(cd "$SOURCE" && sha256sum -c SHA256SUMS)
export CASEGEN_INPUTS="$SOURCE/casegen"
pins="$PWD/fund_terms/dataset/casegen-pipeline/rule-inputs.sha256"
(cd "$CASEGEN_INPUTS" && sha256sum -c SHA256SUMS && sha256sum -c "$pins")
```

The second checksum list verifies the 13 legacy inputs. The first check inside casegen also verifies the Markdown collection. All 2,000 source IDs match the metadata. Use a copy for fresh generation. Keep the frozen snapshot unchanged.

## 2. Process source text and tables locally

Run the local-only Step 2 processor before Markdown assembly. It reads a released edition directory or manifest and the original files already in the Git-ignored cache. It does not fetch, call Firecrawl or an LLM, or write merged Markdown. Its cache is separate from annotation and split work.

The active Brazilian source edition is `.cache/fund-terms-step2/budget-substitutions/edition/manifest.json`. It contains 1,000 originals (642 PDF and 358 DOCX) after the approved same-category swaps. The U.S. working input at `.cache/fund-terms-step2/inputs/us-working/manifest.json` contains 1,000 originals (965 HTML and 35 text). Both countries have 125 filings in each of eight categories. The U.S. import preserves the prior 984 originals and adds exactly ten N-CSR annual and six N-CSRS semiannual shareholder reports with operative Item 1 terms. The January 1, 2019 through November 27, 2026 filing window and the ordinary collection form limits remain in force. [Source checks](#source-checks)

The counted intake pins all 16 explicitly approved accessions and original hashes. Form, reporting period, source evidence and accession provenance appear in the private U.S. manifest. The approved intake and swap audits are linked from the private corpus index.

Stage the U.S. working manifest, then process each corpus into its own output directory:

The U.S. commands below replay the 928-source baseline to separate paths. The current working paths retain the independently staged supplement and its promotion receipt in the ignored cache.

```bash
BATCH=.cache/fund-terms-step1/batch
MODULE=fund_terms/dataset
python3 "$MODULE/prepare_local_inputs.py" \
  --batch "$BATCH" \
  --output .cache/fund-terms-step2/inputs/us-working-baseline \
  --us-strategy-map "$MODULE/us_interval_strategy_evidence.json" \
  --us-extra "$BATCH/balanced/us-extra/manifest.json" \
  --us-extra "$BATCH/balanced/country-1000/us-extra/manifest.json" \
  --us-extra "$BATCH/balanced/country-1000/us-expanded/manifest.json"

python3 "$MODULE/process_local_sources.py" \
  --source "$BATCH/balanced/country-1000/br/manifest.json" \
  --output .cache/fund-terms-step2/processed/br \
  --workers 7 --ocr --ocr-lang por

python3 "$MODULE/process_local_sources.py" \
  --source .cache/fund-terms-step2/inputs/us-working-baseline/manifest.json \
  --output .cache/fund-terms-step2/processed/us-baseline \
  --workers 7 --ocr --ocr-lang eng --batch-root "$BATCH"
```

`process_local_sources.py` verifies each source against its manifest SHA-256 and size and can resume from its cache. For PDFs it uses Poppler page text, `pdfplumber` 0.11.11 with the historical line/text table criteria, and Portuguese or English Tesseract only on low-text scans. HTML and DOCX tables are kept from their native structure. Every document keeps a page or section locator.

Outputs under the chosen `--output` are a resumable content-addressed cache:

- `queue.json`: per-document status, pending PDF table pages, unresolved scans and failures.
- `documents/<cache-key>.json`: the source identity, extraction decisions, table evidence and page decisions for one filing.
- `pages/<cache-key>/p0001.txt` for each PDF page, or `pages/<cache-key>/document.txt` for HTML, DOCX and plain text.

Pending pages are references, not extracted Markdown: 1-based PDF physical page numbers with possible footnote or continuation evidence. The processor makes no Firecrawl request. Merged Markdown, annotation and splitting remain later stages.

A calibrated smoke test checked the seven known labeled table-positive pages and caught 7/7. They are the only labeled routing calibration, so this is not a corpus-wide precision or recall result. The earlier seven-call, 191-credit Firecrawl pilot is separate historical evidence with no new calls.

The completed runs wrote `queue.json` to `.cache/fund-terms-step2/processed/{br,us}/`; verified run sizes are in the [dataset guide](README.md#dataset-pipeline). Four blank pages and one QR-only page had no visible prose or table, and the U.S. extraction handled SEC markup. Candidate pages carry detector evidence only: semantic precision remains unmeasured, and downstream consolidated training cases are pending. These local processing runs made no Firecrawl calls. The selected-page run remains paused after 116 receipts.

Token counts come from one extracted `document.txt` per Brazilian original, excluding prompts, chat and labels. The current 1,000-document edition totals **20,830,873 Qwen-proxy tokens**, a mean of **20,831 per source**; this is a cost-planning proxy, not OpenRouter's billed count. The underlying source counts use the Qwen/Qwen3-4B-Instruct-2507 tokenizer at `cdbee75f17c01a7cc42f958dc650907174af0554` with `add_special_tokens=false`. [Historical Firecrawl inputs, results and routing](README.md#historical-firecrawl-benchmark)

## 3. Consolidate Markdown and audit source fidelity

[Local PDF recovery](recover_pdf_edition.py) verifies ruled cells against original page geometry and source text. It also accepts ordered prose when all visible text agrees with the independent local extraction and source geometry rules out persistent columns, tables and meaningful graphics. Small images require a source artifact tag and margin position. The [assembler](build_markdown.py) combines native HTML, Word and text with PDF page prose and validated table blocks. PDF page locators retain physical order. Native HTML headings and Word heading styles provide section structure.

```bash
replay=.cache/fund-terms-step2/firecrawl-run/us1000-approval
sha256sum -c "$replay/active-input-pins.sha256"
bash "$replay/replay.sh" "$replay/fresh-recheck"
```

Run the replay from the repository root. It uses the original verified page proofs and the pinned fixed-width manifest. The full offline run used the normal assembler with a fresh output directory and explicit inputs. All 1,187 prior assembled files matched by SHA-256. The runbook is `.cache/fund-terms-step2/firecrawl-run/us1000-approval/index.md`. Exit 1 signals held filings.

**December 4 route outcomes.** The current Brazilian edition has 7,778 candidate PDF pages. The historical 9,708-page approved queue retains its original checksum for the 116 immutable Firecrawl receipts. All 11 original PDFs with receipts remain selected. Firecrawl is paused at **307 credits** (191 pilot and 116 selected),. [Historical pilot](#source-checks)

The current selection retains 2,000 locally verified structured pages and 613 locally verified prose pages, including 2,561 never sent to Firecrawl. The builder used 1,996 local structured pages, four hosted table merges, 613 source-verified prose pages and 158 source-verified fixed-width transcriptions. Each hosted merge has a verified local alternative.

**December 4 Markdown checkpoint.** The private `.cache/fund-terms-step2/consolidated-markdown/index.md` links the sealed audit for **1,462 assembled** and **538 held** of 2,000 filings. All 1,462 passed numeric QA with zero warnings and read errors. The approved gain is 203 Brazilian native substitutions, 56 original Brazilian filings completed by fixed-width proof and 16 U.S. shareholder reports. The previous source structure and Word witnesses still apply to their unchanged Markdown files.

The private Hugging Face export includes the SHA-verified Markdown for 1,462 assembled filings in country Parquet files. Its inventory records all 2,000 source identities and flags the 538 held rows. [Pinned edition and extraction instructions](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/tree/dc779a3fbe497e63980c3f14070861643440e214/fund-terms-review/markdown/606890f29b7d331aabb5dacb57a2a2e8d9a6d03be0028b8c4e548d30a9d1f2ac)

**Review order.** The separate private filing review index links 5,008 held pages in 538 filings to original physical locations. The fixed-width route uses only the 158 pages that complete the 56 approved filings and pins each source, layout hash and independently verified PDFium coordinate result. Each approved block is visibly labeled fixed-width transcription. The wider review-only screen verified 1,467 of 6,061 candidate pages independently. The remaining drafts can support table and source-fidelity review. Expert validation, rights review, labeling and splits remain open.

One grid passed source checks in the 12-page local Table Transformer pilot. The original PDF's marked-content IDs already identified that grid. No additional filings assembled. Portuguese OCR drafts support review of the original page images. [Source checks](#source-checks)

**Applied Brazilian source changes.** The private swap audit records each outgoing and incoming original. All 203 swaps preserve categories and retain at least the previous fund diversity without raising any category's maximum filings per fund. The swaps preserve all 56 approved fixed-width filings and every selected source with a paid receipt.

### Automated source-to-Markdown fidelity review

The bounded pilot uses Gemini Decision 1 (`gemini-decision-1`) through the OpenCode Go subscription's System One API. It compares a single original physical PDF page image with the exact held fixed-width Markdown draft. Send only eligible public original page images and their exact drafts. Keep variant answers, annotations, unrelated pages and credentials out of the request. The audit measures transcription fidelity before case creation or splitting.

PDFium independently binds visible source glyphs and baselines to candidate text, signs, units, row order and column gaps. The model returns a whole-page decision plus confidence for each material source row, identified by PDF coordinates and Markdown line number. A filing moves into the private Markdown edition automatically only when every held physical page passes both checks and the assembled filing passes the numeric audit. Missing coverage, conflicting evidence, uncertainty and stale proofs stay held with recorded reasons. Review preserves the draft's exact text and layout. [Dataset command and artifacts](README.md#automated-source-fidelity-review)

Limit the pilot to 30 distinct originals and $3 of Go allowance equivalent, with no balance-billed requests or provider fallback. Check included quota against the smallest applicable plan, the three current quota windows and the worst-case reservation before requests. Each receipt must report Go allowance and a zero balance charge. The private ledger reserves quota before each submission and binds the model, request, response and accounting to the source, physical page and exact draft. Ambiguous attempts remain reserved without repeat submission. The December 4 pilot sent four eligible held pages from four filings. Each filing had one held physical page. All four whole-page and all 54 row probabilities favored a match. Whole-page probabilities were 0.653–0.831, and every probability fell below the preset 0.85 pass threshold. The release gate classified all four filings as uncertain. Zero filings were released. Go reported $0.0108756 in included allowance equivalent and $0 in balance charges. Firecrawl usage remains 307 credits. [Source checks](#source-checks)

### Private OpenRouter Batch review

The authorized scope covers only the 5,008 unresolved PDF pages of 538 Brazilian filings. The batch uses the discounted `openai/gpt-6-luna:batch` route and existing OpenRouter credits, with an $8.30 ceiling and no top-up. OpenRouter rejected the private inline PNG canary during validation. A native one-physical-page PDF canary completed with independently confirmed numeric row evidence and a settled $0.000462485 charge. The bulk run keeps provider credit holds separate from expected billed tokens. Unanswered questions from a truncated response may receive one targeted supplement. The builder verifies exact source and draft hashes, independent original-page coordinates and every held page before whole-filing numeric QA. [Source checks](#source-checks)

## 4. Select clauses, create edits and annotate cases

Assign related classes of a parent fund, shared filing texts, amendment chains and shared drafting templates to one split **before** creating variants. Sample across the eight Brazilian groups within those assignments. Generate cases with the [case-generation prompt](CASE_GENERATION_PROMPT.md). For each filing:
- the generator lists the original's real findings (the baseline);
- it writes six one-edit versions: breaks a rule, contradicts itself, harmless rewrite, look-alike, missing document and missing fact;
- the builder combines the edits into five multi-finding versions;
- test filings add three new-rule cases.

Each case shows the whole document. For example, changing a Brazilian class from open to closed conflicts with a retained right to ordinary redemption. Changing how an open class is described can leave that right intact.

Use family-specific issues when drafting new cases. Examples include receivable eligibility for FIDC, permitted investments for FII and investee governance for FIP. Verify the controlling provision, exceptions and effective amendments for the case date. [CVM annexes and versions](https://conteudo.cvm.gov.br/legislacao/resolucoes/resol175.html)

Record the exact changed span, the controlling provisions and the full findings list, each finding with a minimal compliant repair or one clarifying question. An empty list means the document would be approved. Mark generated labels provisional. Give the model one version at a time, with the dated rules text and without sibling versions, edit labels or later filings.

## 5. Review and export train and test sets

Have jurisdiction-qualified reviewers audit a sample of training labels and independently label fresh evaluation cases without seeing the proposed answers. Adjudicate disagreements. Include genuine historical review issues where available and keep the regulator’s later feedback on the answer side. Report missed problems, false alarms, the overall verdict and the new-rule slices, by group and per country. Report case counts alongside the scores. Export training, validation and out-of-time test cases using the family assignments recorded before generation. Version all sets, the source manifest and split assignments on the private Hugging Face dataset. Publish fund-authored text only to the extent its reuse terms permit.

## Reading a pilot case

In `pilot.json` version `2026-12-02.1`, select one filing group and one variant. Show the reviewer the jurisdiction, review date, case context, legal evidence and proposed wording. To inspect the edit in context, replace the source span once at the group’s locator. Keep the original span, sibling variants, edit identifiers, answers and later filings out of the prompt. All six pilot variants are reserved for method development. [Pilot and extraction targets on Hugging Face](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/tree/659db68d657fb44cc9fa991b034a5b34e3e7cffc/fund-terms-review)

## Verify the pilot filings

The Brazilian discovery and U.S. pilot replay above reproduce four filing records and three distinct originals. From the repository root, check every filing, index and rule in each generated manifest against its saved bytes. Each printed line should end in `OK`. [Pinned filing hashes](filing-manifest.json)

```bash
for run in .cache/fund-terms-step1/br .cache/fund-terms-step1/us-pilot; do
  (cd "$run" && jq -er 'select(.status == "complete") | [.documents[], .indexes[], .rules[]] | unique_by(.local_path)[] | "\(.sha256)  \(.local_path)"' manifest.json | sha256sum -c)
done
```

## Source checks

The team used CVM and [EDGAR](https://www.sec.gov/edgar/search/) filings. The [source inputs](#original-case-generation-inputs) preserve each URL and filing date. The historical US top-up and earlier extraction checks are separate from the audited draw.

For the extraction comparison, the team called hosted Firecrawl Parse through MCP with each PDF, Markdown output and PDF parsing. Local Poppler and Firecrawl each recovered 21 of 21 passages. Firecrawl returned table cells on 7 of 7 selected checks. Poppler preserved the text with spaces on all seven. This comparison covered selected tables only. See the [local table alignment](markdown_pdf.py) and [government index caller](casegen-pipeline/casegen/govcheck.py).

For the local layout pilot the pinned Microsoft Table Transformer checkpoints were detection `2357cbe2b5a5d1c03e54f32764f06058933b65ab` and structure recognition `f4d4bdc85c3fe4b1fa49658882a5d38bbdd0f343`. The team used Tesseract 5.5.4 with Portuguese tessdata_fast 4.1.0 at `65727574dfcd264acbb0c3e07860e4e9e9b22185`. These were preprocessing checks. The four-file OpenCode Go pilot used `gemini-decision-1` and put all four on hold. [OpenRouter review](review_openrouter_batch.py) used GPT-6 Luna. [Scanned pages](read_scanned_pages.py) used Claude Haiku 5.5.
