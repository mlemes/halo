# Fund Terms Review dataset

The [private Hugging Face dataset](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026) hosts the released corpus. Its [dataset card source](HUGGINGFACE_CARD.md) describes the released filings, the Firecrawl and OpenRouter stages, and the path from source text to planned labeled cases. This file adds implementation and reproduction details.

An Itaú fixed-income fund class promises investors same-day redemption. In one pilot case, we change the class from **open** to **closed** and leave that promise in place. The model should flag the conflict, cite article 5 §7 of Resolução CVM 175 and propose the smallest compliant edit: restore **open**. A harmless rewording of **open** should pass. [Itaú filing](../../../docs/research/2026-itau-fif-regulamento.md) · [Rule on the review date](../../../docs/research/2022-cvm-175.md#wording-on-13-february-2026)

- **What the model sees.** The whole document (original or one edited version), the rules in force on the review date for its fund type, and the review date. For an edited case, the original wording and the other versions stay hidden.
- **What the model returns.** An overall verdict and every finding: a conflict, with citations to the filing and rule and the smallest compliant edit, or insufficient information, with one question. An empty list means the document would be approved. [Training dataset plan](TRAINING_DATASET.md)

**Pilot status.** The six examples from two filings are reserved for method development. Codex drafted their labels. Independent expert review and the train/test release are pending. [Pilot cases on Hugging Face](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/659db68d657fb44cc9fa991b034a5b34e3e7cffc/fund-terms-review/pilot.json)

## Dataset pipeline

**Active source cohort.** The current Brazilian Step 1 edition holds **1,000 unique source filings**: **125 in each of eight groups** — FIF fixed income, FIF equities, FIF multimarket, FIF foreign exchange, FII, FIDC, FIP and ETFs. These are source files, not labeled cases or training examples. All 125 ETFs are distinct fund parents selected from the official CVM registry by `Tipo_Fundo` FIIM and `Tipo_Classe` “Classes de Cotas de Fundos FIIM”. The private Hub pins the [documents.csv](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/03dac0e8a1755da24bb177615bc9a5324054dc4d/fund-terms-review/sources/br-1000-eight-categories-2026-12-03/documents.csv) and [manifest.json](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/03dac0e8a1755da24bb177615bc9a5324054dc4d/fund-terms-review/sources/br-1000-eight-categories-2026-12-03/manifest.json). [Coverage and release commands](DATASET_PLAN.md#1-collect-filings-and-dated-rules)

The earlier **1,008-source balanced inventory** — 840 Brazilian (120 in each of seven groups) and 168 U.S. (21 in each of eight strategies) — remains historical, with its [documents.csv](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/3014d6f3f5e78a925e4e2b1541fd2b79d2210806/fund-terms-review/sources/balanced-2026-12-03/documents.csv) and [manifest.json](https://huggingface.co/datasets/gambitech/whitecircle-halo-finance-2026/blob/3014d6f3f5e78a925e4e2b1541fd2b79d2210806/fund-terms-review/sources/balanced-2026-12-03/manifest.json). The U.S. edition includes **125 filings in each of eight strategy groups within Rule 23c-3**. The broader **Alternative Funds of Funds** group requires dated affirmative fund-of-funds proof; real estate funds of funds take a single group. All 1,000 U.S. filings passed the release checks.

Source acquisition used official SEC and CVM sources. Firecrawl Parse used **307 credits** across a 191-credit pilot and a paused 116-page selected run. Four selected pages cleared the Markdown merge, and all four also had a verified local grid. The current selection retains **2,000 locally verified structured pages** and **613 verified prose pages**. Of these, 2,561 were never sent to Firecrawl. The pinned fixed-width route verifies 158 additional approved pages. OpenRouter’s completed batch and live runs covered 5,008 distinct Brazilian pages at a combined cost of $5.26. Originals, proof receipts and held drafts stay in the Git-ignored cache. [Route outcomes and audit](DATASET_PLAN.md#3-consolidate-markdown-and-audit-source-fidelity)

**Local Step 2 has completed its first full run.** `dataset/process_local_sources.py` runs offline over the released Brazilian manifest and a staged U.S. working manifest. It verifies source hashes and sizes, preserves per-filing page or section text locators and native HTML/DOCX tables, uses Poppler text, pdfplumber 0.11.11 line/text table criteria and Portuguese or English Tesseract on low-text PDF scans. It writes `queue.json`, `documents/<cache-key>.json` and page text or document text. Queue entries are references only: 1-based PDF physical page numbers plus possible footnote or continuation evidence. It made no Firecrawl request or charge and is separate from merged Markdown, annotation and splitting. A calibrated smoke test caught 7/7 known labeled table-positive pages; that is not a corpus-wide precision or recall claim. [Commands and outputs](DATASET_PLAN.md#2-process-source-text-and-tables-locally)


**Markdown assembly.** The December 4 build assembled 1,462 filings and held 538 Brazilian filings for unresolved pages. The final source-fidelity review recovered two complete filings. The released edition contains **1,464 Markdown filings (464 BR, 1,000 US)** and a 2,000-source inventory. All released filings passed whole-document numeric QA. The review report records a decision for each of the 5,008 pages and a reason for each of the 536 held filings. [Build and QA procedure](DATASET_PLAN.md#3-consolidate-markdown-and-audit-source-fidelity) · [Dataset card](HUGGINGFACE_CARD.md)

| Verified local run | Result |
|---|---:|
| Brazilian originals | 1,000 (642 PDF, 358 DOCX) |
| Brazilian PDF physical pages | 18,802 |
| Brazilian candidate PDF pages, current selection | 7,778 |
| U.S. working originals | 1,000 (965 HTML, 35 text) |

Candidate pages carry detector evidence only; semantic precision is not yet measured. Consolidated training cases remain pending.

```mermaid
flowchart TD
    accTitle: Planned dataset build and evaluation splits
    accDescr: Read Brazilian and U.S. filings locally. Assemble source-native text and validated PDF tables into Markdown, then create labeled cases. Brazilian and U.S. cases each supply training, validation and an out-of-time test.
    sources["1. Download filings and dated rules<br/>Brazil (CVM) and U.S. (EDGAR + eCFR)"] --> local["2. Read text locally<br/>Identify PDF table pages"]
    local -->|Local text and verified grids| md["3. Merge text and tables<br/>One Markdown file per filing"]
    local -->|Selected PDF pages| firecrawl["Firecrawl Parse (paused)"]
    firecrawl -->|Verified table merges| md
    md -->|Assign splits by fund family first| cases["4. Generate 12 versions per filing<br/>Luna: training, Terra: validation and test"]
    cases --> train["Training set (BR + U.S.)"]
    cases --> val["Validation set"]
    cases --> test["Out-of-time test<br/>new filings and new rules"]
    classDef hosted fill:#fff0c2,stroke:#915c00,color:#241800
    class firecrawl hosted
```

### Sources

- **Brazil supplies training, validation and out-of-time test cases.** Match the class to the general rules and its own annex under Resolução CVM 175. The current set covers four FIF strategies, FII, FIDC, FIP and ETFs. Use the provisions in force on the review date. [CVM filings](https://dados.cvm.gov.br/dataset/fi-doc-eventual) · [CVM rule and amendments](https://conteudo.cvm.gov.br/legislacao/resolucoes/resol175.html)
- **U.S. filings are used for training and testing.** They use the same split as the Brazilian filings, by fund family. Prospectuses over 100k tokens are left out. Apply the same review method to SEC EDGAR interval-fund prospectuses under the dated U.S. repurchase rule. [Cliffwater filing](https://www.sec.gov/Archives/edgar/data/1735964/000139834419004098/fp0040238_n2a.htm) · [Historical eCFR rule](https://www.ecfr.gov/api/versioner/v1/full/2019-03-05/title-17.xml?part=270&section=270.23c-3)

### From filings to labeled cases

Read PDF prose and native HTML, Word and text locally. Queue candidate PDF table pages by physical page number and recover table cells from original PDF rules and text coordinates. The assembler uses a hosted table block when its receipt and alignment checks pass. It can use a verified local grid when a hosted merge fails. Source order and page or section locators stay attached to the Markdown. [Assembly and provenance](DATASET_PLAN.md#3-consolidate-markdown-and-audit-source-fidelity)

Assign splits by fund family before generating anything. For each filing, the generator lists the original's real findings, writes six one-edit versions, and the builder combines them into five multi-finding versions. Test filings also get cases under new rules (real 2026 FIDC amendments and fictional amendments). Source counts stay separate from label counts: no case has been generated yet, and only the six pilot variants carry provisional labels. Specialists audit a sample of training labels and check validation and test labels. Version the reviewed sets on the private Hugging Face dataset. [Training dataset plan](TRAINING_DATASET.md) · [Case-generation prompt](CASE_GENERATION_PROMPT.md) · [Build plan](DATASET_PLAN.md)

## Historical Firecrawl benchmark

This seven-call benchmark predates the selected-page run. Source acquisition and local processing used zero Firecrawl credits.

**Table extraction.** Firecrawl parsed six whole PDFs (190 pages) and one scanned control page for 191 credits. A check passed when the specified values appeared in machine-readable cells under the correct row and column headings. Firecrawl passed **all seven preselected checks**. For example, Apollo’s 1.00% charge appeared in the Class C column. [Extraction results and checks](../firecrawl-test/README.md#what-we-observed)

**Local page selection.** The selector flagged **74 of the 190 original pages**, including all seven reference table pages. Those seven were the only pages labeled in the routing trial. The total number of relevant table pages and the number of false positives among the other 67 flags are unknown. [Page-selection results](../firecrawl-test/README.md#selective-page-routing)

## Automated source-fidelity review

`review_fidelity.py` screens current held Brazilian PDF drafts against original-page coordinates and reports the eligible count without inference by default. The Go pilot uses a single original page image per decision. Passing all held pages and the whole-document numeric audit stages and releases the filing automatically in the private edition. Replay the exact proof bundle through `build_markdown.py --automated-review-proofs DIR --automated-review-proof-sha256 SHA256`. The reviewed fixed-width pages are labeled in the Markdown and retain source and receipt hashes in the build status.

Run the offline check from the repository root with the pinned dataset Python environment.

```bash
.cache/fund-terms-step2/tools/python/bin/python -B \
  candidates/ft-hf-fund-terms-review-br/dataset/review_fidelity.py --max-filings 4
```

Reports and receipts stay in the Git-ignored private cache under `firecrawl-run/opencode-go-preflight` and `firecrawl-run/opencode-go-review`. The authorized live invocation uses `--run-go-pilot` and the existing local refresh ownership lock. It checks remaining included quota before submitting and validates Go accounting on each receipt. The December 4 pilot reviewed four eligible pages and held all four filings for insufficient visual-review confidence. Go reported $0.0108756 in included allowance equivalent and $0 in balance charges. [Review scope and gates](DATASET_PLAN.md#automated-source-to-markdown-fidelity-review) · [Go model, terms and accounting](../../../docs/research/2026-opencode-go-fidelity.md)

Use the existing private publisher after a genuine release. When `promotion.json` shows at least one newly released filing, use its `status_sha256` and `qa_sha256` with the active QA seal. Pass `--expect-counts .../opencode-go-review/publish-counts.json` for the actual per-country totals and the same eight groups of 125 in each country. Pack, verify, publish to the authorized private repository and check the immutable revision. Keep synthetic receipts and fixtures in their temporary test directories. [Private publisher and readback](PUBLISH_MARKDOWN.md)
