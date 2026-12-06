---
pretty_name: Fund Terms Review
license: other
language:
  - pt
  - en
tags:
  - finance
  - regulatory-filings
  - document-review
  - table-extraction
configs:
  - config_name: verified-filings
    default: true
    data_files:
      - split: corpus
        path:
          - fund-terms-review/markdown/828d2a033cdf0311509d8e307fda8c81b135394424b0937c2023476e961ea480/accepted-br-pt.parquet
          - fund-terms-review/markdown/828d2a033cdf0311509d8e307fda8c81b135394424b0937c2023476e961ea480/accepted-us-en.parquet
  - config_name: fund-terms-pilot
    field: groups
    data_files:
      - split: review
        path: fund-terms-review/pilot.json
---

# Fund Terms Review

Gambi Technologies built this corpus for a model that reviews investment fund terms. For example, if a clause promises same-day redemption, would changing the fund class from *open* to *closed* create a conflict? Answering that question requires the original wording, the rule in force on the review date, and the correct row and column of any table the clause relies on.

**This release contains 2,000 source filings in Markdown.** Each record links back to the regulator’s original and carries hashes for both the original and the transcription. All 1,000 selected Brazilian slots are filled with released filings; the 116 originals that stayed on hold are retired from the release and kept in the inventory as `retired_held`, each with a pointer to its substitute and its hold evidence.

| Market | Selected originals | Released Markdown | Held |
| --- | ---: | ---: | ---: |
| Brazil · Portuguese | 1,000 | 1000 | 0 (116 retired and replaced) |
| United States · English | 1,000 | 1,000 | 0 |

## From regulator to released filing

```text
CVM filings (Brazil)                         SEC EDGAR filings (U.S.)
         └─────────────── download and hash originals ──────────────┘
                                      │
                       Read text and tables locally
                        ├─ HTML / DOCX / text → preserve native structure
                        └─ PDF → read page text, locate possible tables
                                 ├─ local grid or prose
                                 └─ selected table pages → Firecrawl Parse
                                      │
                      Verify cells and merge in source order
                               One Markdown draft per filing
                                      │
              Unresolved Brazilian pages → OpenAI GPT-6 Luna review
                                     │
        Remaining pages → source-page repair (no model) → Claude Haiku 5.5 reads disputed visuals
                                     │
                       Check against original + audit whole filing
                            ├─ Pass → release Markdown
                            └─ Hold → record reason in inventory
```

1. **Select the sources.** Each market contributes 125 originals in each of eight categories. Brazil spans fixed income, equities, multimarket, foreign exchange, real estate funds (FII), receivables funds (FIDC), private equity funds (FIP) and ETFs. The U.S. sample covers interval funds across eight strategies, including credit, real estate and alternative funds of funds. The inventory preserves the category and source URL for every filing. The selection quotas apply before verification. [CVM filings](https://dados.cvm.gov.br/dataset/fi-doc-eventual) · [SEC EDGAR](https://www.sec.gov/edgar/search/)
2. **Extract locally and route by page.** The U.S. sources comprise 965 HTML and 35 text filings. The Brazilian sources comprise 358 Word documents and 642 PDFs. For PDFs, the local processor reads the text layer, uses OCR on low-text scans, and records physical page numbers for likely tables, continuations and footnotes. This keeps ordinary prose and native tables out of the paid extraction queue.
3. **Use Firecrawl Parse for selected PDF tables.** Flattened text can put a fee under the wrong share class. Firecrawl produced a second reading of cells and headings that we could compare with the original layout. It passed seven preselected pilot checks, including placing Apollo’s 1.00% charge under Class C. The pilot used 191 credits and the selected-page run used 116, for **307 credits**. Four selected pages cleared the Markdown merge checks, each also corroborated by a local grid. The seven pilot checks measure these examples only. [Extraction reference targets](fund-terms-review/firecrawl/targets.md)
4. **Assemble and verify the Markdown.** The assembler restores the filing’s order and retains page or section locators. For unresolved Brazilian pages, OpenRouter served **GPT-6 Luna** to compare the original page with its Markdown draft. Discounted batches handled asynchronous work, parallel live calls handled the remaining queue, and targeted follow-ups asked for missing evidence. Independent checks matched labels and numbers to their source positions before whole-filing numeric QA. A model verdict by itself could not release a filing.

**Two model families, used on purpose.** OpenRouter served both through one API. OpenAI **GPT-6 Luna** did the first source-to-Markdown page review. Anthropic **Claude Haiku 5.5** then read the visuals that the review left in dispute. A reader from a different family does not share the first reader’s blind spots, and neither model could release a filing alone. Each stage below is reported separately, with its measured coverage, cost and release outcome.

| Stage | Model | Scope | Cost | Outcome |
| --- | --- | --- | ---: | --- |
| 1. Source-to-Markdown review | GPT-6 Luna (OpenAI) | 5,008 page decisions across 538 held Brazilian filings | $5.258713595 | Released 2 filings, taking the total from 1,462 to 1,464. Most pages failed or stayed on hold because the draft could not be matched to the original. |
| 2. Deterministic source-page repair | none | 5,004 pages of the 536 filings still held | $0 | Regenerated Markdown from the PDF text layer and word geometry for 2,581 pages, never copying the earlier draft. 2,423 stayed held: 1,566 scanned or raster text layers, 493 pages with substantive images, 114 ambiguous overlaps, 105 where two extractors disagreed, 72 Poppler failures, 36 rotated, 35 with no visible text and 2 others. |
| 3. Disputed visuals | Claude Haiku 5.5 (Anthropic) | The 493 pages held only for images: 190 distinct crops after sharing one receipt across identical pixels | $0.0582783 over 255 calls | Confirmed logos, decoration or blank areas, or returned text already present in the page’s text layer, for 341 pages. 152 pages stayed held because a crop was a full page, uncertain, or held text that the text layer lacks. Haiku was never allowed to supply numbers. |
| 4. Association gate and whole-document QA | none | 2,922 repaired pages | $0 | The gate held 209 pages whose table cells or reading order could not be tied to the source: 53 labels without a body, 63 order mismatches, 91 tables with empty cells and weak order agreement, and 2 merged numeric cells. Whole-document numeric QA then flagged 3 filings, and 10 of their pages were held. 2,703 repaired pages entered the release. |
| 5. Substitution of held originals | none (deterministic repair, Haiku visuals as above) | 1628 candidates screened: 721 from the local reserve and 907 newly downloaded CVM files | $0.0743636 over 324 Haiku crop calls | 490 candidates (30.1%) were fully ready with whole-document QA passing. 281 replaced held originals of the same category and 116 replaced held Cambial and ETF originals with filings of other categories (see below). Of the 397 substitutes, 99 come from the local reserve and 298 from newly downloaded CVM files (3 DOCX, 295 PDF). Admitted by category: {'Ações': 34, 'Cambial': 14, 'ETF': 37, 'FIDC': 106, 'FII': 92, 'FIP': 127, 'Multimercado': 13, 'Renda Fixa': 67}. |
| 6. Scanned-page dual reader | Tesseract 5.5 (Portuguese, 300 dpi) and Claude Haiku 5.5 (Anthropic only) | 122 scanned pages of the smallest scan-only Cambial and ETF filings | $0.1508395 over 120 full-page calls | A page was accepted only if both readers gave the same numbers, percentages and dates in the same order and the normalised text similarity was at least 0.98. 35 of 122 pages passed; two filings had every page accepted, and whole-document QA then flagged both for numeric attrition, so no filing was released through this route. |

The release gate is unchanged: a filing is released only when every page is ready and whole-document QA passes. The final audit covered all **2,000** released filings with **0 flagged**. Stages 2 to 4 raised the Brazilian total from 464 to 603 filings. Stage 5 added 397 substitutes, giving 1000. The 1,603 filings released earlier are byte-identical to their previous Markdown, and so are all 1,884 filings released in the previous revision of this dataset (asserted at build time against that package's inventory).

**Substitution and selection effect.** Each substitute replaces a held original, and every replaced original stays in the inventory with status `retired_held`, a pointer to its substitute and its hold evidence. **Final Brazilian counts by category: Ações 146 · Cambial 49 · ETF 85 · FIDC 146 · FII 145 · FIP 146 · Multimercado 137 · Renda Fixa 146 (total 1000).** The categories are not balanced. CVM offers no more Cambial or ETF documents that this pipeline can release: its registry and annual document indexes (2022 to 2026) are exhausted for both categories, and the remaining Cambial and ETF originals are mostly scanned or very long. The release gate was not relaxed, so the 116 remaining slots were filled with already-screened, fully ready filings from the other six categories (Ações 21, FIDC 21, FII 20, FIP 21, Multimercado 12, Renda Fixa 21), chosen deterministically (always the category with the fewest filings first, funds not yet in the category first, seeded hash order). Substitutes had to be fully ready, so filings with scanned pages are under-represented in the Brazilian set relative to the regulator’s population, and substitutes skew short (the median is 2 pages for the CVM subclass appendices). Users who need a category-balanced sample should stratify on the `category` field. [Substitution record](fund-terms-review/substitutions/f9eaee1f412f89eddfcb241046b0e2051b3fc4202babdde586567dfc86651534/substitutes.json) Pages, hashes and the repair module’s file hash are bound in the [repair manifest](fund-terms-review/repairs/7f1e428ff4ce69259421fe0bddc8b40fcfd1c451e495659e0aac2877c58d7892/repair-manifest.json). Receipts for the Luna stage remain in the earlier [run summary](fund-terms-review/reviews/46f9468ff483569a15e97d8433b6f50b91782edbf631a0c8491cb04ca8f403c1/run-summary.json) and [page decisions](fund-terms-review/reviews/46f9468ff483569a15e97d8433b6f50b91782edbf631a0c8491cb04ca8f403c1/page-decisions.jsonl); the repair stages are summarized in the [repair run summary](fund-terms-review/repairs/7f1e428ff4ce69259421fe0bddc8b40fcfd1c451e495659e0aac2877c58d7892/run-summary.json). Of the 397 substitutes, 99 come from the local reserve and 298 from CVM files downloaded on 2026-12-05 and 2026-12-06 with `collect_br_topup.py` (official CVM `web.cvm.gov.br` receipts listed in the CVM annual document indexes, 2022 to 2026). The new downloads favour subclass appendices, because short documents are far more likely to pass the release gate. Of the 397, 3 CVM files are DOCX and 295 are PDF. Every new document has its source URL and SHA-256 in the inventory.

## Using the corpus

Open the [Brazilian filings](fund-terms-review/markdown/828d2a033cdf0311509d8e307fda8c81b135394424b0937c2023476e961ea480/accepted-br-pt.parquet) or the [U.S. filings](fund-terms-review/markdown/828d2a033cdf0311509d8e307fda8c81b135394424b0937c2023476e961ea480/accepted-us-en.parquet). Each Parquet row contains one filing. Read `markdown` for the text, `source_url` for the regulator’s copy and `reuse_terms` for source-specific reuse information. Redistribution rights for fund-authored text remain under review. Private Hugging Face hosting keeps the files, inventory and review evidence together at a revision readers can pin. [Inventory of all 2,000 sources](fund-terms-review/markdown/828d2a033cdf0311509d8e307fda8c81b135394424b0937c2023476e961ea480/inventory.jsonl) · [Unresolved pages and reasons for the 397 holds](fund-terms-review/repairs/7f1e428ff4ce69259421fe0bddc8b40fcfd1c451e495659e0aac2877c58d7892/held-filings.jsonl) · [Earlier Luna hold list](fund-terms-review/reviews/46f9468ff483569a15e97d8433b6f50b91782edbf631a0c8491cb04ca8f403c1/held-filings.jsonl)

## From filings to labeled cases · planned

The released `corpus` contains source text. The [six provisional examples from two filings](fund-terms-review/pilot.json) illustrate the annotation method. For the planned benchmark, we reserve Brazilian test fund families **before** writing edits. For selected clauses we keep the filed wording, create one edit that introduces a conflict and one harmless rewrite, then annotate the verdict, supporting passage, dated rule and smallest repair. Related classes, amendments and variants stay in the same split. Brazilian and U.S. cases each supply training, validation and an out-of-time test. The test uses new filings and rule wording the training never saw: real 2026 FIDC amendments and fictional amendments. Case generation is planned, not done. Reviewed event labels and final train/test files are pending. [Brazilian rule and amendments](https://conteudo.cvm.gov.br/legislacao/resolucoes/resol175.html) · [U.S. interval-fund rule](https://www.ecfr.gov/current/title-17/chapter-II/part-270/section-270.23c-3)
