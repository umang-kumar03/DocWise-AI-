# Document structure and grounding · engine revision 6

[Public application](https://fiaezu2sbz3cud8jjk83ax.streamlit.app/) · [Per-document, category and question results](../experiments/structure/metrics.csv) · [Frozen questions and source hashes](../experiments/structure/freeze.jsonl) · [Saved responses](../experiments/structure/) · [Previous evaluation](reliability.md)

## What changed

The previous engine sent generic table commands to a short table list. Other questions used either a single annual metric with one or two years or ranked passages. A mention of a statement could outrank its actual rows. Retrieval could also include a visual page for a table-only request. No component counted the requested coordinates. A short, correctly retrieved passage was insufficient for a full section. The verification code compared normalized quantities but could still warn on the literal words of the original sentence. A total lookup could also initiate unnecessary calculation planning.

These are reproducible code paths. The original hosted conversations and provider responses were unavailable, so they cannot be individually diagnosed from logs.

1. The parser retains blocks, font sizes, images, bounding boxes, grids, captions, units and continuation hints. Structure-aware retrieval consumes these objects directly. It corrects a spanning caption promoted to an external header where the next row is unambiguous. It can expand a two-level header while preserving the original.
2. Explicit projections resolve row and period names within one selected document. A bounded fallback checks annual statement coordinates. The engine copies cells by row and column, counts them, marks missing coordinates, and attaches page citations. It declines tied tables. A complete annual statement with only aligned numeric rows carries a partial warning and the extracted source page text. It does not certify that all footnotes or rows survived PDF parsing.
3. Section extraction follows an exact heading through smaller subheadings up to the next peer or higher heading. Explicitly separated questions get up to four independent searches. The engine merges results with the parent question and checks citation coverage. A chunk shared by two clauses is an imperfect proxy for coverage.
4. The existing hybrid index, cross-encoder, calculation checks and conversation selection remain in place. Live visual generation requires a rendered image. Eligible citations are restricted to evidence intersecting a rendered page. Offline extracts cannot interpret pixels. Numeric Markdown table cells in live generation must bind to a cited structured row and column. Unsupported or transposed grids can therefore trigger a refusal.
5. The citation check handles a small symmetric vocabulary of paraphrases while retaining number and context checks. It rejects zero-support live claims, but lexical overlap still cannot establish entailment. Review individual source pages for material decisions.

## Paired offline measurement

Baseline b8fdbbb and the revision 6 candidate used the same frozen inputs, MiniLM, BM25, cross-encoder and offline generation. A shared parsed index was reused for each paired group. Queries used explicit document selections. Five shards respected the ten-file workspace limit. All 31 files indexed. The baseline reached that limit after the first ten files. The remaining documents used separate workspaces with no missing or duplicated question IDs.

There were 23 downloaded PDFs and eight generated PDFs. Exact matches against the sample and supplemental PDF directories were excluded. This does not rule out other editions, previous external exposure or template overlap. The split was five development documents and 26 held-out documents, including 20 downloaded files and six generated ones. Downloaded sources covered Federal Reserve statements, IRS forms, research papers and an MIT exercise. Company annual reports, a textbook and technical manuals could not all be obtained for this new set. Generated documents supply most task diversity and include vector charts and a rasterized page. The OCR regression checks a separate scan. References are automatic and page-verifiable, without independent human grading.

| Held-out metric | Before | Candidate |
|---|---:|---:|
| Positive reference hits | 52/74 | 62/74 |
| Reference page in citations on answered positives | 55/67 | 71/71 |
| Evidence recall at 5 | 82.43% | 95.95% |
| Reciprocal rank, mean | .818 | .953 |
| Direct numerical matches | 6/6 | 6/6 |
| Ordered table cell matches | 45/90 | 75/90 |
| All requested table values matched | 5/12 | 10/12 |
| False refusals | 7/74 | 3/74 |
| Negative refusals including clarifications | 32/32 | 32/32 |
| Unsupported answers on negatives | 0/32 | 0/32 |
| Median / p95 latency, ms | 104 / 4,122 | 92 / 6,919 |
| Gemini requests in the comparison | 0 | 0 |

The rank is the first returned evidence chunk whose page range includes the reference page. Table-list answers without evidence entries score a miss for rank. Page hits do not verify every claim. Match means normalized reference inclusion or ordered integer cells for these positive-only integer grids. Comparison also requires two document citations. The section and summary checks measure a required phrase, not full semantic completeness. The negative set uses a repeated absent-topic question and an ambiguous follow-up. The unsupported claim rate across all generated prose is unknown. Timings exclude ingestion and varied with concurrent CPU load. The tail was slower.

The 12 positive misses included six figure-label misses, three quotation misses, two grids and a section. The visual questions retrieved the right page but the offline extracts omitted the figure identifier. One grid was partial. One grid, one section and one quotation were refused. No held-out results were used to tune the model. The paired files remain frozen. Later safety checks and the randomized-test-driven external-header correction are covered by regressions and are not credited to the paired measurements.

## Verification and reproduction

Run the suite in the existing environment with cached pretrained weights, DOCWISE_ALLOW_MODEL_DOWNLOAD=1 and DOCWISE_LLM_PROVIDER=mock. The [local log](../experiments/structure/tests.txt) records 151 passes and two skipped live tests. The tests include randomized organization identifiers, years, labels, cells and column order, misleading references, nested headings, continuation pages, swapped cells, missing graphics and unsupported citations. Production source searches found no named benchmark companies or benchmark answer literals in the new logic. Dataset names and answers belong to evaluation artifacts only.

Run `python scripts/structure_report.py` to recompute metrics from saved outputs. To replay, use a separate checkout, fetch the URLs in freeze.jsonl as DOC.pdf using the doc identifier, regenerate synthetic inputs with the grid helper in scripts/structure_eval.py and check SHA-256 before scoring. PDF bytes depend on the parser version. Run `python scripts/structure_eval.py trial PDF_DIRECTORY SHARD` for shards 0 through 4. Keep baseline code on the Python path for baseline replays. Output creation is exclusive. The optional workspace cache argument must point only to a trusted local workspace. Never load third-party pickle files.

## Prior exposure audit

A subsequent SHA-256 comparison with an older temporary work folder found two exact duplicates outside the initial exclusion folders. The research PDF 1512.03385 and the government form fw9 had been used previously. Both passed in both runs. The original split and scores above are unchanged.

The additional `without_prior` rows in metrics.csv exclude those documents. On 18 downloaded and six synthetic test documents, positive reference hits improved from 50/72 to 60/72, negative refusals stayed at 30/30 and false refusals fell from 7/72 to 3/72. The `public_only_without_prior` subset excludes synthetic probes too. It improved from 21/30 to 27/30. All six additional hits were bank statement grid requests. Public-only false refusals remained at 1/30. The evidence for improvement is strongest on tables. It does not demonstrate a comparable change on open-ended prose.

## Trace example

The development fixture grid0 contains a regional table and a separate visual page. Follow the matching question IDs from freeze.jsonl through before4.jsonl and after4.jsonl. The table query asks for three named rows and three columns. The legacy table dispatcher returned a list without a citation. The projection path selects the indexed TableData, preserves requested order, records verified_cells and cites its source page. It bypasses both passage reranking and generation. The section path collects heading-bounded blocks and tables. The multipart path retains separate candidate lists in retrieval_debug.subqueries. No provider prompts or credentials are persisted. The offline visual result illustrates that locating a page alone does not prove chart understanding.
