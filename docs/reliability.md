# DocWise AI reliability report

[Public app](https://fiaezu2sbz3cud8jjk83ax.streamlit.app/) · [Per-document, domain and category results](../experiments/reliability/breakdown.csv) · [Questions](../experiments/reliability/questions.jsonl) · [Sources and hashes](../experiments/reliability/sources.json)

## Paired offline evaluation

The frozen probes compare 2da77cb with 1446018 using BM25, MiniLM and a cross-encoder, with extractive or deterministic answers. The same 16 held-out PDFs supplied both runs. Nine separate development PDFs bring the total to 25 PDFs and 250 questions. Sources include Federal Reserve statements, tax forms, papers, educational material, technical documents and business publications. Six supplemental documents came from the existing cache. Development and test documents have distinct hashes, but question templates overlap. These are programmatic probes. The 16 negative examples share one template. OCR and live generation were off.

| Held-out measure | Before | After |
|---|---:|---:|
| Reference match | 72/144 (50%) | 108/144 (75%) |
| Table cells | 13/20 | 20/20 |
| Growth | 0/12 | 12/12 |
| Quote completions | 59/112 | 76/112 |
| False refusals | 15/144 (10.42%) | 9/144 (6.25%) |
| Correct refusals | 16/16 | 16/16 |
| Reference page among citations on answered positives | 110/129 (85.27%) | 127/135 (94.07%) |
| Page recall at 5 | 95.14% | 100% |
| Page precision at 5 | 19.03% | 20% |
| Mean reciprocal rank | 0.824 | 0.953 |
| Median / p95 milliseconds | 886 / 1844 | 1.22 / 1693 |

A completion scores if the next four reference tokens occur in the returned text. A page hit means a citation range includes the reference page. Neither measure establishes factual entailment. Page ranks use distinct pages expanded from evidence, with one gold page per probe. Exact page lookup and deterministic table answers bypass expensive inference, so median latency cannot predict live response time. BM25 alone improved from 72 to 109 matches. The later multi-step and comparison patches received focused checks and regression tests. The paired scores remain frozen.

## Failure analysis and changes

* Parsing and cleaning could reorder columns, separate units from rows or remove recurring numeric lines. The parser preserves spanning headings, follows columns and associates continuation tables with headers. The annual statement path in retrieval/statements.py binds metric labels to explicit years and units. Ambiguous rows can still fail.
* Short follow-ups need prior subjects. Independent questions now use their own scope. Changing selected documents clears stale context. Retrieval can add adjacent chunks and make one bounded reformulation when evidence fails.
* Exact wording and unscaled number checks penalized equivalent metrics and derived percentages. The claims, numeric and citation modules normalize amounts, validate operands and check row context. Calculation steps are bounded. The engine distinguishes extraction, retrieval, source insufficiency, verification and provider failures. It can retain verified sentences and now rejects a leftover list introduction by itself.
* All nine remaining completion refusals ranked the expected page first (six) or second (three). On the hash-checked originals, all nine quoted prefixes appeared with PyMuPDF sorted extraction. None appeared in native order or inside a single text block. Some combine unrelated columns or website navigation. Forcing a completion across these boundaries would be misleading. Ligatures can now match while preserving source offsets.
* A separate [32-question replay](../experiments/reliability/tasks_summary.csv) showed no aggregate improvement before the final patch. Offline generation looked for one sentence matching the entire comparison. It now chooses topical excerpts per document, and comparison answers require citations from at least two documents. The [focused replay](../experiments/reliability/cmp4.jsonl) cited both papers. This establishes coverage only. The comparison has no reference answer. The offline replay also missed three positive questions and answered an unsupported GPU-count question. The simple negative probes therefore overstate real-world refusal reliability.
* The [annual statement check](../experiments/reliability/annual.txt) refused the 2035 question, then returned 2024 total net sales of $391,035 million, operating income of $123,216 million, net income of $93,736 million and revenue growth of 2.02% on page 50 of the tested rendering. This was a local document check.

## Independent retrieval benchmarks

[Saved retrieval runs](../experiments/reliability/bench/) report passage retrieval, without generation. These samples do not cover the full datasets.

| Test sample | Queries | BM25 MRR | Hybrid MRR | Hybrid with reranking MRR | Reranked recall at 5 |
|---|---:|---:|---:|---:|---:|
| FinQA | 32 | .727 | .787 | .824 | .872 |
| QASPER | 22 | .259 | .379 | .517 | .811 |
| TAT-QA | 32 | .867 | .846 | .917 | .953 |

## Live checks and request accounting

[Raw Gemini 3.1 Flash-Lite results](../experiments/reliability/live/) cover 24 dispatched requests including retries.

* Paired text runs used five requests each for six questions each. Both returned four supported answers and two appropriate refusals on review. One question per run stopped locally. Median end-to-end time was 4.05 and 3.92 seconds. These small reused samples cannot estimate a production hallucination rate.
* Five ChartQA examples used ten requests. Relaxed accuracy went from 3/5 with OCR to 4/5 with OCR plus image input. The scorer rejected one space-separated number. The original scores are preserved.
* Four final requests covered a comparison of Sentence-BERT and DPR (one, both documents cited), BERT training corpora (two, incomplete introductory line, counted as a miss) and the RAG-Sequence NQ score (one, correct 44.0 on page 8). The introductory-line fix was tested offline. The growth outlook query was blocked locally. Its raw record shows two attempted reservations because the earlier counter incremented before checking the locked ledger. Neither went to Gemini. The harness now checks the ledger first. No additional live validation was performed.

## Reproduction and release

Use the locked environment and run `python -m pytest -q -m 'not live'` with cached models and DOCWISE_ALLOW_MODEL_DOWNLOAD=1. The complete local run on 9a5b374 passed 132 tests and skipped two live tests. Earlier test logs remain intact. Use scripts/reliability_eval.py with the matching source PDFs and scripts/reliability_report.py in a separate checkout to keep frozen results intact. Live runs require separate authorization. Browser checks use only synthetic data and local app actions. See [deployment checks](https://github.com/umang-kumar03/DocWise-AI-/actions/workflows/deployment.yml) for the rendered version and upload status.
