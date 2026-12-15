# Routing and evidence audit · revision 8

[Public application](https://fiaezu2sbz3cud8jjk83ax.streamlit.app/) · [Frozen prompts](../experiments/routing/questions.jsonl) · [Breakdown by document, domain and task](../experiments/routing/metrics.csv) · [Raw paired outputs](../experiments/routing/) · [Earlier structure evaluation](structure.md)

## What the audit found

The baseline is d6ce6e5. No private production conversations, raw Gemini responses or hosted secret settings were available. The causes below are verified code paths or offline reproductions. They cannot attribute every individual hosted failure to one line.

| Stage | Prior behavior and effect | Revision 8 |
|---|---|---|
| Intent and language | English keyword routing checked table requests before visual intent. A chart list could enter structured projection or Markdown alignment. Hindi and Hinglish missed document summaries and entered passage search. | The shared service resolves explicit operations, language and selected documents before retrieval. Metadata and figure lists use indexed records. Up to three explicitly separated workflows can share one response with renumbered evidence. |
| Parsing and visual indexing | A vector chart often needed 25 drawing objects, even when the caption was clear. Smaller charts could disappear before embedding. | Numbered captions and graphics provide a second signal. Page flags, captions, image references and visual descriptions feed the inventory and visual chunks. Large raster images remain candidates even if they are decorative. |
| Embedding and retrieval | The default MiniLM and BM25 search combines ranks and uses a cross-encoder. Filtering the top ranked passages for images can leave no visual evidence. Generic visual prompts often lack topical keywords. | Topic-specific search retains hybrid ranking, relevance checks and bounded reformulation. Page and figure IDs and general overviews use a separate visual index. The generic route checks only the configured page budget. |
| Context and generation | A page could be detected without a clear link between its image and source marker. | The prompt identifies rendered page order and corresponding source IDs. Live graph analysis requires rendered images. An unavailable visual provider is reported. The default per-answer image limit is two. |
| Summaries | Whole-document generation already existed but was unreachable for some phrasings. Its final answer attached every contributing chunk without checking each claim. | Hierarchical map and reduce packs document chunks. Live output is screened for resolvable pages, normalized amounts and concept overlap. Unsupported lines are omitted, with source excerpts as fallback. Up to 24 groups can be sampled per document. |
| Statement and category tables | Equal scores on title and year caused ambiguity. Exact label matching overlooked grouping captions. | Ranking adds headings, units, annual columns, row density and reference penalties. Identical structures are deduplicated. A coordinate fallback looks for repeated columns under a topical heading. Conflicting candidates still require clarification. |
| Derived and generated tables | Numeric Markdown was expected to match an existing grid, even for new combinations. | Source projections check coordinates. Separate compatible rows carry their own citations. Two annual columns can produce growth using the earlier period as denominator. Generated cells must bind to their cited structured cells or a matching local prose proposition. Inventory and metadata bypass generation. |
| Frontend | Tables with duplicate headers or uneven widths could fail DataFrame construction. A count alone did not indicate coverage. | The same chat screen renders all returned rows, pads uneven rows, disambiguates columns, reports dimensions and exports complete JSON. Large collections use on-demand previews. |

The implementation uses rule-based language and task detection. It is sensitive to wording and cannot translate arbitrary queries offline. Live translation follows grounding and checks the sequence of figures, currencies and citation markers. This cannot prove semantic translation quality. Offline results retain original evidence and disclose unavailable translation. Lookup tables in production contain domain terminology, without named benchmark companies or expected financial answers.

## Evaluation design

The replay used 31 previously available PDFs across five isolated workspaces, with 225 prompts. The split was frozen before changes, with five development and 26 test documents. These are regression documents from earlier experiments, including six generated test documents, rather than a fresh unseen corpus. Of 184 test prompts, 74 were positive answer probes, 47 were negative or clarification probes, and 63 checked summary dispatch, metadata or figure inventories. The three new prompts per document use repeated templates. The source PDFs and generated grids are described in the earlier report.

Both runs used identical cached indexes, hybrid retrieval, cross-encoder reranking, offline generation and no provider calls. The shared indexes isolate routing changes. Separate parser checks below measure fresh visual detection. Later fixes to compound splitting, explicit multi-figure routing, presentation and verification received focused regression tests. Their effects are not attributed to this frozen run.

| Held-out measure | d6ce6e5 | Revision 8 candidate |
|---|---:|---:|
| Positive answer reference matches | 63/74 | 64/74 |
| Returned evidence contains reference page within first five | 97.30% | 98.65% |
| Reference page among citations on answered positives | 72/72 | 73/73 |
| Ordered integer table cells | 84/90 | 84/90 |
| All requested table values matched | 11/12 | 11/12 |
| Figure inventory contains reference pages and rows | 0/11 | 10/11 |
| Offline visual label matches | 0/6 | 0/6 |
| Hindi or Hinglish summary routed, answered and cited | 6/26 | 26/26 |
| Metadata table contains correct page count | 0/26 | 26/26 |
| False refusals | 2/74 | 1/74 |
| Correct negative outcomes including clarification | 47/47 | 47/47 |
| Unsupported answers on the negative set | 0/47 | 0/47 |
| Median / p95 response, ms | 206 / 6,937 | 4.5 / 6,998 |

Normalized text inclusion is an automated proxy. Table checks compare ordered positive integer values. The metadata test requires a table even if prose could answer. Page overlap does not verify entailment or exact source association. Summary dispatch does not assess fluency. The negative set includes a repeated false premise. A general hallucination rate, full prose completeness, human factual accuracy and live visual QA accuracy cannot be inferred. Latencies exclude ingestion and include concurrent workers. Most observed gains came from selecting the right workflow. Tail latency did not improve.

Failures include six visual-label misses, two incomplete quotation answers, one unresolved section, one partial table and an incomplete inventory on a research paper. The visual-label probes locate pages but do not interpret pixels. Synthetic visual controls showed why inventory entries are marked as candidates. On 24 generated pages the baseline flagged 6/12 charts and 6/12 controls. The new parser flagged 12/12 charts and 6/12 controls. Candidate accuracy rose from 50% to 75%, with six false positives on non-chart raster images. These figures have no independent human adjudication.

## Validation and reproduction

* [Local tests](../experiments/routing/pytest_revision8.txt) recorded 179 passes and two skipped live cases. New tests cover mixed intents, localization, chart images, inventory, captions, translations that change numbers, separate sources, calculated cells and refusal on missing figures.
* Run scripts/routing_report.py to recompute the CSV. Run scripts/visual_probe.py with a new JSON output path against each parser to repeat the chart-control experiment.
* For the full paired replay, prepare trusted workspaces replay000 through replay004 as described in scripts/structure_eval.py. The PDF hashes must match the frozen inputs. Run scripts/routing_eval.py with a new output prefix, workspace parent and shard number 0 through 4. Use the baseline source tree on PYTHONPATH for the prior run. Never load untrusted index pickles.
* The [deployment check](https://github.com/umang-kumar03/DocWise-AI-/actions/workflows/deployment.yml) uses an original text grid with no visual trigger. It checks the running engine marker, upload, clarification, reordered cells, metadata, table export control and extraction. Live Gemini reasoning and translation are outside this check. No additional Gemini authorization was received.

## Additional document checks

The [supplemental smoke test](../experiments/routing/supplement.jsonl) covered two full SEC filings, a Git reference sheet, an introductory machine learning reading, a business report and a regulatory report. These are cached public files outside the paired results. They were parsed with keyword retrieval and a mock provider, without OCR. All six indexed. Candidate counts on image-heavy documents can be high. For example, the detector returned 75 candidates on the 75-page banking report. These are review candidates, not a verified count of graphs.

A complete-statement request returned 21 verified annual rows on page 79 of the 238-page Lyft document. The original trial on the 307-page Uber document found competing tables and requested clarification. Investigation showed that report notes with a title reference could score highly enough to suppress coordinate extraction. Revision 8 compares annual coordinates every time a statement title is requested, ranks standalone opening titles higher than references, and penalizes header rows containing separated currency symbols. Different equally supported statements still require clarification. These two filings were used for diagnosis and cannot be counted as independent tests.

The revision 8 retest selected page 79 for [Lyft](../experiments/routing/statement_lyft.jsonl) and page 77 for [Uber](../experiments/routing/statement_uber.jsonl). Both PDF pages were independently checked for the consolidated statement heading. The Uber coordinate candidate scored 27 versus 18 for the grid with malformed headers. Each result included 21 aligned rows, marked partial. Neither output establishes perfect recovery of every line, accounting qualification or footnote. The trace records the candidates, selected page and row count. The separate revision 7 paired run is preserved without rescoring.
