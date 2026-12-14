# Dataset documentation

> **Original project record.** See [cloud validation](cloud_validation.md) for the current test run, extra PDFs, deployment status and remaining limitations.

Nothing here was used to **train** or **fine-tune** a model. Benchmarks and real-world PDFs are used only to
*evaluate* and to *select/calibrate* configuration values (chunking, retrieval method, sufficiency threshold) on
**dev** splits; final numbers are reported on held-out **test** splits.

## 1. Public benchmarks (downloaded by `scripts/download_datasets.py`, not bundled)

| Dataset | Official source | License | Splits used | What we evaluate | Conversion |
|---|---|---|---|---|---|
| FinQA | github.com/czyssrs/FinQA `dataset/{dev,test}.json` | MIT | dev (tuning), test (report) | evidence retrieval over pre/post text sentences + table rows (gold = `qa.gold_inds`); calculator correctness by executing gold `program` | table rows → `"row | header: value"` text |
| TAT-QA | github.com/NExTplusplus/TAT-QA `dataset_raw/` | CC BY 4.0 | dev, test_gold | retrieval of relevant paragraphs/table (gold = `rel_paragraphs` + table when `answer_from` ∈ table, table-text); arithmetic answers by evaluating `derivation` with the safe evaluator | table → one text unit |
| QASPER v0.3 | allenai S3 `qasper-{dev,test}-v0.3.json` | CC BY 4.0 | dev, test | long-document retrieval with gold evidence paragraphs; answerable vs unanswerable (gate calibration) | sections → headings + paragraphs in a pseudo `ParsedDocument` so the real chunkers run |
| ChartQA | HF `HuggingFaceM4/ChartQA` parquet (val/test) | GPL-3.0 (original repo) | test | chart QA with relaxed accuracy (±5 %) | none — **NOT RUN** (needs Gemini) |

Schemas were checked against the downloaded files (keys used by the loaders: FinQA `pre_text, post_text, table, qa.{question, program, exe_ans, gold_inds}`;
TAT-QA `table.table, paragraphs[{order,text}], questions[{uid, question, answer, answer_type, answer_from, rel_paragraphs, derivation, scale}]`;
QASPER `{paper_id: {title, full_text[{section_name, paragraphs}], qas[{question, question_id, answers[{answer{unanswerable, extractive_spans, free_form_answer, yes_no, evidence}}]}]}}`;
ChartQA `image, query, label, human_or_machine`).

Sub-sampling: every experiment writes its sample size, split and seed (42) into `experiments/results/<name>__meta.json`.
QASPER answerability: a question is *unanswerable* only when all annotators marked it so; *answerable* when all gave an
answer; mixed cases are excluded from the gate calibration.

## 2. Real-world PDFs (21) — `data/manifests/real_world_pdfs.csv`

5 finance, 5 research, 3 education, 3 banking/regulatory, 3 business/economics, 2 general. 13 dev / 8 test documents
(split by document so test PDFs are unseen during configuration). `scripts/download_documents.py` downloads them,
verifies they open, counts pages, computes SHA-256 and writes `real_world_pdfs_status.csv`.

Redistribution: only documents with a clearly permissive status (US federal government works, CC BY 3.0 IGO,
CC BY-NC-SA 4.0 with attribution) are copied into `data/sample_documents/`. arXiv papers and two Reserve-Bank
financial statements are **URL-only** (download them yourself). Several originally planned sources (company annual
report, RBI, NCERT, FDIC, one Census path) refused automated download (bot checks / 403 / TLS) and are listed in
`optional_unreachable_pdfs.csv`; they were replaced by reachable public documents of the same domain. Because of that,
the corpus is US-government-heavy; Indian documents were not evaluated.

## 3. Real-world evaluation questions — `data/evaluation_questions/realworld_questions.jsonl`

79 questions: 73 single-document (dev 46 = 40 answerable + 6 unanswerable; test 27 = 23 + 4) and 6 multi-document
comparison questions. Fields: `question_id, doc_id, domain, split, question, expected_answer, question_category,
answerable, supporting_pages, supporting_evidence, annotation`.

**How they were made (disclosure):** questions and expected answers were drafted with LLM assistance (Claude) while
reading the extracted text of each PDF. For every answerable question an exact *anchor* string from the PDF was
recorded; `scripts/prepare_eval_questions.py` searched the PDF text for the anchor and wrote the page numbers it was
found on as `supporting_pages`. All anchors were found. Unanswerable questions ask about plausible but absent facts.
The set was **not verified by a human annotator**. Multi-document questions have no reference answer and are only
usable with an LLM judge (NOT RUN).

## 4. Synthetic documents

`tests/fixtures/make_synthetic_pdfs.py` generates small PDFs (annual-report-like table, policy wording, chart page,
encrypted file, corrupted file, scanned-style page) **for unit/integration tests only**. They are never used for
reported metrics.
