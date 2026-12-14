> This earlier record predates the [live pilot and model validation](live_validation.md).

# Limitations (read before quoting any number)

> **Original project record.** See [cloud validation](cloud_validation.md) for the current test run, extra PDFs, deployment status and remaining limitations.

## Evaluation
- **No live-LLM results.** No `GEMINI_API_KEY` was available in the build environment. Everything that needs the LLM
  is NOT RUN: end-to-end answer quality (EM/F1 on generated answers), faithfulness, citation accuracy of generated
  answers, ChartQA, the multimodal ablation, live Gemini tests. Exact commands are in
  `experiments/results/experiment_status.json` and `docs/CODEX_HANDOFF.md`.
- Retrieval metrics on FinQA/TAT-QA are computed over each example's own small context (sentences + table rows),
  not over a whole filing. They measure ranking quality, not open-corpus search.
- QASPER relevance uses a lexical coverage rule (a chunk "covers" a gold evidence paragraph if it contains ≥ 60 % of
  its content words). This is an approximation.
- Real-world questions (79) were drafted with LLM assistance (Claude) and their pages were verified by finding an
  anchor string in the PDF text. They were **not** verified by a human annotator. Sample sizes are small; treat
  real-world numbers as indicative.
- Real-world questions were written while reading the PDF text and each has a verbatim anchor, so their wording tends to
  overlap with the source text. This likely favours BM25 (lexical match) on the real-world set compared with questions
  written by users who have not seen the page.
- Real-world retrieval sample sizes are small (tens of questions); a difference of one question is 2–4 points.
- TAT-QA contexts contain only a table and a few paragraphs, so several methods reach the ceiling there.
- Benchmarks were sub-sampled (sizes recorded in every `__meta.json`) for CPU time reasons; seed 42.
- The sufficiency threshold was calibrated on QASPER (research papers). Its behaviour on other domains is reported
  on the real-world set but was not re-tuned per domain.

## Document processing
- Scanned PDFs need Tesseract installed (`apt install tesseract-ocr`); without it, image-only pages yield no text and
  the app says so. OCR quality on low-resolution scans, handwriting and non-English text was not evaluated.
- Table detection relies on PyMuPDF `find_tables`; borderless or complex merged-cell tables may be missed or split.
- Chart understanding requires the multimodal LLM. Values read from charts are approximate unless printed as labels.
- Encrypted/password-protected PDFs are rejected (no password prompt).
- Mostly tested on English documents.

## Application
- Not production-certified. No authentication, rate limiting, audit logging or security review. Workspace isolation is by
  random session id. Uploaded content and relevant page images are sent to the configured external LLM provider when a
  key is set.
- Reranking and BGE embeddings are CPU-heavy; large PDFs (hundreds of pages) take minutes to index on CPU.
- Conversation memory is in-process (lost on restart).
- Imported model id `gemini-3.6-flash` remains unverified; model names change — configure via
  `DOCWISE_LLM_MODEL`. Price fields in `config/model_config.yaml` must be updated before trusting cost estimates.
