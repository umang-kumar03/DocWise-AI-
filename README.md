# DocWise AI — General-Purpose Multimodal Document Intelligence using Hybrid RAG

Upload any PDFs — financial reports, research papers, lecture notes, policies, manuals, regulatory reports — and work
with them in one chat: grounded Q&A with page citations, short/detailed/executive/section summaries, multi-PDF
comparison tables, table extraction, chart analysis (multimodal LLM) and safe numerical calculations. When the
documents do not support an answer, DocWise says:

> The uploaded documents do not contain sufficient information to answer this question reliably.

No model is trained or fine-tuned. Pretrained encoders, a cross-encoder and Gemini Flash are used for inference only.

## Problem
Long PDFs mix prose, tables and charts. Keyword search misses paraphrases, embeddings miss exact numbers, LLMs alone
hallucinate figures and citations. DocWise combines lexical + semantic retrieval, reranking, an evidence-sufficiency
gate, a deterministic calculator and citation verification so that every answer is traceable to a page.

## Features
- Multi-PDF upload with validation (type, size, page limit, encrypted, corrupted), SHA-256 duplicate detection,
  per-document status/progress, selection and removal; session-isolated workspaces.
- Text, table (PyMuPDF `find_tables`), image/chart page detection, OCR fallback (Tesseract, when installed),
  header/footer cleaning.
- Hybrid retrieval: BM25 + dense (MiniLM or BGE) fused by Reciprocal Rank Fusion, cross-encoder reranking.
- Grounded answers with `[S#]` citations (document + page), collapsible evidence and a technical view.
- Summaries (short, detailed, executive, key findings, chapter/section), hierarchical map-reduce for long documents.
- Comparison across documents with per-document citations.
- Safe calculator: % change, growth, CAGR, sum, average, difference, ratio, margin, max/min, median, std-dev; every
  operand must be found in the cited evidence (unit-aware); formula and calculation are shown. No `eval`/`exec`.
- Chart analysis: visual pages are sent as images to the multimodal LLM with exact-vs-approximate value rules.
- Follow-up questions (conversation-aware query rewriting), per-session conversation isolation.
- Streamlit single-workspace UI (layout A) + FastAPI backend sharing one core.

## Architecture
```
upload → validate → parse (text/tables/visual/OCR) → clean → chunk (recursive, tables, visuals)
       → embed (MiniLM/BGE) → FAISS IndexFlatIP + BM25
question → (rewrite follow-up) → dense top-30 + BM25 top-30 → RRF(k=60) → cross-encoder top-20 → top-6
        → sufficiency gate → [calculator] → [page images] → Gemini Flash → citation verification → answer
```
Details: [docs/architecture.md](docs/architecture.md).

## Models
| Role | Model | Notes |
|---|---|---|
| Dense embeddings (default) | `sentence-transformers/all-MiniLM-L6-v2` | 384-d, 256 word-piece limit |
| Dense embeddings (alt.) | `BAAI/bge-base-en-v1.5` | 768-d, 512 limit, query instruction prefix |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | relevance logits (not probabilities) |
| LLM | Gemini Flash via `google-genai` (`gemini-3.6-flash`, configurable) | text + images; provider interface allows others |

## Datasets
FinQA, TAT-QA, QASPER (run), ChartQA (downloaded, evaluation NOT RUN — needs Gemini) and 21 real-world public PDFs
across 6 domains with 79 evaluation questions (LLM-assisted, anchor-verified, not human-verified).
See [docs/dataset_documentation.md](docs/dataset_documentation.md).

<!-- RESULTS:START -->
## Results (offline retrieval experiments; held-out test splits)

Configuration was chosen on dev splits only (`experiments/results/final_configuration.json`). Full tables: [docs/evaluation_report.md](docs/evaluation_report.md). Nothing below involves the LLM.

| Test set | n | BM25 R@5 | MiniLM R@5 | Hybrid (MiniLM) R@5 | Hybrid + rerank R@5 | Hybrid + rerank MRR |
|---|---|---|---|---|---|---|
| QASPER (research papers) | 236 | 0.485 | 0.530 | 0.553 | 0.669 | 0.504 |
| FinQA (financial facts) | 500 | 0.808 | 0.783 | 0.810 | 0.798 | 0.741 |
| TAT-QA (table + text) | 500 | 0.923 | 0.978 | 0.984 | 0.982 | 0.903 |
| Real-world unseen PDFs (Hit@5) | 23 | 0.957 | 0.739 | 0.870 | 0.913 | 0.775 |

Safe calculator executing gold programs: FinQA dev 97.5% (n=881); FinQA test 98.5% (n=1140); TAT-QA dev 95.7% (n=718); TAT-QA test 97.6% (n=699) — validates the calculator only.

Unanswerable gate (threshold -5.43 chosen on QASPER dev to keep ≥ 90 % of answerable questions): QASPER test keeps 89.1% of answerable and refuses 3/14 unanswerable (AUC 0.65) — a weak signal on research-paper questions; see the report for real-world sets.

**Not run (needs `GEMINI_API_KEY`):** generated-answer accuracy, faithfulness, citation accuracy of generated answers, ChartQA, multimodal ablation, token cost. Commands: `experiments/results/experiment_status.json`.

Findings worth knowing: raw Recall@5 favours big chunks, so chunking was chosen on budget-matched recall (recursive-256 best at equal context); the cross-encoder helped on long documents (QASPER, real PDFs) but not on FinQA's short candidate lists; BM25 is very strong on the real-world set, whose questions share wording with the text.
<!-- RESULTS:END -->

## Quick start (local)
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                      # add GEMINI_API_KEY (optional)
streamlit run app.py
```
Without `GEMINI_API_KEY` the app runs in a clearly labelled **offline extractive mode**: retrieval, citations,
refusal gate, tables and calculator work; generated prose answers and chart reading need the key.

FastAPI: `uvicorn backend.main:app --port 8000` (docs at `/docs`). Streamlit against the API:
`DOCWISE_API_URL=http://localhost:8000 streamlit run app.py`.

## Google Colab
Upload `DocWise_AI_Complete_Project.zip` to `/content` and open any notebook in `notebooks/`. The first cell unzips
the project and installs requirements. Notebooks (Hinglish explanations before every code cell):
`00_Master_Overview` · `01_Data_Collection` · `02_PDF_Processing` · `03_Chunking_Experiments` ·
`04_Embedding_Experiments` · `05_Retrieval_Experiments` · `06_Reranking_Experiments` ·
`07_Multimodal_Graph_Table_Understanding` · `08_Numerical_Reasoning` · `09_Benchmark_Evaluation` ·
`10_Unseen_PDF_Testing` · `11_Final_Application`.

## Reproducing experiments
```bash
python scripts/download_datasets.py            # FinQA, TAT-QA, QASPER, ChartQA → ~/.docwise/datasets
python scripts/download_documents.py           # 21 real-world PDFs → ~/.docwise/pdfs
python scripts/run_benchmarks.py qasper-chunking --split dev --n-papers 60
python scripts/run_benchmarks.py qasper-retrieval --split dev  --n-papers 80   # also calibrates the gate
python scripts/run_benchmarks.py qasper-retrieval --split test --n-papers 80
python scripts/run_benchmarks.py finqa-retrieval --split test --n 500
python scripts/run_benchmarks.py tatqa-retrieval --split test --n 500
python scripts/run_benchmarks.py calculator
python scripts/run_realworld_eval.py --split dev --chunking-sweep
python scripts/run_realworld_eval.py --split test
python scripts/finalize_results.py
# need GEMINI_API_KEY:
python scripts/run_benchmarks.py chartqa --split test --n 300
python scripts/run_e2e_eval.py --split test --judge
python scripts/run_ablation_study.py multimodal --split test
```

## Testing
```bash
pip install -r requirements-dev.txt
python -m pytest -q                 # unit + integration + 12 end-to-end workflows (LLM mocked)
python -m pytest -q -m live         # live Gemini tests (need GEMINI_API_KEY)
```
Mocked tests verify the pipeline logic; they do **not** prove live Gemini behaviour.
See [docs/test_report.md](docs/test_report.md).

## Project structure
```
app.py                     Streamlit UI          backend/        FastAPI app, routes, schemas
src/docwise/               core package (ingestion, preprocessing, chunking, embeddings, indexing, retrieval,
                           reranking, generation, reasoning, citations, multimodal, storage, pipeline, evaluation)
config/                    settings.yaml, model_config.yaml
scripts/                   downloads, benchmarks, real-world eval, e2e eval, ablations, finalize
notebooks/                 Colab notebooks 00–11 (+ _build generators)
experiments/results|plots  saved metrics (CSV/JSON) and plots
data/                      manifests, redistributable sample PDFs, evaluation questions
tests/                     unit, integration, end_to_end, fixtures (synthetic PDFs, tests only)
docs/                      architecture, methodology, datasets, evaluation report, limitations, interview prep, Codex handoff
ui_mockups/                the three layout options (A chosen)
```

## Privacy and security
- Document text and, for chart questions, page images are sent to the configured LLM provider (Google Gemini) when
  a key is set. Do not upload confidential documents unless that is acceptable.
- Document content is treated as untrusted data (wrapped in source tags; instructions inside documents are ignored).
- No API keys in code; `.env` is git-ignored. No `eval`/`exec` on model output.
- Not production-certified: no authentication, rate limiting or security audit.

## Limitations
See [docs/limitations.md](docs/limitations.md). Most important: no live-LLM experiment was run in the build
environment, real-world questions are not human-verified, and the gate threshold was calibrated on research papers.

## Deployment
Not deployed by the author's assistant. Step-by-step notes for GitHub + Streamlit Community Cloud are in
[docs/CODEX_HANDOFF.md](docs/CODEX_HANDOFF.md). The optional `Dockerfile` was written but **not built or tested**.

## Future work
Live Gemini evaluation (answers, faithfulness, ChartQA, multimodal ablation); human verification of the real-world
question set; Indian-domain documents (RBI, NCERT, company annual reports) once accessible; layout-aware table
models for borderless tables; per-domain gate calibration; persistent conversation store and authentication.

## Screenshots
Real app, offline mode (no API key), taken with a headless browser: `docs/screenshots/` — empty state, documents loaded,
grounded answer with citation, refusal on an out-of-scope question, evidence panel, extractive summary, evaluation panel.
