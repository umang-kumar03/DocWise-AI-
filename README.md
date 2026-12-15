# DocWise AI — General-Purpose Multimodal Document Intelligence using Hybrid RAG

Upload PDFs — financial reports, research papers, lecture notes, policies, manuals, regulatory reports — and work
with them in one chat: grounded Q&A with page citations, short/detailed/executive/section summaries, multi-PDF
comparison tables, table extraction, chart analysis (multimodal LLM) and safe numerical calculations. When the
evidence check fails, DocWise responds:

> The uploaded documents do not contain sufficient information to answer this question reliably.

No model is trained or fine-tuned. Pretrained encoders, a cross-encoder and Gemini Flash are used for inference only.

**Validation status** · [Live validation](docs/live_validation.md) · [Offline test log](experiments/cloud/pytest_offline.txt) · [Offline CI](https://github.com/umang-kumar03/DocWise-AI-/actions) · [Interview guide](docs/interview_preparation.md)

The local Streamlit and FastAPI demos work with keyword retrieval and extractive answers. Gemini 3.1 Flash-Lite passed text and image checks. A limited BM25 pilot completed 34 of 37 primary cases. [Open DocWise AI](https://fiaezu2sbz3cud8jjk83ax.streamlit.app/) · [Reliability results and limitations](docs/reliability.md). New PDFs are parsed and indexed using frozen models. The index changes with each upload while model weights stay fixed.

![Local Streamlit demo showing a quoted answer from a synthetic report](docs/screenshots/cloud_answer.png)

[Supporting evidence](docs/screenshots/cloud_evidence.png) · [Refusal example](docs/screenshots/cloud_refusal.png) · [Evaluation workspace](docs/screenshots/cloud_evaluation.png)

## Problem
Long PDFs mix prose, tables and charts. Keyword search misses paraphrases, embeddings miss exact numbers, LLMs alone
hallucinate figures and citations. DocWise combines lexical + semantic retrieval, reranking, an evidence-sufficiency
gate, a deterministic calculator and citation verification to help readers trace claims to their source pages.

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

**Pending for the full hybrid configuration** — generated-answer accuracy, faithfulness, citation accuracy of generated answers, ChartQA, multimodal ablation, token cost. Commands: `experiments/results/experiment_status.json`.

Findings worth knowing: raw Recall@5 favours big chunks, so chunking was chosen on budget-matched recall (recursive-256 best at equal context); the cross-encoder helped on long documents (QASPER, real PDFs) but not on FinQA's short candidate lists; BM25 is very strong on the real-world set, whose questions share wording with the text.
<!-- RESULTS:END -->

## Verified offline demo on Linux

Use Python 3.12. From the project root run

```bash
bash scripts/install_cpu.sh
source .venv/bin/activate
DOCWISE_RETRIEVAL_MODE=bm25 DOCWISE_RERANK=false DOCWISE_LLM_PROVIDER=mock python -m streamlit run app.py
```

The [independent check](experiments/results/extra_bm25.json) used 15 AI-authored questions across seven new documents. The extractive demo returned the expected phrase and a citation covering the gold page for 8/8 answerable queries. It correctly refused 5/7 unanswerable queries. This small sample uses literal phrase overlap. See the [additional manifest](data/manifests/additional.csv) for 21 URL-only sources and the [new financial benchmark runs](experiments/cloud/) for component metrics.

## Quick start (local hybrid mode)
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                      # add GEMINI_API_KEY (optional)
streamlit run app.py
```
Without `GEMINI_API_KEY` the app runs in a clearly labelled **offline extractive mode**: retrieval, citations,
the reranker gate and tables remain available with cached weights. Calculation planning, generated prose and chart interpretation require a live provider.

FastAPI: `uvicorn backend.main:app --port 8000` (docs at `/docs`). Streamlit against the API:
`DOCWISE_API_URL=http://localhost:8000 streamlit run app.py`.

## Google Colab
Upload `DocWise_AI_Final_Verified_Project.zip` to `/content` and open any notebook in `notebooks/`. The first cell unzips
the project and installs requirements. Each code cell has a Hinglish explanation. Open the notebooks in Colab below.

- [00 Master Overview](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/00_Master_Overview.ipynb)
- [01 Data Collection](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/01_Data_Collection.ipynb)
- [02 PDF Processing](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/02_PDF_Processing.ipynb)
- [03 Chunking Experiments](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/03_Chunking_Experiments.ipynb)
- [04 Embedding Experiments](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/04_Embedding_Experiments.ipynb)
- [05 Retrieval Experiments](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/05_Retrieval_Experiments.ipynb)
- [06 Reranking Experiments](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/06_Reranking_Experiments.ipynb)
- [07 Multimodal Graph Table Understanding](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/07_Multimodal_Graph_Table_Understanding.ipynb)
- [08 Numerical Reasoning](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/08_Numerical_Reasoning.ipynb)
- [09 Benchmark Evaluation](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/09_Benchmark_Evaluation.ipynb)
- [10 Unseen PDF Testing](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/10_Unseen_PDF_Testing.ipynb)
- [11 Final Application](https://colab.research.google.com/github/umang-kumar03/DocWise-AI-/blob/main/notebooks/11_Final_Application.ipynb)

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
- Document content is treated as untrusted data (wrapped in source tags; the prompt directs the model to ignore embedded instructions).
- No API keys in code; `.env` is git-ignored. No `eval`/`exec` on model output.
- The API lacks authentication. Gemini attempt budgets are process-local. Keep the API private.

## Limitations
See [docs/limitations.md](docs/limitations.md). Most important: no live-LLM experiment was run in the build
environment, real-world questions are not human-verified, and the gate threshold was calibrated on research papers.

## Deployment
See [cloud setup and usage limits](docs/cloud_validation.md). The optional `Dockerfile` was written but **not built or tested**.

## Future work
Live Gemini evaluation (answers, faithfulness, ChartQA, multimodal ablation); human verification of the real-world
question set; Indian-domain documents (RBI, NCERT, company annual reports) once accessible; layout-aware table
models for borderless tables; per-domain gate calibration; persistent conversation store and authentication.

## Screenshots
Real app, offline mode (no API key), taken with a headless browser: `docs/screenshots/` — empty state, documents loaded,
grounded answer with citation, refusal on an out-of-scope question, evidence panel, extractive summary, evaluation panel.
