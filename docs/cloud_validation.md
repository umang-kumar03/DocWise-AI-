> This earlier record predates the [live pilot and model validation](live_validation.md).

# DocWise AI validation · 14 December 2026

The [public repository](https://github.com/umang-kumar03/DocWise-AI-) preserves the supplied project at commit 0329aea. The original [evaluation tables](evaluation_report.md) include experiments run before this cloud session. The [new outputs](../experiments/cloud/) are separate. No Gemini calls were made. There is no verified public Streamlit deployment.

## Reproduce the local demo

Use Linux x86-64 and Python 3.12.14. The CPU installation script uses a dedicated virtual environment and [package constraints](../constraints-cloud.txt). PyMuPDF 1.26.7 avoids the automatic layout dependencies pulled in by version 2.2. Tesseract is optional for scanned pages.

```bash
bash scripts/install_cpu.sh
source .venv/bin/activate
python -m pytest -q -rs
export DOCWISE_RETRIEVAL_MODE=bm25 DOCWISE_RERANK=false DOCWISE_LLM_PROVIDER=mock HF_HUB_OFFLINE=1
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
# Optional, from a separate shell with the same environment
python -m uvicorn backend.main:app --port 8010
```

Streamlit uses the shared service in-process by default. Set DOCWISE_API_URL to the backend origin for HTTP mode. The offline demo extracts existing text, so it can miss paraphrases or quote irrelevant passages. Without a reranker the logit gate is inactive. For normal hybrid operation start a fresh shell without the four overrides and allow downloads of the three [configured models](../config/model_config.yaml). Only the selected encoder and reranker are needed at runtime. BGE is an experimental alternative. Use DOCWISE_ALLOW_MODEL_DOWNLOAD=1 when running the model tests with network access.

## What ran

- Baseline pytest had 43 passing tests and 28 skips. The [final run](../experiments/cloud/pytest.txt) had 50 passes, 0 failures and 28 skips. The unavailable weights account for 26 skips and the missing key accounts for two. The offline CI selection passed 50 tests. [GitHub Actions verification](https://github.com/umang-kumar03/DocWise-AI-/actions/runs/49325330515).
- Headless Chromium uploaded a three-page synthetic PDF, retrieved the 120-employee passage, opened evidence and requested a page preview, refused an Iceland question and opened evaluation. [Screenshots](screenshots/) prefixed cloud_ show local execution. A separate HTTP client checked upload, indexing, a page-one citation, PNG rendering and removal through Uvicorn. TestClient covered additional schema, duplicate, workspace, reprocessing, summary, comparison, table, graph, evidence and error paths. Route checks alone cannot verify generated answer quality.
- All 12 notebooks passed format validation. Local kernel execution succeeded for 00–03 and 07–11 in offline mode. Notebook 10 required a longer cell timeout and OCR disabled. It indexed five bundled PDFs covering 327 pages. Notebooks 04–06 need Hugging Face downloads and retain original outputs. No hosted Colab runtime was used.
- New pytest checks cover unsupported claims, signed numbers, daily and session request budgets, mocked retries, log redaction and the offline API. Gitleaks 8.30.1 scanned the Git history with redaction before publication.
- A single mock dry run of the original E2E test split refused answerable question rw_013. This is a failure on that example. The original 79 questions remain AI-assisted and lack human verification.

## Reproduced component benchmarks

BM25 only, seed 42, 300 examples per row. Recall at five measures the fraction of gold evidence items retrieved. Candidate lists are local to each example. These experiments exclude PDF parsing and generation.

| Dataset | Split | Recall@5 | MRR | nDCG@5 |
|---|---|---:|---:|---:|
| FinQA | dev | .8425 | .7334 | .7206 |
| FinQA | test | .7997 | .7523 | .7100 |
| TAT-QA | dev | .9206 | .8976 | .8672 |
| TAT-QA | test | .9108 | .8815 | .8501 |

Running the supplied gold arithmetic programs gave 97.50% on FinQA dev (881), 98.51% on test (1,140), 95.68% on TAT-QA dev (718) and 97.57% on test (699). These scores measure calculator execution only. See [parse errors and counts](../experiments/cloud/calculator_validation__summary.csv).

Run the following in a disposable copy because the original benchmark runner replaces files under experiments/results. Set the dataset directory outside the repository.

```bash
python scripts/download_datasets.py --only finqa tatqa
for dataset in finqa tatqa; do
  for split in dev test; do
    python scripts/run_benchmarks.py "$dataset-retrieval" --methods bm25 --split "$split" --n 300
  done
done
python scripts/run_benchmarks.py calculator
python scripts/audit_gate.py
python scripts/extra_documents.py
python scripts/extra_eval.py
```

## Refusals and source checks

[Archived QASPER logits](../experiments/results/gate_replay.json) allowed a threshold replay without reloading models. The alternative maximized correct refusals on development data while retaining at least 80% of answerable queries. Ties favored fewer false refusals. The known test set was used only for comparison.

| Split | Gate | Correct refusals | False refusals |
|---|---:|---:|---:|
| Dev | −5.43 | 3/18 | 25/256 |
| Dev | −2.96 | 9/18 | 47/256 |
| Test | −5.43 | 3/14 | 26/239 |
| Test | −2.96 | 6/14 | 51/239 |

The stricter gate lost 25 answerable cases to avoid three additional unsupported answers on test. Keep −5.43 by default. A high relevance logit cannot establish that the requested fact is present. The revised QA path withholds answers without a valid source and checks for unsupported numbers in cited plain text. It warns on weak lexical support. Images, calculations, paraphrases, negation and uncited clauses still need human review. There is no measured live hallucination rate.

The [additional collection](../data/manifests/additional.csv) contains 21 checksum-verified URL-only PDFs, including two company filings, course material, system cards, policy documents and announcements. Eighteen are hosted in the OpenAI Cookbook repository. This sample is skewed toward technology, lacks Indian sources and falls short of the requested finance and banking mix. All 21 original source refreshes returned proxy denials. The original 14 bundled files remain available.

The [15 new questions](../data/evaluation_questions/additional.jsonl) use seven new PDFs. An AI authored them and the script checked positive text anchors against page text. No human adjudication occurred. [BM25 extractive results](../experiments/results/extra_bm25.json) matched answer substrings and included the expected page within the correct document's cited range on 8/8 positives. There were 0/8 false refusals and 5/7 correct refusals. The two misses returned irrelevant quotes about Alan Turing and Stargate. Across ten returned answers, eight had matching evidence by this proxy. The sample is small, source wording overlaps, and multi-page ranges can inflate this measure. It cannot establish Gemini citation accuracy or be directly compared to QASPER.

## Deployment and pending verification

For a limited Streamlit Community Cloud demonstration use the public repository, main branch, app.py and Python 3.12. Omit personal keys. The app can run offline. Configure DOCWISE_LLM_PROVIDER as mock, DOCWISE_RETRIEVAL_MODE as bm25 and DOCWISE_RERANK as false in the deployment environment. Only use non-sensitive PDFs. Community Cloud access returned HTTP 403 here, so installation, memory limits, cold start, browser compatibility and public access on that host remain unverified.

For private live testing put GEMINI_API_KEY in the cloud environment's personal secrets or Streamlit's private app secrets. The configured model ID needs verification against Google's current model list. Run python scripts/check_gemini.py for one text and one image request, then python -m pytest -q -m live. Verify pricing and quota first. Cost fields are unset. Limit any further pilot to a few examples and obtain approval for significant spend.

A full plan includes 300 ChartQA images, 46 dev and 27 test questions, up to 73 judge requests, 10 paired visual-arm and 46 paired reranking-arm answer opportunities. Refusals can reduce calls. Visual ingestion, calculation planning and retries add requests. Token totals, price, model RAM and runtime remain unknown. Six [pending experiments](../experiments/results/experiment_status.json) remain unrun. QASPER, ChartQA and pretrained downloads received proxy denials. No paid hosting was started.

The Gemini client defaults to 30 attempts per provider instance and 100 per UTC day per process, configurable with DOCWISE_SESSION_CALLS and DOCWISE_DAILY_CALLS. Restarts and replicas reset or multiply these counters. They cannot enforce a global spending ceiling. The default demo needs no key. Never expose the unauthenticated API directly. Workspace IDs are bearer identifiers. Remove documents after use. There is no guaranteed expiry of abandoned sessions. Live requests may transmit text and page images to Google. Scans, handwriting, complex equations, multilingual text, encrypted PDFs and ambiguous charts need separate validation.
