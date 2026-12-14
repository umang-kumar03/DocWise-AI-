# DocWise validation update

## What ran

Gemini model discovery succeeded. The configured gemini-3.6-flash returned HTTP 503 under high demand. With DOCWISE_LLM_MODEL=gemini-3.1-flash-lite, text generation and a visual number check (240) passed. Both live tests passed with BM25 and reranking disabled. The default configuration is unchanged.

The initial local full suite recorded 53 passes, 19 failures and six setup errors. The local network blocked model downloads and the default Gemini model was unavailable. After fixes, 56 offline checks and a separate group of 14 keyword-mode checks passed locally. These groups overlap. Streamlit AppTest also opened the pilot results successfully.

[GitHub Actions](https://github.com/umang-kumar03/DocWise-AI-/actions/runs/49331160117) passed the non-live test step with pretrained models enabled on 3da181f. Nine notebooks ran locally. [Notebook execution on GitHub](https://github.com/umang-kumar03/DocWise-AI-/actions/runs/49330178283) completed 04–06 with pretrained models even though that earlier run had test failures. Artifact downloads were blocked locally, so those three files retain their supplied outputs. These runs used Jupyter kernels outside Colab.

## Benchmark scope

Seven recovered PDFs brought the validation corpus to 21 matching page counts and SHA-256 hashes. QASPER BM25 retrieval used 80 papers per split, seed 42, without answerability scoring. Development Recall@5 was 0.4832 and MRR was 0.3281 across 251 queries. Test Recall@5 was 0.4845 and MRR was 0.3687 across 236 queries.

The Gemini pilot used BM25, approximate tokenization and up to two page images on demand. OCR, ingestion-time image descriptions, dense retrieval, reranking and the learned gate were disabled. Benchmark runs began on 2e401b2 before the small-index keyword fixes. The pilot ledger reached 88 request attempts including retries, interrupted work and judging. Live tests used part of the separate remaining allowance. No further calls are scheduled.

| Primary set | Attempted | Errors | Answered positives | Page hits among answers | Correct refusals | Mean token F1 on completed positives |
|---|---:|---:|---:|---:|---:|---:|
| Additional AI-drafted cases | 15 | 1 | 8/8 | 8/8 | 6/6 | 0.268 |
| Original test subset | 22 of 27 | 2 | 16/17 | 15/16 | 3/3 | 0.200 |

Errors are excluded from scores. A page hit measures whether a citation range contains the reference page. It cannot establish factual support. The same model judged 23 responses using limited excerpts. There was no human review. Four additional comparison rows yielded only one usable image/text pair, too few for a conclusion.

Regenerate the summary offline with `python scripts/summarize_limited_eval.py experiments/cloud/live/results.jsonl`. [Per-query data and logs](../experiments/cloud/) and [pilot metrics](../experiments/results/limited_live.json) are separate from the original benchmark tables.

## Remaining work

Full hybrid generation, judging, multimodal comparisons and the 300-item ChartQA evaluation require more data access and an approved API budget. The local Hugging Face CDN request returned 403. Streamlit Community Cloud deployment still requires interactive access and host-side secret configuration. No public deployment has been verified.
