# DocWise AI — Architecture

DocWise AI is a single-process Python application with two front doors (Streamlit UI and FastAPI) over one shared core
(`src/docwise`). There is no agent framework, no LangGraph, no knowledge graph and no model training.

## Component diagram

```
                 ┌──────────────────────────┐        ┌──────────────────────────┐
                 │  Streamlit app (app.py)  │        │ FastAPI (backend/main.py)│
                 │  frontend/client.py      │──HTTP─▶│  /api/v1/*  X-Workspace-Id│
                 │  LocalClient | ApiClient │        └────────────┬─────────────┘
                 └────────────┬─────────────┘                     │
                              │ in-process (default)              │
                              ▼                                   ▼
                       ┌──────────────────────────────────────────────────┐
                       │ pipeline/service.py  DocWiseService (chat router) │
                       │ pipeline/engine.py   DocWiseEngine                │
                       └───────┬───────────────┬──────────────┬────────────┘
                               │               │              │
          storage/workspace.py │   retrieval/  │  generation/ │  reasoning/numeric.py
          (per-session docs,   │   reranking/  │  llm.py      │  citations/verify.py
           indexes, manifest)  │               │  prompts.py  │  multimodal/visual.py
                               ▼               ▼              ▼
 ingestion/validator.py → ingestion/pdf_parser.py → preprocessing/cleaner.py, tables.py
 → chunking/chunkers.py → embeddings/encoder.py → indexing/indexes.py (FAISS IndexFlatIP + BM25)
```

## Request flow: a question

1. **Routing** – `DocWiseService.chat` sends the message to QA / summarize / compare / graph / tables
   (action chips set this explicitly; free text is routed by keyword rules in `DocWiseEngine.route`).
2. **Follow-up rewrite** – if the conversation has history and the LLM is live, the question is rewritten into a
   stand-alone query (`REWRITE` prompt). Conversations are keyed by session + conversation id.
3. **Hybrid retrieval** (`HybridRetriever.retrieve`) – dense top-30 (MiniLM or BGE, FAISS inner product on normalised
   vectors) + BM25 top-30 → Reciprocal Rank Fusion (k = 60) → cross-encoder rerank of the top 20 → final 6.
   Retrieval can be restricted to the documents the user selected (mask over the FAISS index).
4. **Evidence-sufficiency gate** – if the highest cross-encoder logit is below the calibrated threshold, the engine
   returns exactly *"The uploaded documents do not contain sufficient information to answer this question reliably."*
   without calling the LLM. The threshold is a relevance cut-off calibrated on QASPER dev, **not** a probability.
5. **Calculation path** – for numeric questions the LLM returns a JSON plan (operation + operands + source ids);
   `reasoning/numeric.calculate` runs a predefined function, verifies each operand appears in its cited source
   (unit-aware: %, thousand/lakh/million/crore/billion), and produces formula + calculation text.
   No `eval`/`exec`; free arithmetic uses an AST whitelist.
6. **Visual pages** – if retrieved evidence comes from a page flagged as chart/figure-heavy, up to
   `max_visual_pages_per_answer` page images are rendered and sent with the prompt (live LLM only).
7. **Generation** – Gemini Flash (configurable) with a system prompt that treats document text as untrusted data
   inside `<source id="S#">` tags and requires `[S#]` citations.
8. **Citation verification** – citations referring to unknown source ids are removed; cited sources are checked for
   lexical support; warnings are attached. The UI shows citations and a collapsible evidence panel.

## Document flow: upload

`validator` (extension, magic bytes, size, encryption, page count, corruption) → SHA-256 dedupe →
`PDFParser` (PyMuPDF text dict with font sizes → heading flags, `find_tables`, image/drawing stats → visual flag,
OCR via Tesseract for pages with no text layer when Tesseract is installed) → `clean_document` (repeated
header/footer removal, de-hyphenation, page-label removal) → chunking (structure-aware recursive text chunks,
table row-group chunks with headers repeated, visual description chunks when a live LLM analysed charts) →
embeddings → FAISS + BM25 rebuild for the workspace.

## Isolation and persistence

Each Streamlit session / API `X-Workspace-Id` gets its own `Workspace` directory under `DOCWISE_DATA_DIR`
(PDFs, parsed docs, chunk vectors, manifest). Removing a document rebuilds the indexes without it.
Models are cached once per process (`lru_cache`).

## Design choices and why

| Choice | Reason |
|---|---|
| Exact `IndexFlatIP` instead of IVF/HNSW | per-session corpora are small (≤ ~10⁵ chunks); exact search is fast and has no recall loss |
| RRF instead of score blending | BM25 and cosine scores have incompatible scales; RRF needs only ranks |
| Cross-encoder on top-20 only | it is ~O(candidates) model calls; 20 keeps CPU latency acceptable |
| Calculator outside the LLM | LLM arithmetic is unreliable; deterministic functions are auditable |
| Gate before LLM | cheap, deterministic refusal path; no tokens spent on hopeless questions |
| One core for UI + API | no logic duplication; tests cover both front doors |
