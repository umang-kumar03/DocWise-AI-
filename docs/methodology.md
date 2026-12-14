# Methodology

## What is (and is not) done
| Term | Meaning | In DocWise AI |
|---|---|---|
| Training | learning model weights from scratch | not done |
| Fine-tuning | updating pretrained weights on task data | not done |
| Embedding generation | forward pass of a frozen encoder: text → vector | MiniLM / BGE |
| Indexing | storing vectors / token statistics for search | FAISS IndexFlatIP, BM25Okapi |
| Retrieval | ranking chunks for a query | BM25, dense, hybrid RRF |
| Reranking | re-scoring candidates with a stronger model | cross-encoder ms-marco-MiniLM-L-6-v2 |
| Inference | using any frozen model | embeddings, reranker, Gemini |
| Benchmarking | measuring metrics on a fixed labelled set | FinQA, TAT-QA, QASPER (+ChartQA pending), real PDFs |
| Calibration / selection | choosing config values on dev data | chunking, retrieval method, gate threshold |

## Experimental protocol
1. **Splits.** Benchmarks: official dev for selection, official test for reporting. Real-world PDFs: document-level
   dev/test split. Seed 42 for sub-sampling.
2. **Chunking experiment** (QASPER dev + real-world dev): fixed vs recursive × 256/512/768 tokens (MiniLM tokenizer),
   overlap = size/8 tokens (32/64/96). Truncation is *measured* (`minilm_pct_tokens_truncated`,
   `bge_pct_tokens_truncated`), never silent: MiniLM reads 256 word-pieces, BGE 512.
3. **Retrieval experiment**: BM25, dense MiniLM, dense BGE, hybrid (RRF k=60) with each encoder, and each hybrid with
   cross-encoder reranking (top-20 reranked). Candidate depth 30 per retriever.
4. **Relevance definitions.** QASPER: chunk covers ≥ 60 % of a gold evidence paragraph's content words. FinQA/TAT-QA:
   the unit id is in the gold set. Real-world: chunk from the gold document whose page range overlaps `supporting_pages`.
5. **Metrics.** P@k, Recall@k (fraction of gold evidence items covered in top-k), budget-matched recall r@{500,1000,1500}w (chunks taken in rank order while total context ≤ B words), Hit@k, MRR, nDCG@10, retrieval and
   rerank latency per query, index build time, peak RSS. Answer metrics (EM, token-F1, numeric match ±1 %,
   relaxed accuracy ±5 % for ChartQA), citation page hit, refusal rates, LLM-judge faithfulness and token cost are
   implemented in `evaluation/metrics.py`, `evaluation/judge.py`, `scripts/run_e2e_eval.py` — they need the live LLM.
6. **Sufficiency gate calibration.** For QASPER dev questions with unanimous answerability labels, the max
   cross-encoder logit over the final evidence is computed. The app's operating point is the largest threshold that
   still keeps ≥ 90 % of answerable dev questions (false refusals are costly, and the LLM prompt is a second refusal
   line); the balanced-accuracy optimum is recorded next to it for comparison. Both are in `sufficiency_threshold.json`;
   the chosen value is then applied unchanged to QASPER test and the real-world sets. QASPER dev has only 18
   unanimous-unanswerable questions, so this calibration is coarse. The score is a relevance logit, **not a probability of correctness**.
7. **Calculator validation.** Gold FinQA programs and TAT-QA arithmetic derivations are executed with the project's
   safe executor; accuracy = numeric match with the gold answer (±1 % relative, percent-aware). This validates the
   calculator in isolation, not LLM operand selection.
8. **Recording.** Every run writes `__summary.csv`, `__per_query.csv` and `__meta.json` (dataset, split, sample size,
   config, seed, library versions, date, status). Not-run experiments are listed with their exact command in
   `experiment_status.json`.

## Selection rule for the final configuration
Chunking: highest dev budget-matched recall at 1000 words (raw Recall@5 rewards bigger chunks just for holding more text). Retrieval: highest dev Recall@5 / MRR; when two configurations are within ~0.01, the cheaper one (smaller model, no extra latency)
is preferred. Test results are reported after the choice and were not used to make it.
