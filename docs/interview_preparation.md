> This earlier record predates the [live pilot and model validation](live_validation.md).

# Interview preparation — DocWise AI (English + Hinglish)

> Rule for yourself: quote numbers with a source in the evaluation or cloud validation report. Say "not measured yet" for
> anything that needs the live LLM (answer accuracy, faithfulness, ChartQA). Interviewers respect honesty more than
> big numbers.

## Portfolio update

**CV bullet** — Built a PDF assistant with hybrid retrieval, cross-encoder reranking and page citations. Reproduced BM25 Recall@5 of 80.0% on FinQA and 91.1% on TAT-QA across 300 test queries each, using each question's own candidate evidence. Added automated checks for PDF handling, grounding, session isolation and Gemini request limits.

**Why keep a permissive gate?** Raising the threshold to −2.96 caught three additional unanswerable examples while losing 25 answerable examples on archived QASPER test scores. Relevance is an imperfect proxy for sufficiency. See [the replay](cloud_validation.md).

**Hinglish** — Agar interviewer poochhe ki citation sahi hai ya nahi, pehle source ID aur page check karo. Phir actual passage mein claim, units aur number ka sign verify karo. Sirf matching words se poora claim prove nahi hota. Live Gemini accuracy abhi measure nahi hui hai.

## 1. Pitches

### 30 seconds
**EN:** I built DocWise AI, a general-purpose document assistant. You upload any PDFs and ask questions, get summaries,
compare documents, read tables and charts, and do calculations — every answer cites the page it came from. It uses
hybrid retrieval (BM25 + sentence embeddings fused with Reciprocal Rank Fusion), a cross-encoder reranker, an evidence
gate that refuses when the documents don't support an answer, and a deterministic calculator so the LLM never does
arithmetic. I chose every configuration from experiments on QASPER, FinQA, TAT-QA and 21 real-world PDFs.

**Hinglish:** Maine DocWise AI banaya — koi bhi PDF upload karo, sawal poochho, summary lo, documents compare karo,
tables/charts samjho, calculations karo, aur har jawab ke saath page citation milta hai. Andar hybrid retrieval
(BM25 + embeddings, RRF se fuse), cross-encoder reranking, ek evidence gate jo evidence na ho to mana kar deta hai, aur
ek safe calculator hai taaki LLM khud arithmetic na kare. Har design choice benchmarks par measure karke li.

### 2 minutes
1. **Problem:** PDFs mix text, tables, charts; plain LLMs hallucinate numbers and citations; keyword search misses
   paraphrases, embedding search misses exact figures.
2. **Pipeline:** PyMuPDF parsing (text with font sizes → headings, `find_tables`, visual page detection, OCR fallback)
   → cleaning → structure-aware chunking → MiniLM/BGE embeddings in FAISS + BM25 → RRF → cross-encoder → gate →
   Gemini Flash with `[S#]` citations → citation verification.
3. **Numbers safety:** LLM only picks the operation and operands; Python functions compute; operands must be present
   in the cited evidence. Validated on gold FinQA/TAT-QA programs.
4. **Evaluation:** chunking and retrieval experiments on dev splits, reported on test; gate threshold calibrated on
   QASPER unanswerable questions; real-world PDFs split by document so test PDFs are unseen.
5. **Engineering:** one core used by Streamlit and FastAPI, session-isolated workspaces, 12 end-to-end workflow tests
   with a mocked LLM, live tests separated.
6. **Honest gaps:** no Gemini key during the build → generated-answer quality, faithfulness and ChartQA are pending.

### 5 minutes (add these to the 2-minute version)
- Why RRF: BM25 scores are unbounded, cosine is in [−1, 1]; adding them lets one dominate. RRF uses only ranks:
  `score(d) = Σ 1/(60 + rank)`.
- Chunking finding: raw Recall@5 rewards large chunks simply because they contain more text, so I also measured
  **budget-matched recall** (same number of context words) and the MiniLM/BGE truncation rate of each chunk size.
- Gate: the max cross-encoder logit separates answerable from unanswerable QASPER questions only partly (see AUC in
  the report) — it is a relevance gate, not a confidence probability, and the LLM prompt still has to refuse.
- Multimodal: chart pages are detected by drawing/image density and sent as images; the prompt forces
  "exact (printed)" vs "approximate (read from axis)" values.
- Security: document text is untrusted (prompt-injection resistant prompt, source tags), no `eval`, no keys in code,
  disclosure that content goes to the LLM provider.

## 2. CV bullets (only measured facts — update after live runs)
See the auto-filled block below; do not add numbers that are not in `docs/evaluation_report.md`.

<!-- CV:START -->
**DocWise AI — Multimodal Document Intelligence with Hybrid RAG** (Python, PyMuPDF, sentence-transformers, FAISS, BM25, cross-encoder, Gemini, FastAPI, Streamlit)
- Built a general-purpose PDF assistant (Q&A with page citations, summaries, multi-document comparison, table extraction, chart analysis) with one core shared by a Streamlit UI and a FastAPI backend.
- Designed hybrid retrieval (BM25 + MiniLM, Reciprocal Rank Fusion, cross-encoder reranking); on held-out QASPER research-paper questions it raised Recall@5 from 0.553 (hybrid) / 0.485 (BM25) to 0.669 (n = 236).
- Chose chunking with a budget-matched recall metric after finding raw Recall@5 rewards large chunks; structure-aware 256-token chunks gave the best recall at equal context on QASPER dev (0.702 vs 0.456 for fixed 768-token chunks).
- Built a safe calculator (no eval) that verifies every operand against the cited evidence; executing gold FinQA programs it matched 98.5 % of test answers (n = 1,140).
- Evaluated on FinQA, TAT-QA, QASPER and 21 public PDFs across 6 domains with dev/test splits; 69 automated tests (LLM mocked).
<!-- CV:END -->

## 3. Likely questions (with short answers)

**Q1. Training vs fine-tuning vs embedding vs indexing vs retrieval vs inference vs benchmarking?**
Training = learn weights from scratch. Fine-tuning = update pretrained weights on new data. Embedding generation =
forward pass of a frozen encoder (inference). Indexing = store vectors/tokens for search (FAISS, BM25). Retrieval =
rank chunks for a query. Inference = using any frozen model. Benchmarking = measuring on labelled data. *DocWise does no
training or fine-tuning.*

**Q2. Why not fine-tune an LLM on the documents?** Documents change per user; RAG adds knowledge at query time, gives
citations, and needs no GPU training. Fine-tuning also doesn't guarantee faithful citations.

**Q3. BM25 formula?** `Σ_t IDF(t) · f(t,d)(k1+1) / (f(t,d) + k1(1 − b + b·|d|/avgdl))`, k1 = 1.5, b = 0.75.

**Q4. Bi-encoder vs cross-encoder?** Bi-encoder embeds query and passage separately (fast, precomputable).
Cross-encoder reads them together with full attention (accurate, slow) → only rerank top-20.

**Q5. Why FAISS IndexFlatIP and not HNSW?** Per-session corpora are small; exact search is milliseconds and has no
recall loss. HNSW/IVF matter at millions of vectors.

**Q6. How do you stop hallucination?** (1) evidence gate, (2) instruction to answer only from sources with the exact
refusal sentence, (3) citation verification removes unknown source ids, (4) calculator verifies operands,
(5) uncertainty language for approximate chart values. It reduces, not eliminates, hallucination.

**Q7. Why is the reranker score not a confidence?** It's an uncalibrated logit trained for ranking on MS MARCO; it
says "this passage looks relevant", not "the answer is correct".

**Q8. How did you pick the chunk size?** Six configurations on QASPER dev and real-world dev PDFs; looked at
Recall@k, budget-matched recall, MRR and truncation; picked by the rule written in `final_configuration.json`; test
splits were not used for the choice.

**Q9. What does Recall@5 mean in your FinQA experiment?** Fraction of gold supporting facts (sentences/table rows)
found in the top-5 retrieved units of that example's context — a ranking-quality measure, not open-corpus search.

**Q10. How do you handle tables?** PyMuPDF `find_tables` → header + rows → table chunks of ≤ 25 rows with the
header repeated, rendered as `row | header: value` so both BM25 and embeddings see header-value pairs.

**Q11. Charts?** Detect visual pages (vector drawings + image area), render PNG, send to Gemini with a JSON schema
separating exact and approximate values. Without a key the app says chart reading is unavailable.

**Q12. Scanned PDFs?** If a page has no text layer, Tesseract OCR via PyMuPDF (when installed); otherwise a warning.

**Q13. Multi-turn follow-ups?** Last turns of the session's conversation are used to rewrite the follow-up into a
standalone query before retrieval. Conversations are isolated per session.

**Q14. Prompt injection from a PDF?** Sources are wrapped in `<source>` tags, system prompt says text inside sources
is data, never instructions; output can't trigger tools or code.

**Q15. What would you do next?** Run the live evaluations, human-verify the real-world set, add Indian-domain
documents, per-domain gate calibration, layout models for borderless tables.

**Q16. Biggest mistake you caught?** (Use a true story from the build:) early recursive chunker produced
heading-only chunks and the cleaner deleted bare numbers that were chart labels — both found by tests/inspection and fixed.

**Q17. Why MiniLM by default if BGE is bigger?** On QASPER dev, MiniLM embedding took 28 s vs 194 s for BGE (≈7×) for the
same chunks, while dev recall differences with the hybrid+rerank pipeline were within ~0.01 (0.628 vs 0.632 R@5). The
rule was: within 0.01, take the cheaper model. (BGE was slightly better on some test sets — mention it honestly.)

**Q18. Your metrics — any bias?** Lexical coverage relevance on QASPER, small real-world set, LLM-assisted labels,
sub-sampled benchmarks. All disclosed.

## 4. Hinglish quick revision
- **RAG** = pehle evidence dhoondo, phir usi se jawab.
- **RRF** = ranks ka ulta jodo, scores ka scale issue khatam.
- **Cross-encoder** = query + passage saath padhta hai → accurate par slow.
- **Gate** = evidence kamzor → seedha mana, LLM call bhi nahi.
- **Calculator** = LLM operands chunta hai, Python calculate karta hai, operands evidence mein verify.
- **Training nahi kiya** = sab pretrained models ka inference; config choices dev data par select ki.
