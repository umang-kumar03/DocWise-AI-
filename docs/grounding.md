# Grounding regression

The shared QA engine previously compared individual numeric tokens, detached citations after punctuation and passed history even for independent questions. A calculation or page image could also exempt unrelated figures from checking. These are reproducible failure modes. The deployed model's original response was unavailable for forensic replay.

Annual statement lookups now use year columns and complete row labels on a single statement page. A deterministic answer requires a supported question, one selected document, a financial statement heading, consistent currency and scale, aligned columns and no conflicting matching totals. The citation contains the chosen row and page. Other queries continue through normal retrieval. Weak retrieval can trigger one reformulation. The engine records retrieval candidates, any retry, the statement row or generation model, claim checks and final decision under `retrieval_debug`.

## Offline replay

Run `PYTHONPATH=src python scripts/check_grounding.py DIRECTORY` with the files below. Add `--hybrid` for MiniLM, BM25 and cross-encoder reranking. Keep JSON lines beginning with `{` to exclude parser notices. For the baseline point PYTHONPATH at src from 6d25227 and DOCWISE_CONFIG_DIR at config. See [saved results](../experiments/grounding/) for PDF hashes. The runs use a local extractive model, with OCR and Gemini disabled. The PDF files are not redistributed.

- apple.pdf from [Apple Form 10-K, SEC filing rendered as PDF](https://github.com/Ulfath16/rag-chatbot-apple-10k/blob/3b5d010061790a3038026c29a57fc042c436edc3/apple_10k_2024.pdf). Page 50 reports 391,035 and 383,285 million in total net sales, 93,736 million in net income and supports 2.02% growth. The filing has no 2035 actuals. Pagination varies by edition.
- bank.pdf from [Boston](https://www.federalreserve.gov/aboutthefed/files/bostonfinstmt2024.pdf) and finance.pdf from [Atlanta](https://www.federalreserve.gov/aboutthefed/files/atlantafinstmt2024.pdf). Page 8 reports total assets of 218,755 and 494,112 million respectively.
- education.pdf from [MIT](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_class02_pset_sol.pdf). Page 1 specifies three coin tosses.
- research.pdf from [Deep Residual Learning](https://arxiv.org/pdf/1512.03385). Page 1 presents a residual learning framework.
- general.pdf from [IRS W-9](https://www.irs.gov/pub/irs-pdf/fw9.pdf). Page 1 requires the owner's name on line 1.

BM25 replay scored manually against these targets. A correct answer must supply the requested fact. A citation hit requires the cited range to include the specified page, even if the quotation omits the answer.

| Metric | Before | After |
|---|---:|---:|
| Correct answers on answerable questions | 3/10 | 10/10 |
| Reference page hits among substantive answers | 4/9 | 10/10 |
| Correct refusals | 1/1 | 1/1 |
| False refusals | 1/10 | 0/10 |

The hybrid replay also answered the 2024 revenue question from page 50 immediately after refusing 2035. The sample is small and contains only one negative. Page hits alone do not establish entailment. Scans, nonstandard layouts, competing periods and unsupported statement labels still depend on ordinary retrieval. These results cannot measure production Gemini accuracy.
