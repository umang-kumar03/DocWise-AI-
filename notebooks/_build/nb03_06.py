from nbhelper import NB, SETUP_CODE

SAMPLE = 'PDF = PROJECT_ROOT / "data" / "sample_documents" / "biz_01.pdf"   # World Bank GEP June 2025 Ch.1 (CC BY 3.0 IGO)'


def nb03(out):
    nb = NB("03 · Chunking Experiments — Fixed vs Recursive (structure-aware)",
            "Chunking = lambe document ko chhote, retrievable tukdon mein todna. Hum do strategies banayenge aur compare karenge, "
            "phir saved experiment results dekhenge jinse final configuration choose hua.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local dono.", "Shared setup cell.", "—", "Project root.", "Sab cells ke liye.", SETUP_CODE)
    nb.step("Step 1 · Load and clean a real PDF",
            "World Bank report ko parse + clean kar rahe hain.", "Chunking clean text par hi honi chahiye.",
            "`PDFParser` + `clean_document` (notebook 02 dekho).", "PDF path.", "`ParsedDocument`.", "Chunker ka input.",
            SAMPLE + '''
from docwise.ingestion.pdf_parser import PDFParser
from docwise.preprocessing.cleaner import clean_document
doc = clean_document(PDFParser(ocr_enabled=False).parse(PDF))
print(doc.summary())''')
    nb.step("Step 2 · Token counting with the embedding model's tokenizer",
            "MiniLM ke WordPiece tokenizer se tokens gin rahe hain.",
            "Embedding models ki max length hoti hai (MiniLM 256, BGE 512 word-pieces). Usse lamba text *silently truncate* ho jaata hai — information loss.",
            "`AutoTokenizer.encode` sub-word tokens deta hai; 1 English word ≈ 1.3 tokens.",
            "Ek sentence.", "Token count.", "Chunk size isi unit mein measure hota hai.",
            '''from docwise.chunking.chunkers import get_token_counter
tc = get_token_counter("sentence-transformers/all-MiniLM-L6-v2")
s = "Reciprocal rank fusion combines BM25 and dense retrieval rankings."
print(len(s.split()), "words ->", tc.count(s), "tokens")''',
            extra="**Maths intuition:** agar chunk 512 tokens ka hai aur model 256 tak padhta hai, to ~50% text embedding mein kabhi dikhega hi nahi.")
    nb.step("Step 3 · Strategy A — fixed-size chunking",
            "Poore document par N-token sliding window chala rahe hain (overlap ke saath).",
            "Simple baseline: predictable size, koi structure assumption nahi.",
            "Tokens ke char offsets se window → text slice; page boundaries offsets se track hoti hain, isliye har chunk ka page range sahi rehta hai.",
            "`doc`, size=256, overlap=32.", "Chunks list.", "Baseline in experiments.",
            '''from docwise.chunking.chunkers import ChunkingConfig, make_chunker
fixed = make_chunker(ChunkingConfig("fixed", 256, 32), tc).chunk(doc)
print(len(fixed), "chunks"); print(fixed[3].page_label, fixed[3].n_tokens); print(fixed[3].text[:400])''')
    nb.step("Step 4 · Strategy B — recursive / structure-aware chunking",
            "Paragraphs ko unke heading ke neeche pack kar rahe hain; bada paragraph sentence → token level par todte hain.",
            "Meaning wale boundaries (paragraph/section) par todne se chunk self-contained rehta hai, aur section name context deta hai.",
            "Headings font-size se detect (notebook 02). Buffer mein paragraphs add karo jab tak budget (size − heading tokens) na bhare; heading kabhi akela chunk nahi banta.",
            "`doc`, size=256.", "Chunks with `section`.", "Experiments ke baad yahi default (dekho Step 8).",
            '''rec = make_chunker(ChunkingConfig("recursive", 256, 32), tc).chunk(doc)
print(len(rec), "chunks")
c = next(c for c in rec if c.section)
print("section:", c.section, "|", c.page_label, "|", c.n_tokens, "tokens"); print(c.text[:400])''')
    nb.step("Step 5 · Tables and visuals stay structured",
            "Table chunks dekh rahe hain — header har chunk mein repeat hota hai.",
            "Table ko text splitter se kaatne par header aur values alag ho jaate.",
            "`table_chunks()` rows ke groups banata hai; agar token limit cross ho to rows aadhi karta hai.",
            "Chunks.", "Table chunks ka sample.", "Table QA aur calculations isi par.",
            '''tabs = [c for c in rec if c.content_type == "table"]
print(len(tabs), "table chunks")
print(tabs[0].text[:500] if tabs else "no tables")''')
    nb.step("Step 6 · Compare size distributions + truncation",
            "Dono strategies ke chunk sizes aur model-truncation compare kar rahe hain.",
            "Experiment design ka hissa: context efficiency aur truncation risk measure karna.",
            "`truncation_report()` batata hai kitne tokens model limit ke bahar hain.",
            "Dono chunk lists.", "Stats table.", "Chunk size choose karne mein madad.",
            '''import pandas as pd
from docwise.chunking.chunkers import truncation_report
rows = []
for name, ch in [("fixed-256", fixed), ("recursive-256", rec)]:
    t = [c.n_tokens for c in ch if c.content_type == "text"]
    rows.append({"config": name, "n": len(t), "mean_tokens": sum(t)/len(t),
                 **{f"minilm_{k}": v for k, v in truncation_report(ch, 256).items()}})
pd.DataFrame(rows)''')
    nb.step("Step 7 · Experiment: chunking vs retrieval quality (saved results)",
            "`scripts/run_benchmarks.py qasper-chunking` ke saved results load kar rahe hain (QASPER dev, real annotated evidence).",
            "Config choose karna data se hona chahiye, guess se nahi.",
            "Har config ke liye: chunks banao → BM25/MiniLM/BGE/hybrid retrieval → gold evidence paragraph cover hua ya nahi → Recall@5, MRR, nDCG. "
            "**Trap:** Recall@5 bade chunks ko favour karta hai (5 × 768 tokens mein zyada text aata hai). Isliye *budget-matched recall* bhi nikala: same 1000 words ke context mein kitna gold evidence aaya — LLM ko bhi limited context hi milta hai.",
            "`experiments/results/qasper_chunking_dev__summary.csv`.", "Comparison table.", "Final chunking config ka evidence.",
            '''res = PROJECT_ROOT / "experiments" / "results"
f = res / "qasper_chunking_dev__summary.csv"
if f.exists():
    df = pd.read_csv(f)
    print("Recall@5 (top-5 chunks, whatever their size):")
    display(df.pivot(index="chunking", columns="method", values="r@5").round(3))
    print("Budget-matched recall: chunks taken in rank order until 1000 words of context:")
    display(df.pivot(index="chunking", columns="method", values="r@1000w").round(3))
    display(pd.read_csv(res / "qasper_chunking_dev__chunk_stats.csv").round(2))
else:
    print("Not run yet: python scripts/run_benchmarks.py qasper-chunking --split dev --n-papers 60")''')
    nb.step("Step 8 · Real-PDF chunking results + selected configuration",
            "Real-world dev PDFs par chunking comparison aur final selection padh rahe hain.",
            "Benchmark (QASPER) aur apne target domain (real PDFs) dono par check karna zaroori hai.",
            "`run_realworld_eval.py --chunking-sweep` ka output; selection `final_configuration.json` mein documented.",
            "Result files.", "Tables + selected config.", "`config/settings.yaml` ka `chunking` section isi se set hai.",
            '''import json
f = res / "realworld_chunking_dev__summary.csv"
if f.exists():
    display(pd.read_csv(f).pivot(index="chunking", columns="method", values="hit@5").round(3))
fc = res / "final_configuration.json"
print(json.loads(fc.read_text())["chunking"] if fc.exists() else "final_configuration.json not produced yet")''')
    nb.interview([("Fixed vs recursive chunking mein kya fark hai?", "Fixed: har N tokens par kaat do (simple, structure ignore). Recursive: paragraph/heading boundaries respect karta hai, chunks self-contained hote hain. Humne dono ko QASPER + real PDFs par measure kiya."),
                  ("Chunk size bada karne ka trade-off?", "Bada chunk → recall badh sakta hai par LLM context mein noise + MiniLM 256-token truncation. Chhota → precise par context toot sakta hai."),
                  ("Chunking 'training' hai kya?", "Nahi. Ye deterministic preprocessing hai; koi model weights update nahi hote.")])
    nb.save(out)


def nb04(out):
    nb = NB("04 · Embedding Experiments — MiniLM vs BGE",
            "Embedding = text ko vector mein badalna jisme semantic meaning ho. Do pretrained models (bina training ke) compare karenge.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Load MiniLM directly with sentence-transformers",
            "`all-MiniLM-L6-v2` load kar rahe hain.",
            "Fast (6 layers, 384-d) baseline; CPU par bhi tez.",
            "Transformer encoder → mean pooling → 384-d vector. Contrastive training se similar sentences paas aate hain.",
            "Model id.", "Model object.", "Default embedding model candidate.",
            '''from sentence_transformers import SentenceTransformer
minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
print(minilm, minilm.max_seq_length)''')
    nb.step("Step 2 · Encode sentences and inspect vectors",
            "3 sentences ko embed karke shape aur norm dekh rahe hain.",
            "Samajhna ki output kya hai: fixed-size dense vector.",
            "`normalize_embeddings=True` se ‖v‖=1 → dot product = cosine similarity.",
            "Sentences.", "(3, 384) array.", "Ye vectors FAISS mein jaate hain.",
            '''import numpy as np
sents = ["Revenue grew by 140 percent.", "Sales increased sharply.", "The policy excludes dental treatment."]
V = minilm.encode(sents, normalize_embeddings=True)
print(V.shape, np.linalg.norm(V, axis=1))''')
    nb.step("Step 3 · Cosine similarity matrix",
            "Har pair ka similarity score nikal rahe hain.",
            "Semantic search ka core idea: paraphrase ka score unrelated se zyada.",
            "cos(a,b) = a·b / (‖a‖‖b‖) = a·b (normalized).",
            "`V`.", "3×3 matrix.", "Dense retrieval isi math par.",
            '''import pandas as pd
pd.DataFrame(V @ V.T, index=sents, columns=[s[:18] for s in sents]).round(3)''',
            extra="**Interview tip:** 'revenue grew' vs 'sales increased' mein ek bhi common keyword nahi, phir bhi similarity high — yahi BM25 nahi kar sakta.")
    nb.step("Step 4 · BGE with its query instruction",
            "`BAAI/bge-base-en-v1.5` ko project wrapper se use kar rahe hain jo query par instruction prefix lagata hai.",
            "BGE model card ke hisaab se short query → passage retrieval mein query instruction recall improve karta hai.",
            "Query: 'Represent this sentence for searching relevant passages: ' + q; passages bina prefix. 768-d, max 512 tokens.",
            "Query + passages.", "Scores.", "Comparison ka doosra model.",
            '''from docwise.embeddings.encoder import get_embedder
bge = get_embedder("bge")
print("query prefix:", repr(bge.query_prefix))
q = bge.encode_queries(["How much did revenue increase?"])
P = bge.encode_passages(sents)
print((P @ q[0]).round(3))''')
    nb.step("Step 5 · Speed comparison (embedding generation time)",
            "100 passages embed karne ka time dono models ke liye measure kar rahe hain.",
            "Latency-quality trade-off: bada model hamesha behtar nahi; deploy CPU par hoga.",
            "`time.perf_counter()` se wall time; same passages, same batch size.",
            "Real PDF chunks.", "Passages/second.", "Model selection ka ek criterion.",
            '''import time
from docwise.ingestion.pdf_parser import PDFParser
from docwise.chunking.chunkers import ChunkingConfig, make_chunker, get_token_counter
d = PDFParser(ocr_enabled=False).parse(PROJECT_ROOT / "data" / "sample_documents" / "biz_01.pdf")
texts = [c.text for c in make_chunker(ChunkingConfig("recursive", 256, 32), get_token_counter()).chunk(d)][:100]
for key in ("minilm", "bge"):
    e = get_embedder(key); t = time.perf_counter(); e.encode_passages(texts)
    print(f"{key}: {len(texts)/(time.perf_counter()-t):.1f} passages/s")''')
    nb.step("Step 6 · Saved benchmark comparison: MiniLM vs BGE",
            "QASPER / FinQA / TAT-QA / real-PDF experiments mein dense:minilm vs dense:bge (aur hybrid versions) compare kar rahe hain.",
            "Model choice ka faisla measured results se.",
            "Saved `*__summary.csv` files.", "Result files.", "Table.", "Final model selection (notebook 09).",
            '''from pathlib import Path
res = PROJECT_ROOT / "experiments" / "results"
rows = []
for f in sorted(res.glob("*retrieval_*__summary.csv")):
    df = pd.read_csv(f)
    for _, r in df[df.method.isin(["dense:minilm", "dense:bge", "hybrid:minilm", "hybrid:bge"])].iterrows():
        rows.append({"experiment": f.name.replace("__summary.csv", ""), "method": r.method, "r@5": r["r@5"], "mrr": r.mrr})
pd.DataFrame(rows).pivot(index="experiment", columns="method", values="r@5").round(3) if rows else "No results yet"''')
    nb.interview([("Embedding generation aur training mein kya fark hai?", "Embedding generation = pretrained model ka forward pass (inference). Training = weights update. Hum sirf inference karte hain, isliye naye PDFs ke liye retraining nahi chahiye."),
                  ("BGE bada hai to hamesha use kyun nahi?", "~5x slow CPU par; hamare experiments mein quality gain dataset-dependent tha. Final choice latency + quality dono dekh ke (notebook 09)."),
                  ("Normalisation kyun?", "Unit vectors par inner product = cosine; FAISS IndexFlatIP direct use ho jaata hai.")])
    nb.save(out)


def nb05(out):
    nb = NB("05 · Retrieval Experiments — BM25, FAISS, Hybrid & Reciprocal Rank Fusion",
            "Teen retrieval approaches khud implement karke compare karenge: keyword (BM25), semantic (FAISS), aur dono ka fusion (RRF).")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Build a small corpus of chunks from a real PDF",
            "World Bank report ke chunks bana rahe hain.", "Retrieval ko corpus chahiye.",
            "Notebook 03 wala recursive chunker.", "PDF.", "Chunk texts.", "Index ka input.",
            '''from docwise.ingestion.pdf_parser import PDFParser
from docwise.preprocessing.cleaner import clean_document
from docwise.chunking.chunkers import ChunkingConfig, make_chunker, get_token_counter
doc = clean_document(PDFParser(ocr_enabled=False).parse(PROJECT_ROOT / "data/sample_documents/biz_01.pdf"))
chunks = make_chunker(ChunkingConfig("recursive", 256, 32), get_token_counter()).chunk(doc)
texts = [c.text for c in chunks]; print(len(texts), "chunks")''')
    nb.step("Step 2 · BM25 from scratch (concept) + rank_bm25",
            "BM25 ka formula samajh kar `rank_bm25` se scores nikal rahe hain.",
            "Exact terms (numbers, names, 'LICs', '2026') ke liye lexical match bahut strong hai.",
            "score(q,d)=Σ IDF(t)·f(t,d)(k1+1)/(f(t,d)+k1(1−b+b·|d|/avgdl)). IDF rare words ko zyada weight deta hai; b length normalisation, k1 term-frequency saturation.",
            "Tokenized chunks + query.", "Top-5 chunks.", "Hybrid ka ek component.",
            '''from rank_bm25 import BM25Okapi
from docwise.indexing.indexes import bm25_tokenize
bm25 = BM25Okapi([bm25_tokenize(t) for t in texts], k1=1.5, b=0.75)
query = "What is the projected growth for low-income countries in 2025?"
import numpy as np
scores = bm25.get_scores(bm25_tokenize(query))
bm_rank = list(np.argsort(-scores)[:30])
for i in bm_rank[:3]: print(round(scores[i], 2), chunks[i].page_label, texts[i][:120].replace("\\n", " "))''')
    nb.step("Step 3 · FAISS dense index",
            "Chunks ko MiniLM se embed karke FAISS `IndexFlatIP` mein daal rahe hain aur search kar rahe hain.",
            "Paraphrased questions (alag words, same meaning) ke liye semantic search chahiye.",
            "IndexFlatIP exact inner-product search karta hai; normalized vectors par = cosine. Hamare scale (≤10⁵ chunks) par exact search fast hai, approximate (IVF/HNSW) ki zaroorat nahi.",
            "Embeddings + query vector.", "Top-k ids + scores.", "Dense component.",
            '''import faiss
from docwise.embeddings.encoder import get_embedder
emb = get_embedder("minilm")
X = emb.encode_passages(texts)
index = faiss.IndexFlatIP(X.shape[1]); index.add(X)
D, I = index.search(emb.encode_queries([query]), 30)
dense_rank = list(I[0])
for s, i in zip(D[0][:3], I[0][:3]): print(round(float(s), 3), chunks[i].page_label, texts[i][:120].replace("\\n", " "))''')
    nb.step("Step 4 · Why not add raw scores?",
            "BM25 aur cosine scores ki ranges dekh rahe hain.",
            "Inko seedha add karna galat hai — scales incompatible hain.",
            "BM25 unbounded (0..20+), cosine (−1..1). Jo bada scale hai wahi dominate karega.",
            "Dono score arrays.", "Min/max.", "RRF justification.",
            'print("BM25 range:", scores.min().round(2), scores.max().round(2)); print("cosine range:", float(D[0].min()), float(D[0].max()))')
    nb.step("Step 5 · Reciprocal Rank Fusion (implement + verify)",
            "Dono rankings ko RRF se fuse kar rahe hain.",
            "Sirf ranks use hote hain → normalisation ki zaroorat nahi; ek retriever miss kare to doosra bacha leta hai.",
            "RRF(d)=Σ_r 1/(k+rank_r(d)), k=60. Example: rank1 dono mein → 2/61≈0.0328; sirf ek mein rank1 → 0.0164.",
            "bm_rank, dense_rank.", "Fused ranking.", "Production `HybridRetriever` yahi karta hai.",
            '''def rrf(rankings, k=60):
    sc = {}
    for ranking in rankings:
        for r, item in enumerate(ranking, 1):
            sc[item] = sc.get(item, 0) + 1 / (k + r)
    return sorted(sc.items(), key=lambda kv: -kv[1])
fused = rrf([dense_rank, bm_rank])
from docwise.retrieval.retriever import reciprocal_rank_fusion
assert [i for i, _ in fused[:10]] == [i for i, _ in reciprocal_rank_fusion([dense_rank, bm_rank])[:10]]
for i, s in fused[:3]: print(round(s, 4), chunks[i].page_label, texts[i][:120].replace("\\n", " "))''')
    nb.step("Step 6 · Project HybridRetriever (all three modes)",
            "Production class se bm25 / dense / hybrid modes chala rahe hain.",
            "Notebook ka logic aur app ka logic same hona chahiye.",
            "`ChunkCorpus.build` embeddings + FAISS + BM25 banata hai; `retrieve(mode=...)`.",
            "chunks.", "Top-5 per mode.", "App ka retrieval layer.",
            '''from docwise.retrieval.retriever import ChunkCorpus, HybridRetriever
corpus = ChunkCorpus(embedder=emb).build(chunks, vectors=X)
r = HybridRetriever(corpus)
for mode in ("bm25", "dense", "hybrid"):
    res = r.retrieve(query, mode=mode, final_k=5, rerank=False)
    print(mode, [x.chunk.page_label for x in res], f"{r.last_timings['retrieval_ms']:.1f} ms")''')
    nb.step("Step 7 · Saved experiment: BM25 vs semantic vs hybrid",
            "Saare datasets par retrieval methods ke results load kar rahe hain.",
            "Kaunsa method kahan jeetta hai — evidence-based conclusion.",
            "Metrics: Recall@5 (gold evidence top-5 mein aaya?), MRR (pehla relevant kitna upar), nDCG@10.",
            "Result CSVs.", "Pivot table + bar chart.", "Final retrieval config.",
            '''import pandas as pd, matplotlib.pyplot as plt
res = PROJECT_ROOT / "experiments" / "results"
frames = []
for f in sorted(res.glob("*retrieval_*__summary.csv")):
    d = pd.read_csv(f); d["experiment"] = f.name.replace("__summary.csv", ""); frames.append(d)
if frames:
    allr = pd.concat(frames)
    piv = allr.pivot_table(index="experiment", columns="method", values="r@5").round(3)
    display(piv)
    piv.T.plot(kind="bar", figsize=(10, 4), title="Recall@5 by method"); plt.tight_layout(); plt.show()
else:
    print("Run scripts/run_benchmarks.py first")''')
    nb.interview([("BM25 kaise kaam karta hai?", "TF-IDF jaisa probabilistic scoring: rare query terms (high IDF) ko weight, term frequency saturate (k1), lambe documents normalise (b)."),
                  ("Hybrid retrieval kyun?", "BM25 exact numbers/names pakadta hai, dense paraphrase. RRF ranks combine karta hai bina score-scale problem ke."),
                  ("FAISS kya hai?", "Facebook ki vector similarity library; humne exact IndexFlatIP use kiya kyunki corpus chhota hai — approximate index tab jab millions vectors hon.")])
    nb.save(out)


def nb06(out):
    nb = NB("06 · Cross-Encoder Reranking — kab madad karta hai, kab nahi",
            "Bi-encoder (FAISS) fast hai par query aur passage ko alag-alag padhta hai. Cross-encoder dono ko saath padhta hai — zyada accurate, zyada slow.")
    nb.step("Step 0 · Setup", "Paths + installs.", "Colab/local.", "Shared setup.", "—", "Project root.", "Sab cells.", SETUP_CODE)
    nb.step("Step 1 · Load the cross-encoder",
            "`cross-encoder/ms-marco-MiniLM-L-6-v2` load kar rahe hain.",
            "MS MARCO passage ranking par trained; question–passage relevance ke liye bana hai.",
            "Input: [CLS] query [SEP] passage [SEP] → transformer → ek logit (relevance). Full cross-attention query aur passage ke beech.",
            "Model id.", "CrossEncoder object.", "Reranking stage.",
            '''from sentence_transformers import CrossEncoder
ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512, device="cpu")''')
    nb.step("Step 2 · Score query–passage pairs",
            "3 passages ko ek question ke against score kar rahe hain.",
            "Samajhna ki output probability nahi, uncalibrated logit hai.",
            "Higher = more relevant. Ye score 'answer sahi hai' ki probability NAHI hai.",
            "Pairs.", "Logits.", "Sufficiency gate (notebook 07) isi score par threshold lagata hai.",
            '''q = "What are the exclusions of the insurance policy?"
P = ["Exclusions: cosmetic surgery and dental treatment are not covered.", "The premium is 12,000 rupees per year.", "Revenue grew 140 percent."]
print(ce.predict([(q, p) for p in P]).round(2))''')
    nb.step("Step 3 · Rerank hybrid candidates on a real PDF",
            "Hybrid top-20 ko cross-encoder se rerank karke order compare kar rahe hain.",
            "Dekhna ki reranking order kaise badalta hai.",
            "Candidates = RRF top-20 → har pair score → sort.", "Real PDF corpus + query.", "Before/after ranking + latency.",
            "`HybridRetriever(reranker=...)`.",
            '''import time
from docwise.ingestion.pdf_parser import PDFParser
from docwise.preprocessing.cleaner import clean_document
from docwise.chunking.chunkers import ChunkingConfig, make_chunker, get_token_counter
from docwise.embeddings.encoder import get_embedder
from docwise.retrieval.retriever import ChunkCorpus, HybridRetriever
from docwise.reranking.cross_encoder import get_reranker
doc = clean_document(PDFParser(ocr_enabled=False).parse(PROJECT_ROOT / "data/sample_documents/bank_02.pdf"))
chunks = make_chunker(ChunkingConfig("recursive", 256, 32), get_token_counter()).chunk(doc)
r = HybridRetriever(ChunkCorpus(embedder=get_embedder("minilm")).build(chunks), reranker=get_reranker())
query = "What were unrealized losses on available-for-sale securities at the end of 2025?"
before = r.retrieve(query, final_k=5, rerank=False)
after = r.retrieve(query, final_k=5, rerank=True, rerank_top_n=20)
print("RRF only :", [x.chunk.page_label for x in before])
print("reranked :", [x.chunk.page_label for x in after], {k: round(v, 1) for k, v in r.last_timings.items()})
print(after[0].chunk.text[:300])''')
    nb.step("Step 4 · Saved experiment: with vs without reranking (quality + latency)",
            "Har dataset par hybrid vs hybrid+rerank ka delta aur extra latency dekh rahe hain.",
            "'Reranking hamesha madad karta hai' — ye assume nahi karna; measure karna.",
            "Δ = metric(rerank) − metric(no rerank); latency = rerank_ms per query.",
            "Result CSVs.", "Delta table.", "Rerank on/off decision.",
            '''import pandas as pd
res = PROJECT_ROOT / "experiments" / "results"
rows = []
for f in sorted(res.glob("*retrieval_*__summary.csv")):
    d = pd.read_csv(f).set_index("method")
    for m in ("minilm", "bge"):
        a, b = f"hybrid:{m}", f"hybrid:{m}+rerank"
        if a in d.index and b in d.index:
            rows.append({"experiment": f.name.replace("__summary.csv", ""), "model": m,
                         "Δ r@5": d.loc[b, "r@5"] - d.loc[a, "r@5"], "Δ mrr": d.loc[b, "mrr"] - d.loc[a, "mrr"],
                         "Δ r@1000w": d.loc[b, "r@1000w"] - d.loc[a, "r@1000w"] if "r@1000w" in d else None,
                         "rerank ms/query": d.loc[b, "rerank_ms"]})
pd.DataFrame(rows).round(3) if rows else "No results yet"''')
    nb.interview([("Cross-encoder vs bi-encoder?", "Bi-encoder: alag-alag embed, fast, precomputable (FAISS). Cross-encoder: saath padhta hai, accurate, par har candidate ke liye model call — isliye sirf top-20 par."),
                  ("Reranker score ko confidence bol sakte ho?", "Nahi. Ye uncalibrated logit hai. Hum ise sirf evidence-sufficiency gate ke liye threshold ke saath use karte hain, jo QASPER dev par tune kiya.")])
    nb.save(out)
