"""End-to-end PDF ingestion + retrieval evaluation on the real-world PDF collection.

Pipeline exercised: PyMuPDF parsing -> cleaning -> chunking -> MiniLM/BGE embeddings + BM25 ->
RRF -> cross-encoder, exactly the production modules.

Outputs (experiments/results/):
  realworld_ingestion__per_doc.csv                         parse/chunk/embed timings, tables, visual pages, memory
  realworld_chunking_dev__summary.csv                      chunking configs on DEV documents
  realworld_retrieval_<split>__summary.csv / __per_query.csv  retrieval methods (doc-filtered setting)
  realworld_retrieval_<split>_alldocs__summary.csv         same, searching ALL documents of the split
  realworld_answerability_<split>.csv / __meta.json        sufficiency gate on answerable vs unanswerable

Relevance: a retrieved chunk is relevant if it comes from the gold document and its page range
overlaps the annotated supporting pages.

Usage:
  python scripts/run_realworld_eval.py --split dev --chunking-sweep
  python scripts/run_realworld_eval.py --split test --chunking recursive-256
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from docwise.chunking.chunkers import ChunkingConfig, get_token_counter, make_chunker  # noqa: E402
from docwise.embeddings.encoder import get_embedder  # noqa: E402
from docwise.evaluation.metrics import binary_report, roc_auc  # noqa: E402
from docwise.evaluation.retrieval_bench import Query, run_corpus  # noqa: E402
from docwise.ingestion.pdf_parser import PDFParser  # noqa: E402
from docwise.preprocessing.cleaner import clean_document  # noqa: E402
from docwise.reranking.cross_encoder import get_reranker  # noqa: E402
from run_benchmarks import ALL_METHODS, RES, save  # noqa: E402

QFILE = ROOT / "data" / "evaluation_questions" / "realworld_questions.jsonl"
MANIFEST = ROOT / "data" / "manifests" / "real_world_pdfs.csv"


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def load_docs(split: str, pdf_dir: Path):
    rows = [r for r in csv.DictReader(open(MANIFEST)) if r["split"] == split]
    parser = PDFParser()
    docs, stats = {}, []
    for r in rows:
        path = pdf_dir / f"{r['doc_id']}.pdf"
        if not path.exists():
            print("missing", path)
            continue
        t = time.perf_counter()
        d = parser.parse(path, filename=path.name, doc_id=r["doc_id"])
        t_parse = time.perf_counter() - t
        clean_document(d)
        docs[r["doc_id"]] = d
        s = d.summary()
        stats.append({"doc_id": r["doc_id"], "domain": r["domain"], "split": split, "pages": d.n_pages,
                      "tables": s["n_tables"], "images": s["n_images"], "visual_pages": s["n_visual_pages"],
                      "ocr_pages": s["ocr_pages"], "parse_s": round(t_parse, 2),
                      "parse_s_per_page": round(t_parse / max(d.n_pages, 1), 3), "max_rss_mb": round(rss_mb(), 1)})
        print(stats[-1])
    return docs, stats


def questions(split: str):
    qs = [json.loads(line) for line in open(QFILE)]
    return [q for q in qs if q["split"] == split]


def evaluate(docs, qs, cfg: ChunkingConfig, methods, reranker, setting: str):
    tc = get_token_counter("sentence-transformers/all-MiniLM-L6-v2")
    chunks = {d: make_chunker(cfg, tc).chunk(doc) for d, doc in docs.items()}
    embs = {k: get_embedder(k) for k in {m.split(":")[1].split("+")[0] for m in methods if ":" in m}}
    vecs = {}
    emb_times = {}
    for k, e in embs.items():
        t = time.perf_counter()
        vecs[k] = {d: e.encode_passages([c.text for c in ch]) for d, ch in chunks.items()}
        emb_times[k] = time.perf_counter() - t
    rows = []
    ans_qs = [q for q in qs if q["answerable"] and q["question_category"] not in ("comparison", "summarization")]

    def make_cover(texts_chunks):
        def cover(qq, i):
            c = texts_chunks[i]
            gold = qq.meta["_pages"]
            if c.doc_id != qq.meta["doc_id"]:
                return set()
            return {0} if any(c.page_start <= p <= c.page_end for p in gold) else set()
        return cover

    if setting == "doc":
        groups = {d: [q for q in ans_qs if q["doc_id"] == d] for d in docs}
        for d, gq in groups.items():
            if not gq:
                continue
            ch = chunks[d]
            Q = [Query(qid=q["question_id"], text=q["question"], n_gold=1,
                       meta={"doc_id": d, "_pages": set(q["supporting_pages"]), "category": q["question_category"],
                             "domain": q["domain"]}) for q in gq]
            r, _ = run_corpus([c.text for c in ch], Q, make_cover(ch), methods, embs, reranker,
                              passage_vecs={k: v[d] for k, v in vecs.items()})
            rows += r
    else:
        ids = list(docs)
        allch = [c for d in ids for c in chunks[d]]
        Q = [Query(qid=q["question_id"], text=q["question"], n_gold=1,
                   meta={"doc_id": q["doc_id"], "_pages": set(q["supporting_pages"]), "category": q["question_category"],
                         "domain": q["domain"]}) for q in ans_qs if q["doc_id"] in docs]
        r, _ = run_corpus([c.text for c in allch], Q, make_cover(allch), methods, embs, reranker,
                          passage_vecs={k: np.vstack([v[d] for d in ids]) for k, v in vecs.items()})
        rows += r
    for x in rows:
        x.pop("_pages", None)
        x["chunking"] = cfg.name
    n_chunks = sum(len(v) for v in chunks.values())
    return rows, chunks, vecs, {"n_chunks": n_chunks, "embed_s": emb_times}


def answerability(docs, qs, chunks, vecs, reranker, split, method_key="minilm"):
    """Top cross-encoder score after hybrid retrieval, restricted to the question's document."""
    from docwise.retrieval.retriever import ChunkCorpus, HybridRetriever

    thr_file = RES / "sufficiency_threshold.json"
    thr = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else None
    rows = []
    for d in docs:
        corpus = ChunkCorpus(embedder=get_embedder(method_key)).build(chunks[d], vectors=vecs[method_key][d])
        ret = HybridRetriever(corpus, reranker=reranker)
        for q in [q for q in qs if q["doc_id"] == d and q["question_category"] not in ("comparison", "summarization")]:
            res = ret.retrieve(q["question"], mode="hybrid", final_k=6, rerank=True, rerank_top_n=20)
            top = max((r.rerank_score for r in res), default=-99)
            rows.append({"question_id": q["question_id"], "doc_id": d, "answerable": q["answerable"], "top_rerank_score": top})
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"realworld_answerability_{split}.csv", index=False)
    meta = {"split": split, "n": len(df), "n_unanswerable": int((~df.answerable).sum()),
            "auc": roc_auc(df[df.answerable].top_rerank_score.tolist(), df[~df.answerable].top_rerank_score.tolist()),
            "threshold_from_qasper_dev": thr}
    if thr is not None:
        meta["at_qasper_threshold"] = binary_report(df.answerable.astype(int).tolist(),
                                                    (df.top_rerank_score >= thr).astype(int).tolist())
    (RES / f"realworld_answerability_{split}__meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--pdf-dir", default=str(Path.home() / ".docwise" / "pdfs"))
    ap.add_argument("--chunking", default="recursive-256")
    ap.add_argument("--chunking-sweep", action="store_true")
    args = ap.parse_args()
    docs, stats = load_docs(args.split, Path(args.pdf_dir))
    pd.DataFrame(stats).to_csv(RES / f"realworld_ingestion_{args.split}__per_doc.csv", index=False)
    qs = questions(args.split)
    reranker = get_reranker()
    if args.chunking_sweep:
        rows = []
        for strat in ("fixed", "recursive"):
            for size in (256, 512, 768):
                cfg = ChunkingConfig(strategy=strat, chunk_size=size, overlap=max(size // 8, 16))
                r, _, _, info = evaluate(docs, qs, cfg, ["bm25", "dense:minilm", "dense:bge", "hybrid:minilm", "hybrid:bge"],
                                         None, "doc")
                for x in r:
                    x["n_chunks_total"] = info["n_chunks"]
                rows += r
                print(cfg.name, info)
        save(f"realworld_chunking_{args.split}", rows, {"experiment": "chunking", "dataset": "real-world PDFs",
                                                         "split": args.split, "n_docs": len(docs),
                                                         "n_questions": len({x['qid'] for x in rows})},
             ["chunking", "method"])
    strategy, size = args.chunking.split("-")
    cfg = ChunkingConfig(strategy=strategy, chunk_size=int(size), overlap=max(int(size) // 8, 16))
    for setting in ("doc", "alldocs"):
        r, chunks, vecs, info = evaluate(docs, qs, cfg, ALL_METHODS, reranker, setting)
        name = f"realworld_retrieval_{args.split}" + ("" if setting == "doc" else "_alldocs")
        save(name, r, {"experiment": "retrieval_methods", "dataset": "real-world PDFs", "split": args.split,
                       "setting": "search only the question's document" if setting == "doc" else "search all documents of the split",
                       "chunking": cfg.name, "n_docs": len(docs), "n_chunks": info["n_chunks"],
                       "embedding_seconds": info["embed_s"], "methods": ALL_METHODS,
                       "relevance": "chunk from gold doc whose page range overlaps annotated supporting pages",
                       "annotation": "LLM-assisted questions; supporting pages located by verbatim anchor; not human-verified"},
             ["method"])
    answerability(docs, qs, chunks, vecs, reranker, args.split)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
