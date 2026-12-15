"""BM25, dense, and hybrid (Reciprocal Rank Fusion) retrieval + optional cross-encoder reranking.

Why RRF?  BM25 scores (unbounded, corpus dependent) and cosine similarities (-1..1) live on
different scales, so adding raw scores is meaningless. RRF uses only ranks:

    RRF(d) = sum_over_retrievers 1 / (k + rank_r(d)),   k = 60 (Cormack et al., 2009)

It needs no score normalisation or tuning and is robust when one retriever misses a document.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from docwise.embeddings.encoder import Embedder
from docwise.indexing.indexes import BM25Index, DenseIndex
from docwise.types import Chunk, RetrievedChunk


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60, weights: Optional[list[float]] = None) -> list[tuple[int, float]]:
    """Fuse several ranked lists of item ids. Returns [(id, score)] sorted by fused score."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for r, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + w / (k + r)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class ChunkCorpus:
    """Chunks + both indexes for one embedding model. Rebuilt on document removal."""
    embedder: Embedder
    chunks: list[Chunk] = field(default_factory=list)
    vectors: Optional[np.ndarray] = None
    dense: Optional[DenseIndex] = None
    bm25: Optional[BM25Index] = None
    build_seconds: dict = field(default_factory=dict)

    def build(self, chunks: list[Chunk], vectors: Optional[np.ndarray] = None) -> "ChunkCorpus":
        self.chunks = list(chunks)
        t = time.perf_counter()
        if vectors is None:
            vectors = self.embedder.encode_passages([c.text for c in self.chunks])
        t_emb = time.perf_counter() - t
        t = time.perf_counter()
        self.vectors = vectors
        self.dense = DenseIndex(self.embedder.dim)
        self.dense.add(vectors)
        t_faiss = time.perf_counter() - t
        t = time.perf_counter()
        self.bm25 = BM25Index([c.text for c in self.chunks])
        t_bm25 = time.perf_counter() - t
        self.build_seconds = {"embedding_s": t_emb, "faiss_s": t_faiss, "bm25_s": t_bm25}
        return self

    def mask(self, doc_ids: Optional[set[str]]) -> Optional[np.ndarray]:
        if doc_ids is None or (doc_ids and all(c.doc_id in doc_ids for c in self.chunks)):
            return None
        return np.array([c.doc_id in doc_ids for c in self.chunks], dtype=bool)


class HybridRetriever:
    def __init__(self, corpus: ChunkCorpus, reranker=None, rrf_k: int = 60):
        self.corpus = corpus
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.last_timings: dict = {}

    def bm25(self, query: str, k: int, doc_ids=None) -> list[RetrievedChunk]:
        hits = self.corpus.bm25.search(query, k, self.corpus.mask(doc_ids)) if self.corpus.bm25 else []
        return [RetrievedChunk(chunk=self.corpus.chunks[i], score=s, rank=r, bm25_rank=r, bm25_score=s)
                for r, (i, s) in enumerate(hits, 1)]

    def dense(self, query: str, k: int, doc_ids=None, qvec=None) -> list[RetrievedChunk]:
        if not self.corpus.dense:
            return []
        if qvec is None:
            qvec = self.corpus.embedder.encode_queries([query])[0]
        hits = self.corpus.dense.search(qvec, k, self.corpus.mask(doc_ids))
        return [RetrievedChunk(chunk=self.corpus.chunks[i], score=s, rank=r, dense_rank=r, dense_score=s)
                for r, (i, s) in enumerate(hits, 1)]

    def retrieve(self, query: str, mode: str = "hybrid", k_dense: int = 30, k_bm25: int = 30,
                 final_k: int = 6, rerank: bool = True, rerank_top_n: int = 20,
                 doc_ids: Optional[set[str]] = None) -> list[RetrievedChunk]:
        t0 = time.perf_counter()
        timings = {}
        if mode == "bm25":
            cands = self.bm25(query, max(k_bm25, final_k), doc_ids)
        elif mode == "dense":
            cands = self.dense(query, max(k_dense, final_k), doc_ids)
        elif mode == "hybrid":
            d = self.dense(query, k_dense, doc_ids)
            b = self.bm25(query, k_bm25, doc_ids)
            pos = {id(c): i for i, c in enumerate(self.corpus.chunks)}
            by_idx: dict[int, RetrievedChunk] = {}
            for rc in d + b:
                i = pos[id(rc.chunk)]
                cur = by_idx.setdefault(i, RetrievedChunk(chunk=rc.chunk, score=0.0, rank=0))
                if rc.dense_rank is not None:
                    cur.dense_rank, cur.dense_score = rc.dense_rank, rc.dense_score
                if rc.bm25_rank is not None:
                    cur.bm25_rank, cur.bm25_score = rc.bm25_rank, rc.bm25_score
            fused = reciprocal_rank_fusion([[pos[id(x.chunk)] for x in d], [pos[id(x.chunk)] for x in b]], k=self.rrf_k)
            cands = []
            for r, (i, s) in enumerate(fused, 1):
                rc = by_idx[i]
                rc.rrf_score, rc.score, rc.rank = s, s, r
                cands.append(rc)
        else:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000
        if rerank and self.reranker is not None and cands:
            t1 = time.perf_counter()
            out = self.reranker.rerank(query, cands[:rerank_top_n], final_k)
            timings["rerank_ms"] = (time.perf_counter() - t1) * 1000
        else:
            out = cands[:final_k]
            for r, c in enumerate(out, 1):
                c.rank = r
        self.last_timings = timings
        return out
