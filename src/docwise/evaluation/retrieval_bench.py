"""Generic retrieval benchmark runner used by all dataset experiments.

For a corpus (list of passage texts) and its queries, it runs every requested method:
    bm25 | dense:<model> | hybrid:<model> | hybrid:<model>+rerank | dense:<model>+rerank
and returns per-query metric rows, so dataset-specific code only has to say which retrieved
passage covers which gold evidence item.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from docwise.evaluation.metrics import retrieval_scores
from docwise.indexing.indexes import BM25Index, bm25_tokenize
from docwise.retrieval.retriever import reciprocal_rank_fusion


WORD_BUDGETS = (500, 1000, 1500)


@dataclass
class Query:
    qid: str
    text: str
    n_gold: int
    meta: dict


def _topk(scores: np.ndarray, k: int) -> list[int]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return [int(i) for i in idx[np.argsort(-scores[idx])]]


def run_corpus(texts: list[str], queries: list[Query], cover: Callable[[Query, int], set],
               methods: list[str], embedders: dict, reranker=None, k_candidates: int = 30,
               rerank_top_n: int = 20, eval_k: int = 10, rrf_k: int = 60,
               passage_vecs: Optional[dict] = None) -> tuple[list[dict], dict]:
    """Return (rows, timing). rows: one dict per (query, method) with metrics + latency."""
    timing = {"embed_s": {}, "bm25_build_s": 0.0}
    t = time.perf_counter()
    bm25 = BM25Index(texts)
    timing["bm25_build_s"] = time.perf_counter() - t
    vecs = dict(passage_vecs or {})
    for key, emb in embedders.items():
        if key not in vecs and any(key in m for m in methods):
            t = time.perf_counter()
            vecs[key] = emb.encode_passages(texts, batch_size=32)
            timing["embed_s"][key] = time.perf_counter() - t
    qvecs = {}
    for key, emb in embedders.items():
        if key in vecs:
            qvecs[key] = emb.encode_queries([q.text for q in queries])
    rows = []
    for qi, q in enumerate(queries):
        cache = {}
        t = time.perf_counter()
        qt = bm25_tokenize(q.text)
        bm = bm25.bm25.get_scores(qt) if (bm25.bm25 and qt) else np.zeros(len(texts))
        bm_rank = [i for i in _topk(np.asarray(bm), k_candidates) if bm[i] > 0]
        bm_ms = (time.perf_counter() - t) * 1000
        for m in methods:
            base, _, rr = m.partition("+")
            t = time.perf_counter()
            if base == "bm25":
                ranking, lat = bm_rank, bm_ms
            else:
                kind, model = base.split(":")
                if (kind, model) not in cache:
                    t1 = time.perf_counter()
                    dense_rank = _topk(vecs[model] @ qvecs[model][qi], k_candidates)
                    d_ms = (time.perf_counter() - t1) * 1000
                    if kind == "dense":
                        cache[(kind, model)] = (dense_rank, d_ms)
                    else:
                        t2 = time.perf_counter()
                        fused = [i for i, _ in reciprocal_rank_fusion([dense_rank, bm_rank], k=rrf_k)]
                        cache[(kind, model)] = (fused, d_ms + bm_ms + (time.perf_counter() - t2) * 1000)
                ranking, lat = cache[(kind, model)]
            rerank_ms = 0.0
            if rr == "rerank" and reranker is not None and ranking:
                cand = ranking[:rerank_top_n]
                t3 = time.perf_counter()
                sc = reranker.score(q.text, [texts[i] for i in cand])
                rerank_ms = (time.perf_counter() - t3) * 1000
                order = np.argsort(-np.asarray(sc))
                ranking = [cand[o] for o in order]
                top_score = float(max(sc))
            else:
                top_score = None
            covered = [cover(q, i) for i in ranking[:eval_k]]
            sc = retrieval_scores(covered, q.n_gold, ks=(1, 3, 5, 10))
            ctx_tokens = sum(len(texts[i].split()) for i in ranking[:5])
            # Budget-matched recall: chunks are taken in rank order while the total context stays within
            # B words. Removes the advantage large chunks get from simply covering more text per rank.
            budget = {}
            for B in WORD_BUDGETS:
                used, got = 0, set()
                for i in ranking:
                    w = len(texts[i].split())
                    if used + w > B:
                        break
                    used += w
                    got |= cover(q, i)
                budget[f"r@{B}w"] = len(got) / q.n_gold if q.n_gold else 0.0
            rows.append({"qid": q.qid, "method": m, **sc, **budget, "retrieval_ms": lat, "rerank_ms": rerank_ms,
                         "top5_words": ctx_tokens, "top_rerank_score": top_score, **q.meta})
    return rows, timing
