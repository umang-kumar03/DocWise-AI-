"""FAISS dense index and BM25 keyword index over chunks.

Both indexes store positions into the same ``chunks`` list so results can be fused by chunk id.
Indexes support removal by rebuilding from the remaining chunks (cheap at portfolio scale and
avoids stale vectors — removed documents can never be retrieved again).
"""
from __future__ import annotations

import pickle
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
# Small English stop-word list: BM25 already down-weights frequent terms through IDF,
# but removing these keeps short queries focused.
STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the this to was were
will with what which who whom how why when where does did do can could should would than then there these those
""".split())


def bm25_tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class DenseIndex:
    """Exact inner-product search (vectors are normalised -> cosine). Exact search is the right
    choice below ~1e5-1e6 vectors; IVF/HNSW would only add approximation error at this scale."""

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)

    def add(self, vectors: np.ndarray) -> None:
        if len(vectors):
            self.index.add(np.ascontiguousarray(vectors, dtype="float32"))

    def search(self, query_vec: np.ndarray, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        n = self.index.ntotal
        if n == 0:
            return []
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype="float32")
        if allowed is not None:
            # filtered search: score only the allowed subset (selected documents)
            idx = np.flatnonzero(allowed)
            if idx.size == 0:
                return []
            vecs = self.index.reconstruct_batch(idx) if hasattr(self.index, "reconstruct_batch") else \
                np.vstack([self.index.reconstruct(int(i)) for i in idx])
            scores = vecs @ q[0]
            order = np.argsort(-scores)[:k]
            return [(int(idx[o]), float(scores[o])) for o in order]
        scores, ids = self.index.search(q, min(k, n))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def save(self, path: Path) -> None:
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        idx = faiss.read_index(str(path))
        obj = cls(idx.d)
        obj.index = idx
        return obj


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.tokens = [bm25_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(self.tokens, k1=k1, b=b) if any(self.tokens) else None

    def search(self, query: str, k: int, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        q = bm25_tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        # Okapi IDF is zero for a term in one of two passages and can be
        # negative for a single passage. Keep actual matches in tiny indexes.
        if (len(self.tokens) if allowed is None else np.count_nonzero(allowed)) <= 2 and not np.any(
            scores > 0 if allowed is None else scores[allowed] > 0
        ):
            terms = set(q)
            scores = np.array([len(terms.intersection(words)) for words in self.tokens], dtype=float)
        if allowed is not None:
            scores = np.where(allowed, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.tokens, f)
