"""Cross-encoder reranking (cross-encoder/ms-marco-MiniLM-L-6-v2).

A bi-encoder embeds query and passage separately; a cross-encoder reads them *together* and
outputs one relevance logit, which is more accurate but O(candidates) model calls per query –
so we only rerank the top-N fused candidates.
The output is an uncalibrated logit (higher = more relevant), not a probability.
"""
from __future__ import annotations

import threading
import time
from functools import lru_cache

from docwise.config import get_settings
from docwise.types import RetrievedChunk

_lock = threading.Lock()


@lru_cache(maxsize=2)
def _load(model_id: str, max_length: int):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_id, max_length=max_length, device="cpu")


class Reranker:
    def __init__(self, model_id: str | None = None, max_length: int | None = None, batch_size: int | None = None):
        cfg = get_settings()["reranker"]
        self.model_id = model_id or cfg["model_id"]
        self.max_length = max_length or cfg["max_length"]
        self.batch_size = batch_size or cfg["batch_size"]
        self.last_seconds = 0.0

    @property
    def model(self):
        with _lock:
            return _load(self.model_id, self.max_length)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        t = time.perf_counter()
        s = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size, show_progress_bar=False)
        self.last_seconds = time.perf_counter() - t
        return [float(x) for x in s]

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        scores = self.score(query, [c.chunk.text for c in candidates])
        for c, s in zip(candidates, scores):
            c.rerank_score = s
            c.score = s
        ranked = sorted(candidates, key=lambda c: -c.score)[:top_k]
        for i, c in enumerate(ranked, 1):
            c.rank = i
        return ranked


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker()
