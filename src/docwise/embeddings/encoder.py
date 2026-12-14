"""Embedding generation with pretrained Sentence-Transformers models (no training).

Model-specific handling:
  * MiniLM (all-MiniLM-L6-v2): no instruction, 384-d, max 256 word-pieces.
  * BGE (bge-base-en-v1.5): queries get the recommended retrieval instruction, passages don't; 768-d.
Vectors are L2-normalised so inner product == cosine similarity (FAISS IndexFlatIP).
"""
from __future__ import annotations

import logging
import threading
import time
from functools import lru_cache

import numpy as np

from docwise.config import get_settings

log = logging.getLogger(__name__)
_lock = threading.Lock()


@lru_cache(maxsize=4)
def _load_model(model_id: str, max_seq_length: int):
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(model_id, device="cpu")
    m.max_seq_length = max_seq_length
    return m


class Embedder:
    def __init__(self, key: str = "minilm", model_cfg: dict | None = None):
        cfg = model_cfg or get_settings()["embeddings"][key]
        self.key = key
        self.model_id = cfg["model_id"]
        self.dim = int(cfg["dim"])
        self.max_seq_length = int(cfg.get("max_seq_length", 256))
        self.query_prefix = cfg.get("query_prefix", "") or ""
        self.passage_prefix = cfg.get("passage_prefix", "") or ""
        self.normalize = bool(cfg.get("normalize", True))
        self.last_encode_seconds = 0.0

    @property
    def model(self):
        with _lock:
            return _load_model(self.model_id, self.max_seq_length)

    def tokenizer(self):
        return self.model.tokenizer

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        t = time.perf_counter()
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        v = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=self.normalize,
                              convert_to_numpy=True, show_progress_bar=False)
        self.last_encode_seconds = time.perf_counter() - t
        return v.astype("float32")

    def encode_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts], batch_size)

    def encode_queries(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts], batch_size)


@lru_cache(maxsize=4)
def get_embedder(key: str = "minilm") -> Embedder:
    return Embedder(key)
