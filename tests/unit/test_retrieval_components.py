import numpy as np
import pytest

from docwise.indexing.indexes import BM25Index, DenseIndex, bm25_tokenize
from docwise.retrieval.retriever import ChunkCorpus, HybridRetriever, reciprocal_rank_fusion
from docwise.types import Chunk

TEXTS = ["Revenue grew to 240 crore in 2025", "The insurance policy excludes cosmetic surgery",
         "Scholarship eligibility requires 85 percent marks", "Transformers use self attention layers"]


def test_rrf_math():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert fused[2] == pytest.approx(1 / 62)
    assert [i for i, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 1]], k=60)][0] == 1


def test_bm25_and_tokenizer():
    assert bm25_tokenize("What is the Revenue in 2025?") == ["revenue", "2025"]
    idx = BM25Index(TEXTS)
    assert idx.search("cosmetic surgery exclusions", 2)[0][0] == 1
    mask = np.array([True, False, True, True])
    assert all(i != 1 for i, _ in idx.search("cosmetic surgery", 3, mask))


def test_faiss_dense_index(hash_embedder):
    v = hash_embedder.encode_passages(TEXTS)
    idx = DenseIndex(v.shape[1])
    idx.add(v)
    q = hash_embedder.encode_queries(["scholarship eligibility marks"])[0]
    assert idx.search(q, 1)[0][0] == 2
    mask = np.array([True, True, False, True])
    assert idx.search(q, 4, mask)[0][0] != 2


def test_hybrid_retriever_and_doc_filter(hash_embedder):
    chunks = [Chunk(chunk_id=f"c{i}", doc_id="A" if i < 2 else "B", filename="x.pdf", text=t, page_start=i + 1,
                    page_end=i + 1) for i, t in enumerate(TEXTS)]
    corpus = ChunkCorpus(embedder=hash_embedder).build(chunks)
    r = HybridRetriever(corpus)
    res = r.retrieve("revenue 2025 crore", mode="hybrid", final_k=2, rerank=False)
    assert res[0].chunk.chunk_id == "c0" and res[0].rrf_score > 0 and res[0].dense_rank and res[0].bm25_rank
    res_b = r.retrieve("revenue 2025 crore", mode="hybrid", final_k=4, rerank=False, doc_ids={"B"})
    assert all(x.chunk.doc_id == "B" for x in res_b)
    assert r.retrieve("x", mode="bm25", final_k=2, rerank=False) == []
    with pytest.raises(ValueError):
        r.retrieve("x", mode="nope")
