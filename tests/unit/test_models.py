"""Tests that load the real pretrained models (marker: models)."""
import numpy as np
import pytest

pytestmark = pytest.mark.models


def test_minilm_and_bge_embeddings_are_normalised():
    from docwise.embeddings.encoder import get_embedder

    for key, dim in (("minilm", 384), ("bge", 768)):
        e = get_embedder(key)
        v = e.encode_passages(["Revenue grew in 2025.", "Insurance exclusions"])
        assert v.shape == (2, dim)
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert get_embedder("bge").query_prefix.startswith("Represent this sentence")
    q = get_embedder("minilm").encode_queries(["How much did revenue grow?"])[0]
    p = get_embedder("minilm").encode_passages(["Revenue grew by 140 percent.", "The cat sat on the mat."])
    assert p[0] @ q > p[1] @ q


def test_cross_encoder_prefers_relevant_passage():
    from docwise.reranking.cross_encoder import get_reranker

    s = get_reranker().score("What are the exclusions of the policy?",
                             ["Exclusions under the policy: cosmetic surgery and dental treatment.",
                              "The company hired 120 employees in Pune."])
    assert s[0] > s[1]
