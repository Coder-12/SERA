# Path: tests/integration/test_embedder.py
"""
Unit tests for sera.embeddings.embedder.Embedder

Covers:
  ✅ SentenceTransformer backend (local)
  ✅ OpenAI missing-client rejection (mocked)
  ✅ Explicit deterministic shim
  ✅ Async batching and retry logic
"""

import numpy as np
import pytest

from sera.embeddings.embedder import Embedder, EmbedderConfig


@pytest.mark.asyncio
async def test_sentence_transformer_embedding():
    """Test embedding a few sample texts using SentenceTransformer backend."""
    cfg = EmbedderConfig(
        backend="sentence-transformers", model_name="all-MiniLM-L6-v2", batch_size=4
    )
    emb = Embedder(cfg)
    texts = ["Transformers are powerful.", "Sentence embeddings test.", "Async embedding works."]
    results = await emb.embed_chunks(texts)

    assert isinstance(results, list)
    assert len(results) == len(texts)
    assert all(isinstance(v, list) for v in results)
    assert all(len(v) > 0 for v in results)
    print(f"\n✅ SentenceTransformer produced {len(results)} embeddings (dim={len(results[0])}).")


@pytest.mark.asyncio
async def test_explicit_shim_is_deterministic():
    """Force shim backend and verify deterministic vector output."""
    cfg = EmbedderConfig(backend="shim")
    emb = Embedder(cfg)
    texts = ["shim test one", "shim test two"]
    results = await emb.embed_chunks(texts)

    assert len(results) == 2
    assert all(len(v) == 384 for v in results)
    assert results[0] != results[1], "Shim embeddings should differ per text"
    assert results == await emb.embed_chunks(texts)


def test_openai_missing_client_fails_closed(monkeypatch):
    monkeypatch.setattr("sera.embeddings.embedder._HAS_OPENAI", False)
    with pytest.raises(RuntimeError, match="OpenAI"):
        Embedder(EmbedderConfig(backend="openai"))


@pytest.mark.asyncio
async def test_batch_retry_logic(monkeypatch):
    """Simulate a batch encoding failure and ensure retry logic triggers."""
    cfg = EmbedderConfig(
        backend="sentence-transformers",
        model_name="all-MiniLM-L6-v2",
        batch_size=2,
        retry_attempts=2,
        retry_backoff=0.1,
    )
    emb = Embedder(cfg)

    called = {"count": 0}
    texts = ["retry test one", "retry test two"]
    expected = {texts[0]: [1.0] * 384, texts[1]: [2.0] * 384}

    def fake_encode(batch, **kwargs):
        called["count"] += 1
        if called["count"] == 1:
            raise RuntimeError("Simulated batch failure")
        return np.array([expected[text] for text in batch])

    monkeypatch.setattr(emb._model, "encode", fake_encode)
    results = await emb.embed_chunks(texts)

    assert results == [expected[text] for text in texts]
    assert called["count"] == 2
