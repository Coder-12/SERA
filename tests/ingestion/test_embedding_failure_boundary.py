from unittest.mock import AsyncMock, Mock

import pytest

from sera.embeddings import embedder as module
from tests.ingestion.test_f2_recovery import assert_consistent, open_stores, pipeline
from tests.ingestion.test_ingest_paper import TEST_MANIFEST, FakeEmbedder, FakePaperMeta


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["empty", "short", "excess", "empty-vector", "dimension", "nan", "inf", "text", "bool"]
)
async def test_invalid_embeddings_fail_before_vector_insertion(tmp_path, monkeypatch, kind):
    db, store = open_stores(tmp_path)
    attempt = pipeline(db, store)
    shim = Mock(side_effect=AssertionError("no synthetic embeddings"))
    monkeypatch.setattr(module, "SentenceTransformer", Mock(return_value=object()))
    monkeypatch.setattr(module.Embedder, "_shim_embed", shim)
    add = Mock(wraps=store.add_documents)
    monkeypatch.setattr(store, "add_documents", add)

    async def invalid(texts):
        n = len(texts)
        assert n > 1
        batch = [[float(i), 1.0, 0.0] for i in range(n)]
        if kind == "empty":
            return []
        if kind == "short":
            return batch[:-1]
        if kind == "excess":
            return batch + [[2.0, 1.0, 0.0]]
        batch[-1] = {
            "empty-vector": [],
            "dimension": [1.0],
            "nan": [float("nan"), 0.0, 0.0],
            "inf": [0.0, float("inf"), 0.0],
            "text": ["123", 0.0, 0.0],
            "bool": [True, 0.0, 0.0],
        }[kind]
        return batch

    attempt.embedder = type(
        "TestEmbedder", (), {"embed_chunks": staticmethod(invalid), "manifest": TEST_MANIFEST}
    )()
    result = await attempt.ingest_paper(FakePaperMeta("target"))
    assert not result.success and "Embedding failed" in result.message
    add.assert_not_called()
    shim.assert_not_called()
    assert db.find_paper("target").status == "pending"
    assert all(chunk.text and chunk.vector_id is None for chunk in db.get_chunks_by_paper("target"))
    assert not store.paper_vectors("target")


@pytest.mark.asyncio
async def test_forced_embedding_failure_then_healthy_retry_preserves_unrelated_paper(
    tmp_path, monkeypatch
):
    db, store = open_stores(tmp_path)
    target, other = FakePaperMeta("target"), FakePaperMeta("other")
    attempt = pipeline(db, store)
    first = await attempt.ingest_paper(target)
    unrelated = await attempt.ingest_paper(other)
    assert first.success and unrelated.success
    saved_other = (
        db.find_paper("other"),
        db.get_chunks_by_paper("other"),
        store.paper_vectors("other"),
    )
    fallback = FakeEmbedder()
    secret = "fake-test-only-pipeline-secret"

    async def fail_batch(texts):
        if len(texts) > 1:
            raise RuntimeError(secret)
        return await fallback.embed_chunks(texts)

    embed = AsyncMock(side_effect=fail_batch)
    monkeypatch.setattr(attempt.embedder, "embed_chunks", embed)
    add = Mock(wraps=store.add_documents)
    monkeypatch.setattr(store, "add_documents", add)

    result = await attempt.ingest_paper(target, force=True)

    assert not result.success and "Embedding failed" in result.message
    assert secret not in result.message and all(secret not in error for error in result.errors)
    embed.assert_awaited_once()
    add.assert_not_called()
    db.close()
    store.close()
    db, store = open_stores(tmp_path)
    assert db.find_paper("target").status == "pending"
    pending = db.get_chunks_by_paper("target")
    assert pending and all(chunk.text and chunk.vector_id is None for chunk in pending)
    assert not store.paper_vectors("target")

    retry = await pipeline(db, store).ingest_paper(target)
    assert retry.success and set(retry.vector_ids).isdisjoint(first.vector_ids)
    assert_consistent(db, store, "target", retry.vector_ids)
    assert (
        db.find_paper("other"),
        db.get_chunks_by_paper("other"),
        store.paper_vectors("other"),
    ) == saved_other
