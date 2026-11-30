import math
from contextlib import closing
from unittest.mock import Mock

import pytest

from tests.ingestion.test_f2_recovery import assert_consistent, open_stores, pipeline
from tests.ingestion.test_ingest_paper import FakePaperMeta


def stored_embeddings(store, paper_id):
    rows = store._collection.get(where={"paper_id": paper_id}, include=["embeddings", "metadatas"])
    return {
        vector_id: (vector.tolist(), metadata)
        for vector_id, vector, metadata in zip(
            rows["ids"], rows["embeddings"], rows["metadatas"], strict=True
        )
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [1e100, -1e100], ids=["positive", "negative"])
async def test_chroma_rejects_overflow_before_insertion_then_retries(tmp_path, monkeypatch, value):
    db, store = open_stores(tmp_path, "chroma")
    with closing(db), closing(store):
        ingestion = pipeline(db, store)
        other = await ingestion.ingest_paper(FakePaperMeta("other"))
        assert other.success
        other_before = (
            db.find_paper("other"),
            db.get_chunks_by_paper("other"),
            stored_embeddings(store, "other"),
        )

        async def overflow(texts):
            return [[value, 0.25, 0.5] for _ in texts]

        with monkeypatch.context() as patch:
            patch.setattr(ingestion.embedder, "embed_chunks", overflow)
            add = Mock(wraps=store.add_documents)
            patch.setattr(store, "add_documents", add)
            result = await ingestion.ingest_paper(FakePaperMeta("target"))

        paper = db.find_paper("target")
        vectors = stored_embeddings(store, "target")
        assert not result.success and "Embedding failed" in result.message, (
            f"{result.message}; status={paper.status}; insertion calls={add.call_count}; "
            f"stored embeddings={[row[0] for row in vectors.values()]}"
        )
        add.assert_not_called()
        assert paper.status == "pending"
        assert vectors == {}
        pending = db.get_chunks_by_paper("target")
        assert pending and all(chunk.text and chunk.vector_id is None for chunk in pending)
        pending_texts = {chunk.chunk_id: chunk.text for chunk in pending}

    db, store = open_stores(tmp_path, "chroma")
    with closing(db), closing(store):
        assert db.find_paper("target").status == "pending"
        assert stored_embeddings(store, "target") == {}
        assert {chunk.chunk_id: chunk.text for chunk in db.get_chunks_by_paper("target")} == (
            pending_texts
        )

        retry = await pipeline(db, store).ingest_paper(FakePaperMeta("target"))
        assert retry.success
        assert_consistent(db, store, "target", retry.vector_ids)
        assert {chunk.chunk_index: chunk.text for chunk in db.get_chunks_by_paper("target")} == (
            {chunk.chunk_index: chunk.text for chunk in pending}
        )
        healthy = stored_embeddings(store, "target")
        assert set(healthy) == set(retry.vector_ids)
        assert all(math.isfinite(value) for row, _ in healthy.values() for value in row)
        assert (
            db.find_paper("other"),
            db.get_chunks_by_paper("other"),
            stored_embeddings(store, "other"),
        ) == other_before
