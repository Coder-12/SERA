import sqlite3
from contextlib import closing
from unittest.mock import Mock

import chromadb
import pytest

from sera.memory.chroma_adapter import ChromaAdapter
from tests.ingestion.test_f2_recovery import open_stores, pipeline
from tests.ingestion.test_ingest_paper import TEST_MANIFEST, FakePaperMeta


def catalog_state(db):
    with closing(sqlite3.connect(db.db_path)) as conn:
        return tuple(conn.iterdump())


def vector_state(store):
    result = store._collection.get(include=["metadatas", "embeddings"])
    embeddings = result["embeddings"]
    return (
        result["ids"],
        result["metadatas"],
        embeddings.tolist() if embeddings is not None else None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ephemeral", "remote-uncertified"])
@pytest.mark.parametrize("force", [False, True], ids=["new", "force-completed"])
async def test_unsupported_backend_rejected_before_mutation(tmp_path, monkeypatch, mode, force):
    db, supported = open_stores(tmp_path)
    if force:
        complete = await pipeline(db, supported).ingest_paper(FakePaperMeta("target"))
        assert complete.success and complete.vector_ids
    url = None
    if mode == "remote-uncertified":
        # Exercise remote configuration without creating any network client.
        monkeypatch.setattr(ChromaAdapter, "_init_client", lambda self: chromadb.EphemeralClient())
        url = "https://offline.example"
    rejected = ChromaAdapter(
        f"sera-preflight-{mode}-{force}", chroma_api_url=url, manifest=TEST_MANIFEST
    )
    rejected._collection.add(
        ids=["existing-vector"],
        embeddings=[[1.0, 0.0, 0.0]],
        metadatas=[{"paper_id": "target" if force else "other", "chunk_id": "existing"}],
    )
    persist = Mock(wraps=rejected.persist)
    monkeypatch.setattr(rejected, "persist", persist)
    before = catalog_state(db), vector_state(rejected), supported.storage_path.exists()
    supported_bytes = supported.storage_path.read_bytes() if before[2] else None

    result = await pipeline(db, rejected).ingest_paper(FakePaperMeta("target"), force=force)

    assert not result.success
    assert "requires a local persistent Chroma client" in result.message
    assert (catalog_state(db), vector_state(rejected), supported.storage_path.exists()) == before
    if force:
        assert db.find_paper("target").status == "complete"
        assert supported.storage_path.read_bytes() == supported_bytes
    else:
        assert db.find_paper("target") is None and db.count_chunks() == 0
    persist.assert_not_called()
