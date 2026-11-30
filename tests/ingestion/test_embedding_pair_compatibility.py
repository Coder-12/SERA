from contextlib import closing
from dataclasses import replace

import pytest

from sera.cli.storage import open_ingestion_storage
from sera.embeddings.manifest import EmbeddingCompatibilityError
from sera.memory.metadata_db import MetadataDB, PaperRecord
from tests.ingestion.test_f2_recovery import pipeline
from tests.ingestion.test_ingest_paper import FakePaperMeta
from tests.unit.test_collection_manifests import MANIFEST


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["simple", "chroma"])
async def test_incompatible_ingestion_never_downloads_skips_or_replaces(
    tmp_path, monkeypatch, backend
):
    db, store = open_ingestion_storage(backend, tmp_path, manifest=MANIFEST)
    with closing(db), closing(store):
        attempt = pipeline(db, store)
        attempt.embedder.manifest = MANIFEST
        paper = FakePaperMeta("known")
        first = await attempt.ingest_paper(paper)
        assert first.success
        before = (
            db.find_paper("known"),
            db.get_chunks_by_paper("known"),
            store.paper_vectors("known"),
        )
        attempt.embedder.manifest = replace(MANIFEST, model="incompatible")

        async def unexpected(*args, **kwargs):
            pytest.fail("Incompatible ingestion reached upstream I/O")

        monkeypatch.setattr(attempt.downloader, "fetch", unexpected)
        for candidate, force in ((FakePaperMeta("new"), False), (paper, False), (paper, True)):
            result = await attempt.ingest_paper(candidate, force=force)
            assert not result.success and "manifest" in result.message
        assert db.find_paper("new") is None
        assert (
            db.find_paper("known"),
            db.get_chunks_by_paper("known"),
            store.paper_vectors("known"),
        ) == before


@pytest.mark.parametrize("backend", ["simple", "chroma"])
def test_existing_catalog_with_missing_manifest_is_preserved(tmp_path, backend):
    db, store = open_ingestion_storage(backend, tmp_path, manifest=MANIFEST)
    with closing(db), closing(store):
        db.upsert_paper(PaperRecord("legacy", "old", [], None, None))
        with closing(db._conn()) as conn:
            conn.execute("DELETE FROM embedding_manifest")
    before = db.db_path.read_bytes()
    with pytest.raises(EmbeddingCompatibilityError):
        open_ingestion_storage(backend, tmp_path, manifest=MANIFEST)
    assert db.db_path.read_bytes() == before


@pytest.mark.parametrize("backend", ["simple", "chroma"])
def test_interrupted_pair_with_catalog_only_requires_review(tmp_path, backend):
    root = tmp_path / ("sera-json" if backend == "simple" else "sera-chroma")
    db = MetadataDB(root / "metadata.db")
    db.init(manifest=MANIFEST)
    db.close()
    before = sorted(root.iterdir())
    with pytest.raises(RuntimeError, match="Incomplete storage pair"):
        open_ingestion_storage(backend, tmp_path, manifest=MANIFEST)
    assert sorted(root.iterdir()) == before


@pytest.mark.parametrize("backend", ["simple", "chroma"])
def test_open_pair_refuses_conflicting_catalog_binding(tmp_path, backend):
    db, store = open_ingestion_storage(backend, tmp_path, manifest=MANIFEST)
    conflict = replace(MANIFEST, revision="inconsistent")
    with closing(db), closing(store):
        with closing(db._conn()) as conn:
            conn.execute("UPDATE embedding_manifest SET manifest = ?", (conflict.to_json(),))
    before = db.db_path.read_bytes()
    for supplied in (MANIFEST, conflict):
        with pytest.raises(EmbeddingCompatibilityError):
            open_ingestion_storage(backend, tmp_path, manifest=supplied)
        assert db.db_path.read_bytes() == before


def test_pair_interrupted_after_vector_binding_is_rejected(tmp_path):
    from sera.memory.simple_adapter import SimpleVectorAdapter

    root = tmp_path / "sera-json"
    path = root / "vectors.json"
    SimpleVectorAdapter(path, manifest=MANIFEST).close()
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="Incomplete storage pair"):
        open_ingestion_storage("simple", tmp_path, manifest=MANIFEST)
    assert path.read_bytes() == before
    assert not (root / "metadata.db").exists()
