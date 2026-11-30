import asyncio
import os
import signal
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path

import pytest

from sera.ingestion.pipeline import IngestionPipeline
from sera.memory.chroma_adapter import ChromaAdapter
from sera.memory.metadata_db import MetadataDB
from sera.memory.simple_adapter import SimpleVectorAdapter
from sera.utils.chunker import Chunker
from tests.ingestion.test_ingest_paper import (
    TEST_MANIFEST,
    FakeDownloader,
    FakeEmbedder,
    FakePaperMeta,
    FakeParser,
    FakeRetriever,
)


def open_stores(path, backend="json"):
    db = MetadataDB(path / "metadata.sqlite")
    db.init(manifest=TEST_MANIFEST)
    store = (
        SimpleVectorAdapter(path / "vectors.json", autosave=True, manifest=TEST_MANIFEST)
        if backend == "json"
        else ChromaAdapter("sera-f2-recovery", persist_path=path / "chroma", manifest=TEST_MANIFEST)
    )
    return db, store


def pipeline(db, store):
    return IngestionPipeline(
        FakeRetriever(),
        FakeDownloader(),
        FakeParser(),
        Chunker(100, 20),
        FakeEmbedder(),
        store,
        db,
    )


def assert_consistent(db, store, paper, expected_ids):
    assert db.find_paper(paper).status == "complete"
    chunks = db.get_chunks_by_paper(paper)
    assert chunks and all(chunk.text for chunk in chunks)
    assert len(chunks) == len(expected_ids) == len(set(expected_ids))
    assert {chunk.vector_id for chunk in chunks} == set(expected_ids)
    assert store.paper_vectors(paper) == {chunk.vector_id: chunk.chunk_id for chunk in chunks}
    with closing(sqlite3.connect(db.db_path)) as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert {row[0] for row in conn.execute("SELECT vector_id FROM vectors")} == {
            row[0]
            for row in conn.execute("SELECT vector_id FROM chunks WHERE vector_id IS NOT NULL")
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary",
    [
        "paper",
        "chunks",
        "partial",
        "short",
        "reversed",
        "link",
        "persist",
        "complete",
    ],
)
async def test_failure_then_reopen_and_retry(tmp_path, monkeypatch, boundary):
    db, store = open_stores(tmp_path)
    other = await pipeline(db, store).ingest_paper(FakePaperMeta("other"))
    assert_consistent(db, store, "other", other.vector_ids)
    other_before = (db.get_chunks_by_paper("other"), store.paper_vectors("other"))

    def fail(*args, **kwargs):
        raise RuntimeError("injected F2 boundary failure")

    with monkeypatch.context() as patch:
        if boundary in {"paper", "chunks", "link", "complete"}:
            patch.setattr(
                db,
                {
                    "paper": "upsert_paper",
                    "chunks": "add_chunks",
                    "link": "link_vector",
                    "complete": "mark_complete",
                }[boundary],
                fail,
            )
        elif boundary == "persist":
            patch.setattr(store, "persist", fail)
        else:
            add = store.add_documents

            def faulty_add(vectors, metadata, *, manifest):
                if boundary == "partial":
                    add(vectors[:1], metadata[:1], manifest=manifest)
                    raise RuntimeError("inserted a durable partial batch")
                ids = add(vectors, metadata, manifest=manifest)
                return ids[:-1] if boundary == "short" else list(reversed(ids))

            patch.setattr(store, "add_documents", faulty_add)
        failed = await pipeline(db, store).ingest_paper(FakePaperMeta("target"))
        assert not failed.success

    db.close()
    # Reopen from disk without flushing any failed in-memory write.
    db, store = open_stores(tmp_path)
    pending = db.find_paper("target")
    if boundary == "paper":
        assert pending is None
    else:
        assert pending is not None and pending.status == "pending"
    stale = set(store.paper_vectors("target"))
    retry = await pipeline(db, store).ingest_paper(FakePaperMeta("target"))
    assert retry.success and retry.vector_ids
    assert stale.isdisjoint(retry.vector_ids)
    assert_consistent(db, store, "target", retry.vector_ids)
    assert (db.get_chunks_by_paper("other"), store.paper_vectors("other")) == other_before
    skipped = await pipeline(db, store).ingest_paper(FakePaperMeta("target"))
    assert skipped.success and skipped.n_vectors == 0
    assert_consistent(db, store, "target", retry.vector_ids)


@pytest.mark.asyncio
async def test_interrupted_cleanup_can_be_retried(tmp_path, monkeypatch):
    db, store = open_stores(tmp_path)
    paper = FakePaperMeta("target")
    first = await pipeline(db, store).ingest_paper(paper)
    assert_consistent(db, store, "target", first.vector_ids)
    delete = store.delete_by_id

    def partial_delete(ids):
        delete(ids[:1])
        raise RuntimeError("cleanup interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(store, "delete_by_id", partial_delete)
        assert not (await pipeline(db, store).ingest_paper(paper, force=True)).success
    db.close()
    store.close()
    db, store = open_stores(tmp_path)
    assert db.find_paper("target").status == "pending"
    assert {c.vector_id for c in db.get_chunks_by_paper("target")} == set(first.vector_ids)
    assert len(store.paper_vectors("target")) == len(first.vector_ids) - 1
    result = await pipeline(db, store).ingest_paper(paper)
    assert result.success and set(first.vector_ids).isdisjoint(result.vector_ids)
    assert_consistent(db, store, "target", result.vector_ids)


@pytest.mark.asyncio
async def test_same_paper_serializes_across_pipelines(tmp_path):
    db, store = open_stores(tmp_path)
    first, second = pipeline(db, store), pipeline(db, store)
    results = await asyncio.gather(
        first.ingest_paper(FakePaperMeta("target")), second.ingest_paper(FakePaperMeta("target"))
    )
    assert all(r.success for r in results)
    [written] = [r for r in results if r.vector_ids]
    assert_consistent(db, store, "target", written.vector_ids)


@pytest.mark.asyncio
async def test_cancelled_attempt_keeps_lock_until_storage_finishes(tmp_path, monkeypatch):
    db, store = open_stores(tmp_path)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    add = store.add_documents

    def slow_add(vectors, metadata, *, manifest):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return add(vectors, metadata, manifest=manifest)

    monkeypatch.setattr(store, "add_documents", slow_add)
    paper = FakePaperMeta("target")
    first = asyncio.create_task(pipeline(db, store).ingest_paper(paper))
    await asyncio.wait_for(started.wait(), 5)
    first.cancel()
    waiting = asyncio.create_task(pipeline(db, store).ingest_paper(paper))
    try:
        await asyncio.sleep(0)
        assert not first.done() and not waiting.done()
        assert db.find_paper("target").status == "pending"
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, 5)
    result = await asyncio.wait_for(waiting, 5)
    assert result.success and result.n_vectors == 0
    assert_consistent(db, store, "target", list(store.paper_vectors("target")))


@pytest.mark.asyncio
async def test_cleanup_refuses_cross_paper_vector_link(tmp_path):
    db, store = open_stores(tmp_path)
    target, other = FakePaperMeta("target"), FakePaperMeta("other")
    first = await pipeline(db, store).ingest_paper(target)
    unrelated = await pipeline(db, store).ingest_paper(other)
    assert first.success and unrelated.success
    db.link_vector(db.get_chunks_by_paper("other")[0].chunk_id, first.vector_ids[0])
    before = (db.get_chunks_by_paper("other"), store.paper_vectors("other"))
    blocked = await pipeline(db, store).ingest_paper(target, force=True)
    assert not blocked.success and "linked to another paper" in blocked.message
    assert set(store.paper_vectors("target")) == set(first.vector_ids)
    assert (db.get_chunks_by_paper("other"), store.paper_vectors("other")) == before


def run_crashing_ingest(path, backend):
    db, store = open_stores(path, backend)
    add = store.add_documents

    def write_and_terminate(vectors, metadata, *, manifest):
        ids = add(vectors, metadata, manifest=manifest)
        assert ids
        store.persist()
        os.kill(os.getpid(), signal.SIGKILL)

    store.add_documents = write_and_terminate
    asyncio.run(pipeline(db, store).ingest_paper(FakePaperMeta("target")))


@pytest.mark.parametrize("backend", ["json", "chroma"])
def test_process_killed_before_linkage_then_reopened(tmp_path, backend):
    result = subprocess.run(
        [sys.executable, "-m", "tests.ingestion.test_f2_recovery", str(tmp_path), backend],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == -signal.SIGKILL, result.stderr
    db, store = open_stores(tmp_path, backend)
    assert db.find_paper("target").status == "pending"
    assert all(chunk.vector_id is None for chunk in db.get_chunks_by_paper("target"))
    orphan_ids = set(store.paper_vectors("target"))
    assert orphan_ids
    retry = asyncio.run(pipeline(db, store).ingest_paper(FakePaperMeta("target")))
    assert retry.success and retry.vector_ids and orphan_ids.isdisjoint(retry.vector_ids)
    db.close()
    store.close()
    db, store = open_stores(tmp_path, backend)
    assert_consistent(db, store, "target", retry.vector_ids)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.ingestion.test_f2_recovery",
            str(tmp_path),
            backend,
            *retry.vector_ids,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )


if __name__ == "__main__":
    path, backend = Path(sys.argv[1]), sys.argv[2]
    if len(sys.argv) == 3:
        run_crashing_ingest(path, backend)
    else:
        db, store = open_stores(path, backend)
        assert_consistent(db, store, "target", sys.argv[3:])
