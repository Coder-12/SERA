# Path: tests/test_ingest_crash_recovery.py
"""
Regression test for poisoned idempotency (design doc §1.3, finding F2).

Today `ingest_paper` writes the paper row *before* embedding and vector insertion,
and the idempotency check only asks "does a paper row exist?". A failure after the
row is written therefore makes every later retry skip the paper and report success,
leaving it permanently unsearchable.

Expected behaviour: a paper only counts as ingested once its vectors are stored and
linked. A healthy retry after a mid-ingest failure must complete the ingestion.

This test is RED on commit 3149561 and must be GREEN after Phase 0.3 (F2).
"""

import tempfile
from pathlib import Path

import pytest

from sera.ingestion.pipeline import IngestionPipeline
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


class CrashingEmbedder:
    manifest = TEST_MANIFEST

    async def embed_chunks(self, texts):
        raise RuntimeError("simulated OOM / network loss mid-ingest")


def _pipeline(embedder, db, store):
    return IngestionPipeline(
        retriever=FakeRetriever(),
        downloader=FakeDownloader(),
        parser=FakeParser(),
        chunker=Chunker(chunk_tokens=100, overlap_tokens=20),
        embedder=embedder,
        vector_store=store,
        metadata_db=db,
    )


@pytest.mark.asyncio
async def test_retry_after_midway_failure_completes_ingestion():
    with tempfile.TemporaryDirectory() as d:
        db = MetadataDB(Path(d) / "metadata.db")
        db.init(manifest=TEST_MANIFEST)
        store = SimpleVectorAdapter(Path(d) / "vectors.json", autosave=True, manifest=TEST_MANIFEST)

        first = await _pipeline(CrashingEmbedder(), db, store).ingest_paper(FakePaperMeta("p1"))
        assert first.success is False

        retry = await _pipeline(FakeEmbedder(), db, store).ingest_paper(FakePaperMeta("p1"))

        assert retry.success is True
        assert retry.n_vectors > 0, "retry skipped a half-ingested paper"
        assert store.count() > 0, "paper is not searchable after a successful retry"
