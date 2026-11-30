from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sera.ingestion.arxiv_retriever import PaperMeta
from sera.ingestion.pipeline import IngestionPipeline
from sera.memory.metadata_db import ChunkRecord, MetadataDB
from sera.memory.simple_adapter import SimpleVectorAdapter
from sera.utils.chunker import Chunk, PageData
from tests.embedding_fixtures import synthetic_manifest


@pytest.mark.asyncio
@pytest.mark.parametrize("expose_chunk_dataclass", [False, True])
async def test_ingestion_hydrates_vector_hit_from_sqlite(tmp_path, expose_chunk_dataclass):
    manifest = synthetic_manifest(2)
    metadata = MetadataDB(tmp_path / "metadata.sqlite")
    await metadata.async_init(manifest=manifest)
    if expose_chunk_dataclass:
        metadata.ChunkRecord = ChunkRecord
    vectors = SimpleVectorAdapter(tmp_path / "vectors.json", autosave=True, manifest=manifest)
    paper = PaperMeta(paper_id="paper", title="Title", abstract="", pdf_url="file:///paper.pdf")
    text = "\n  " + "Évidence 閱讀 🚀 e\u0301\n" * 30 + "  "
    chunk = Chunk(
        chunk_id="fixed-id",
        paper_id="paper",
        chunk_index=0,
        text=text,
        n_tokens=5,
        page_start=0,
        page_end=1,
    )
    embedding = [1.0, 0.0]
    embedder = SimpleNamespace(manifest=manifest, embed_chunks=AsyncMock(return_value=[embedding]))
    pipeline = IngestionPipeline(
        retriever=SimpleNamespace(search=AsyncMock(return_value=[paper])),
        downloader=SimpleNamespace(fetch=AsyncMock(return_value=tmp_path / "paper.pdf")),
        parser=SimpleNamespace(parse=AsyncMock(return_value=[PageData(0, text, len(text), 1)])),
        chunker=SimpleNamespace(chunk=AsyncMock(return_value=[chunk])),
        embedder=embedder,
        vector_store=vectors,
        metadata_db=metadata,
    )

    report = await pipeline.ingest_query("offline", max_results=1)
    assert (report.succeeded, report.failed) == (1, 0)
    embedder.embed_chunks.assert_awaited_once_with([text])
    await metadata.async_close()
    vectors.close()

    reopened = MetadataDB(tmp_path / "metadata.sqlite")
    await reopened.async_init()
    store = SimpleVectorAdapter(tmp_path / "vectors.json", manifest=manifest)
    [hit] = store.similarity_search(embedding, top_k=1, manifest=manifest)
    assert hit.metadata["chunk_id"] == chunk.chunk_id
    assert hit.metadata["text_preview"] == text.strip()[:200].strip()
    assert "text" not in hit.metadata
    stored = await reopened.async_get_chunk(hit.metadata["chunk_id"])
    assert stored is not None
    assert stored.vector_id == hit.id
    assert stored.text_preview == hit.metadata["text_preview"]
    assert stored.text == text
