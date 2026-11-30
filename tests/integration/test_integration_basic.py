# Path: tests/integration/test_integration_basic.py

"""
Sprint 1B - Step 8: Integration Test (Offline Mock)
===================================================
Purpose
--------
Validate that the `IngestionPipeline` orchestrator correctly wires together all
SERA components end-to-end using dummy data (no real downloads or API calls).

Covers:
- Dependency injection (retriever, downloader, parser, chunker, embedder, etc.)
- Async flow correctness
- Metadata and vector persistence on disk
- Ensures no blocking calls break the event loop

Expected Output:
----------------
✅ Success result with dummy paper_id="mock-001"
✅ Metadata DB and JSON vectors use a disposable pair
✅ No exceptions or warnings
"""
import asyncio
import logging
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from sera.cli.storage import open_ingestion_storage
from sera.embeddings.embedder import Embedder

# Core components
from sera.ingestion.pipeline import IngestionPipeline
from sera.parsers.pdf_parser import PDFParser
from sera.utils.chunker import Chunker

# Setup logging (optional for test clarity)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


# ---------------------------------------------------------------------------
# Dummy components (mock replacements)
# ---------------------------------------------------------------------------


class DummyRetriever:
    """Offline retriever returning a static paper meta object."""

    async def search(self, query: str, max_results: int = 1):
        from sera.ingestion.arxiv_retriever import PaperMeta

        return [
            PaperMeta(
                paper_id="mock-001",
                title="Mock Paper for Offline Test",
                abstract="This is a dummy abstract for integration validation.",
                authors=["SERA Test"],
                pdf_url="mock://offline.pdf",
            )
        ]

    async def fetch_metadata(self, pid: str):
        from sera.ingestion.arxiv_retriever import PaperMeta

        return PaperMeta(
            paper_id=pid,
            title="Mock Metadata",
            abstract="Offline test metadata",
            authors=["Mock Author"],
            pdf_url="mock://offline.pdf",
        )


class DummyDownloader:
    """Creates a minimal valid PDF locally to simulate download."""

    def __init__(self, root):
        self.root = root

    async def fetch(self, paper_id: str, pdf_url: str, force: bool = False):
        pdf_path = self.root / "pdfs/mock.pdf"
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(b"%PDF-1.4\n%EOF")  # minimal valid header
        return pdf_path


# ---------------------------------------------------------------------------
# Integration Test Runner
# ---------------------------------------------------------------------------


async def run_basic_integration() -> None:
    """Execute a full offline integration test."""
    with TemporaryDirectory(prefix="sera-mock-") as directory:
        root = Path(directory)
        embedder = Embedder()
        db, store = open_ingestion_storage("simple", root, manifest=embedder.manifest)
        with closing(db), closing(store):
            await _run_basic_integration(root, db, store, embedder)


async def _run_basic_integration(root, metadata_db, vector_store, embedder):
    retriever = DummyRetriever()
    downloader = DummyDownloader(root)
    parser = PDFParser()
    chunker = Chunker(chunk_tokens=50, overlap_tokens=10)
    agent = IngestionPipeline(
        retriever=retriever,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        metadata_db=metadata_db,
    )

    print("\n[TEST] Starting Offline Integration Test...")
    result = await agent.ingest_paper_ids(["mock-001"], force=True)

    # Validate outcome
    print("\n[RESULT] Integration Output:")
    for r in result:
        print(f"- Paper: {r.paper_id}, Success={r.success}, Message={r.message}")
        if r.success:
            print(f"  • Chunks: {r.n_chunks}")
            print(f"  • Vectors: {r.n_vectors}")
            print(f"  • Duration: {r.duration_seconds:.2f}s")

    # Sanity checks
    print("\n[CHECK] Files created:")
    print(f"  • PDF Exists: {(root / 'pdfs/mock.pdf').exists()}")
    print(f"  • Metadata DB Exists: {metadata_db.db_path.exists()}")
    print(f"  • Vector Store Exists: {vector_store.storage_path.exists()}")


if __name__ == "__main__":
    asyncio.run(run_basic_integration())
