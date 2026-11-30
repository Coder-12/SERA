# Path: tests/integration/test_integration_real_query.py

"""
Sprint 1B - Step 8: Real Integration Test (Live ArXiv)
======================================================
Purpose
--------
Run the entire SERA ingestion pipeline against a real ArXiv query.

Flow
-----
1. Query ArXiv via ArxivRetriever
2. Download actual PDF(s)
3. Parse text → Chunk → Embed
4. Persist in the explicitly selected local backend
5. Record metadata + vector links in SQLite DB

Expected Outcome
----------------
✅ 1–3 papers ingested successfully
✅ PDFs downloaded under the temporary workspace
✅ metadata.db populated with papers/chunks
✅ Vector store contains embeddings
"""

import argparse
import asyncio
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

# Global config
from sera.cli.storage import open_ingestion_storage
from sera.configs.config import settings
from sera.embeddings.embedder import Embedder, EmbedderConfig
from sera.ingestion.arxiv_retriever import ArxivRetriever

# --- Core orchestrator & components ---
from sera.ingestion.pipeline import IngestionPipeline
from sera.parsers.pdf_parser import PDFParser
from sera.services.pdf_downloader import PDFDownloader
from sera.utils.chunker import Chunker

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


# ---------------------------------------------------------------------------
# Integration Test Runner (Real Flow)
# ---------------------------------------------------------------------------


async def run_real_integration(adapter: str = "chroma") -> None:
    """Run against a disposable, explicitly selected storage pair."""
    with TemporaryDirectory(prefix="sera-real-query-") as directory:
        root = Path(directory)
        embedder = Embedder(cfg=EmbedderConfig(model_name="all-MiniLM-L6-v2"))
        metadata_db, vector_store = open_ingestion_storage(
            adapter, root, manifest=embedder.manifest
        )
        try:
            await _run_real_integration(root, metadata_db, vector_store, embedder)
        finally:
            vector_store.close()
            metadata_db.close()


async def _run_real_integration(root, metadata_db, vector_store, embedder) -> None:
    print("\n[TEST] Starting Real ArXiv Integration Test...")

    # --- 1️⃣ Instantiate components ---
    retriever = ArxivRetriever(
        base_url=getattr(settings, "arxiv_api_base", "https://export.arxiv.org/api/query")
    )
    downloader = PDFDownloader(base_dir=root / "pdfs")
    parser = PDFParser()
    chunker = Chunker(chunk_tokens=512, overlap_tokens=50)

    # --- 2️⃣ Assemble the IngestionPipeline ---
    agent = IngestionPipeline(
        retriever=retriever,
        downloader=downloader,
        parser=parser,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
        metadata_db=metadata_db,
    )

    # --- 3️⃣ Execute ingestion ---
    query = "state space models"  # can be changed safely
    print(f"\n[RUN] Querying ArXiv for: '{query}' ...\n")
    report = await agent.ingest_query(query, max_results=1, force=True)

    # --- 4️⃣ Display results ---
    print("\n[RESULT] Real Integration Report:")
    print(f"  Query: {report.query_or_ids}")
    print(f"  Total Papers: {report.total_papers}")
    print(f"  Succeeded: {report.succeeded}")
    print(f"  Failed: {report.failed}")
    print(f"  Duration: {report.duration_seconds:.2f}s\n")

    for r in report.details:
        print(f"- Paper ID: {r.paper_id}")
        print(f"  Title: {r.title}")
        print(f"  Success: {r.success}")
        print(f"  Chunks: {r.n_chunks}, Vectors: {r.n_vectors}")
        print(f"  Message: {r.message}")
        if r.errors:
            print(f"  Errors: {r.errors}")
        print("")

    # --- 5️⃣ Sanity checks (files + DB presence) ---
    print("[CHECK] Artifacts:")
    print(f"  • PDFs stored: {any((root / 'pdfs').glob('*.pdf'))}")
    print(f"  • Metadata DB Exists: {metadata_db.db_path.exists()}")
    print(f"  • Vector Store Entries: {vector_store.count()}")

    print("\n✅ [DONE] Real ArXiv integration test completed.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a disposable live SERA integration.")
    parser.add_argument("--adapter", choices=("chroma", "simple"), default="chroma")
    asyncio.run(run_real_integration(parser.parse_args().adapter))
