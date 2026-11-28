from pathlib import Path

from sera.memory.chroma_adapter import ChromaAdapter
from sera.memory.metadata_db import MetadataDB
from sera.memory.simple_adapter import SimpleVectorAdapter
from sera.memory.vector_store_interface import VectorStoreAdapter


def open_ingestion_storage(
    backend: str, root: Path = Path("data")
) -> tuple[MetadataDB, VectorStoreAdapter]:
    """Open one dedicated catalog/store pair, or initialize both together."""
    if backend not in {"chroma", "simple"}:
        raise ValueError(f"Unsupported ingestion backend: {backend}")
    pair = root.resolve() / ("sera-chroma" if backend == "chroma" else "sera-json")
    catalog = pair / "metadata.db"
    vectors = pair / ("vectors" if backend == "chroma" else "vectors.json")
    vector_data = vectors / "chroma.sqlite3" if backend == "chroma" else vectors
    if any(path.is_symlink() for path in (pair, catalog, vectors, vector_data)):
        raise RuntimeError(f"Storage pair uses a symlink at {pair}")
    if (
        catalog.exists() != vector_data.exists()
        or (vectors.exists() and not vector_data.is_file())
        or (catalog.exists() and not catalog.is_file())
    ):
        raise RuntimeError(f"Incomplete storage pair at {pair}. Review both stores before reuse.")
    fresh = not catalog.exists()
    store: VectorStoreAdapter
    if backend == "chroma":
        store = ChromaAdapter(collection_name="sera-research", persist_path=vectors)
    else:
        store = SimpleVectorAdapter(vectors)
    store.require_ingestion_persistence()
    if fresh:
        store.persist()
    db = MetadataDB(catalog)
    db.init()
    return db, store
