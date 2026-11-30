from pathlib import Path

from sera.embeddings.manifest import (
    EmbeddingCompatibilityError,
    EmbeddingManifest,
    require_compatible,
)
from sera.memory.chroma_adapter import ChromaAdapter
from sera.memory.metadata_db import MetadataDB
from sera.memory.simple_adapter import SimpleVectorAdapter
from sera.memory.vector_store_interface import VectorStoreAdapter


def open_ingestion_storage(
    backend: str, root: Path = Path("data"), *, manifest: EmbeddingManifest
) -> tuple[MetadataDB, VectorStoreAdapter]:
    """Open one dedicated catalog/store pair, or initialize both together."""
    require_compatible(manifest, manifest)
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
    if fresh and pair.exists() and (not pair.is_dir() or any(pair.iterdir())):
        raise EmbeddingCompatibilityError(f"Storage pair is not fresh at {pair}")
    db = MetadataDB(catalog)
    if not fresh:
        db.require_embedding_manifest(manifest)
    store: VectorStoreAdapter
    if backend == "chroma":
        store = ChromaAdapter(
            collection_name="sera-research", persist_path=vectors, manifest=manifest, create=fresh
        )
    else:
        store = SimpleVectorAdapter(vectors, manifest=manifest, create=fresh)
    try:
        store.require_ingestion_persistence()
        if fresh:
            store.persist()
            db.init(manifest=manifest)
        db.require_embedding_manifest(store.manifest)
    except Exception:
        store.close()
        db.close()
        raise
    return db, store
