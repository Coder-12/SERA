# Path: sera/memory/simple_adapter.py
"""
SimpleVectorAdapter — JSON-backed fallback vector store for SERA.

Purpose
-------
- Minimal, dependency-free vector store used for CI and local development.
- Implements the VectorStoreAdapter protocol (add/search/delete/persist/close).
- Uses a JSON file to persist vectors and metadata. Not intended for production
  scale but perfect for unit tests and deterministic behavior.

Storage schema (in JSON file):
{
  "embedding_manifest": "<canonical manifest JSON>",
  "vectors": [
      {"id": "<uuid>", "vector": [float,...], "metadata": {...}},
      ...
  ]
}
"""

from __future__ import annotations

import json
import logging
import math
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from sera.embeddings.manifest import (
    EmbeddingCompatibilityError,
    EmbeddingManifest,
    require_compatible,
)

from .vector_store_interface import (
    EMBEDDING_MANIFEST_KEY,
    SearchResult,
)
from .vector_store_interface import VectorDimensionMismatch as VectorDimensionMismatch
from .vector_store_interface import (
    VectorInsertError,
    VectorStoreAdapter,
    validate_collection_vectors,
)

logger = logging.getLogger(__name__)


@dataclass
class _Entry:
    id: str
    vector: List[float]
    metadata: Dict[str, Any]


class SimpleVectorAdapter(VectorStoreAdapter):
    """
    Simple JSON-backed vector store.

    Parameters
    ----------
    storage_path: str | Path
        Path to JSON file used to persist vectors.
    autosave: bool
        If True, persist to disk after every add/delete.
    """

    def __init__(
        self,
        storage_path: str | Path = "data/simple_vectors.json",
        autosave: bool = True,
        *,
        manifest: EmbeddingManifest,
        create: bool = True,
    ):
        self.storage_path = Path(storage_path)
        self._lock = threading.RLock()
        self._entries: List[_Entry] = []
        require_compatible(manifest, manifest)
        self._manifest = manifest
        self._dirty: bool = False
        self.autosave = bool(autosave)
        if self.storage_path.exists():
            self._load()
        elif create:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self.persist()
        else:
            raise EmbeddingCompatibilityError("Missing JSON collection binding")

    @property
    def manifest(self) -> EmbeddingManifest:
        return self._manifest

    def _load(self) -> None:
        with self.storage_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict) or not isinstance(data.get("vectors"), list):
            raise EmbeddingCompatibilityError("Malformed JSON collection")
        stored = EmbeddingManifest.from_json(data.get(EMBEDDING_MANIFEST_KEY))
        require_compatible(stored, self.manifest)
        entries = data["vectors"]
        checked = validate_collection_vectors([entry["vector"] for entry in entries], stored)
        self._entries = [
            _Entry(id=entry["id"], vector=vector, metadata=entry.get("metadata", {}))
            for entry, vector in zip(entries, checked, strict=True)
        ]
        logger.info("Loaded %d vectors from %s", len(self._entries), self.storage_path)

    def require_ingestion_persistence(self) -> None:
        """JSON supports explicit persistence even when autosave is disabled."""

    def persist(self) -> None:
        """Write current store to disk atomically."""
        with self._lock:
            data = {
                EMBEDDING_MANIFEST_KEY: self.manifest.to_json(),
                "vectors": [
                    {"id": e.id, "vector": e.vector, "metadata": e.metadata} for e in self._entries
                ],
            }
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.storage_path.parent,
                prefix=f".{self.storage_path.name}.",
                delete=False,
            ) as fh:
                tmp = Path(fh.name)
                try:
                    json.dump(data, fh, ensure_ascii=False)
                    fh.close()
                    tmp.replace(self.storage_path)
                finally:
                    tmp.unlink(missing_ok=True)
            self._dirty = False
            logger.debug("Persisted %d vectors to %s", len(self._entries), self.storage_path)

    def close(self) -> None:
        """Flush and close the adapter (no resources to close beyond persisting)."""
        if self._dirty:
            self.persist()

    # --------------------
    # Helpers
    # --------------------
    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        # assume same length
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x, y in zip(a, b):
            dot += x * y
            na += x * x
            nb += y * y
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (math.sqrt(na) * math.sqrt(nb))

    # --------------------
    # API: VectorStoreAdapter
    # --------------------
    def add_documents(
        self,
        vectors: List[List[float]],
        metadatas: List[Dict[str, Any]],
        *,
        manifest: EmbeddingManifest | None = None,
    ) -> List[str]:
        require_compatible(self.manifest, manifest)
        if len(vectors) != len(metadatas):
            raise VectorInsertError(
                "Vectors and metadatas length mismatch",
                successful_ids=[],
                failed_indices=list(range(len(vectors))),
            )
        vectors = validate_collection_vectors(vectors, self.manifest)
        if not vectors:
            return []
        try:
            if any(not isinstance(metadata, dict) for metadata in metadatas):
                raise TypeError("Expected a metadata dict per vector")
            json.dumps(metadatas, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise VectorInsertError("Invalid JSON vector metadata") from exc
        with self._lock:
            ids = [str(uuid.uuid4()) for _ in vectors]
            self._entries.extend(
                _Entry(id=vector_id, vector=vector, metadata=metadata or {})
                for vector_id, vector, metadata in zip(ids, vectors, metadatas, strict=True)
            )
            self._dirty = True
            if self.autosave:
                self.persist()
            return ids

    def similarity_search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        *,
        manifest: EmbeddingManifest | None = None,
    ) -> List[SearchResult]:
        require_compatible(self.manifest, manifest)
        [query_vector] = validate_collection_vectors([query_vector], self.manifest)
        with self._lock:
            scores = []
            for e in self._entries:
                score = self._cosine(query_vector, e.vector)
                scores.append((score, e))
            # sort desc
            scores.sort(key=lambda x: x[0], reverse=True)
            results = []
            for score, entry in scores[:top_k]:
                results.append(SearchResult(id=entry.id, score=score, metadata=entry.metadata))
            return results

    def delete_by_id(self, ids: List[str]) -> None:
        with self._lock:
            id_set = set(ids)
            new_entries = [e for e in self._entries if e.id not in id_set]
            if len(new_entries) == len(self._entries):
                # nothing removed
                # Optionally raise VectorNotFound, but for ease we silently ignore missing ids
                logger.debug("delete_by_id: none of IDs found: %s", ids)
            else:
                self._entries = new_entries
                self._dirty = True
                if self.autosave:
                    self.persist()

    def paper_vectors(self, paper_id: str) -> dict[str, str]:
        with self._lock:
            return {
                entry.id: entry.metadata["chunk_id"]
                for entry in self._entries
                if entry.metadata.get("paper_id") == paper_id
            }

    def count(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_metadata(self, id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for e in self._entries:
                if e.id == id:
                    return e.metadata
            return None
