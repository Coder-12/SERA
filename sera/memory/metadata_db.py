# Path: sera/memory/metadata_db.py
"""
Metadata DB for SERA (SQLite)

Purpose
-------
Lightweight persistence for paper/chunk/vector metadata and provenance.
This module provides a small, robust SQLite-backed helper that records:
  - papers (paper_id, title, authors, published, pdf_url, ingested_at)
  - chunks  (chunk_id, paper_id, chunk_index, page_start, page_end, text_preview, vector_id, full text)
  - vectors (vector_id, dim, stored_at)  # optional bookkeeping

Design choices
--------------
- Uses `sqlite3` from stdlib for zero-dependency portability.
- Each public async method has an `async_` wrapper that calls the sync implementation
  with `asyncio.to_thread()` so the I/O does not block the event loop.
- Opens a fresh DB connection per operation (cheap for SQLite, avoids cross-thread
  connection issues). Small writes are wrapped in transactions.
- Versioned, transactional initialization for fresh and legacy databases.
- Meant for local/single-node usage (sufficient for SERA's metadata needs). For heavy
  scale production, replace with Postgres or another RDBMS.

Usage
-----
from sera.memory.metadata_db import MetadataDB
db = MetadataDB("data/sera_metadata.db")
db.init()  # create or migrate tables
await db.async_upsert_paper({...})
await db.async_add_chunks([...])
await db.close()
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

from sera.embeddings.manifest import (
    EmbeddingCompatibilityError,
    EmbeddingManifest,
    require_compatible,
)

_SCHEMA_VERSION = 3
_MANIFEST_COLUMNS = (("id", "INTEGER", 0, 1), ("manifest", "TEXT", 1, 0))
# Each declaration is (name, type, NOT NULL flag, primary key position).
_LEGACY_COLUMNS = {
    "papers": (
        ("paper_id", "TEXT", 0, 1),
        ("title", "TEXT", 0, 0),
        ("authors", "TEXT", 0, 0),
        ("published", "TEXT", 0, 0),
        ("pdf_url", "TEXT", 0, 0),
        ("ingested_at", "TEXT", 0, 0),
    ),
    "vectors": (
        ("vector_id", "TEXT", 0, 1),
        ("dim", "INTEGER", 0, 0),
        ("stored_at", "TEXT", 0, 0),
    ),
    "chunks": (
        ("chunk_id", "TEXT", 0, 1),
        ("paper_id", "TEXT", 1, 0),
        ("chunk_index", "INTEGER", 0, 0),
        ("page_start", "INTEGER", 0, 0),
        ("page_end", "INTEGER", 0, 0),
        ("text_preview", "TEXT", 0, 0),
        ("vector_id", "TEXT", 0, 0),
        ("created_at", "TEXT", 0, 0),
    ),
}
_VERSION_COLUMNS = (("id", "INTEGER", 0, 1), ("version", "INTEGER", 1, 0))
_CHUNK_FOREIGN_KEYS = {
    (0, "paper_id", "papers", "paper_id", "NO ACTION", "CASCADE"),
    (0, "vector_id", "vectors", "vector_id", "NO ACTION", "NO ACTION"),
}


@dataclass
class PaperRecord:
    paper_id: str
    title: str
    authors: List[str]
    published: Optional[str]
    pdf_url: Optional[str]
    ingested_at: Optional[str] = None  # ISO timestamp
    status: str = "pending"


@dataclass
class ChunkRecord:
    chunk_id: str
    paper_id: str
    chunk_index: int
    page_start: Optional[int]
    page_end: Optional[int]
    text_preview: Optional[str]
    vector_id: Optional[str] = None
    created_at: Optional[str] = None
    text: Optional[str] = None  # None when the full text was never recorded


class MetadataDB:
    """
    Simple SQLite-backed metadata DB.

    Key methods (sync):
      - init(): create or migrate tables
      - upsert_paper(paper: PaperRecord)
      - add_chunks(chunks: List[ChunkRecord])
      - link_vector(chunk_id: str, vector_id: str, dim: Optional[int] = None)
      - get_chunks_by_paper(paper_id: str) -> List[ChunkRecord]
      - get_chunk(chunk_id) -> Optional[ChunkRecord]
      - find_paper(paper_id) -> Optional[PaperRecord]
      - delete_vectors(vector_ids: List[str]) -> int  (returns # deleted)
      - close()

    Async wrappers (suitable for calling from async code):
      - async_init(), async_upsert_paper(...), async_add_chunks(...), etc.
    """

    def __init__(self, db_path: str | Path = "data/metadata.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._closed = False

    # -------------------------
    # Low-level connection helper
    # -------------------------
    def _conn(self) -> sqlite3.Connection:
        # Use check_same_thread=False so this connection can be used across threads if needed.
        # We open new connections per operation to avoid sharing state.
        conn = sqlite3.connect(str(self.db_path), timeout=30, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")  # better concurrency for local usage
        conn.execute("PRAGMA foreign_keys = ON")
        conn.row_factory = sqlite3.Row
        return conn

    # -------------------------
    # Initialization / schema
    # -------------------------
    def init(self, *, manifest: EmbeddingManifest | None = None) -> None:
        """Migrate atomically. A manifest may bind only a newly created catalog."""
        fresh = not self.db_path.exists()
        conn = self._conn()
        try:
            # Serializes version inspection and migration across initializers.
            conn.execute("BEGIN IMMEDIATE")
            self._initialize_schema(conn)
            if manifest is not None:
                require_compatible(manifest, manifest)
                if fresh and self._read_embedding_manifest(conn) is None:
                    if any(
                        conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                        for table in _LEGACY_COLUMNS
                    ):
                        raise EmbeddingCompatibilityError("Cannot bind a nonempty catalog")
                    conn.execute(
                        "INSERT INTO embedding_manifest VALUES (1, ?)", (manifest.to_json(),)
                    )
                else:
                    require_compatible(manifest, self._read_embedding_manifest(conn))
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        logger.info("Initialized metadata DB at %s", self.db_path)

    @staticmethod
    def _initialize_schema(conn: sqlite3.Connection) -> None:
        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT GLOB 'sqlite_*'"
            )
        }
        version = 0
        if "schema_version" in tables:
            MetadataDB._validate_columns(conn, "schema_version", _VERSION_COLUMNS)
            versions = conn.execute("SELECT id, version FROM schema_version").fetchall()
            if len(versions) != 1 or versions[0]["id"] != 1:
                raise RuntimeError("Invalid metadata schema version table")
            version = versions[0]["version"]
            if version not in (1, 2, _SCHEMA_VERSION):
                raise RuntimeError(f"Unsupported metadata schema version: {version}")

        if not tables:
            MetadataDB._create_legacy_tables(conn)
        elif not _LEGACY_COLUMNS.keys() <= tables:
            raise RuntimeError("Unrecognized metadata schema: missing core tables")

        for table, columns in _LEGACY_COLUMNS.items():
            if version >= 1 and table == "chunks":
                columns = (*columns, ("text", "TEXT", 0, 0))
            if version >= 2 and table == "papers":
                columns = (*columns, ("status", "TEXT", 1, 0))
            MetadataDB._validate_columns(conn, table, columns)

        foreign_keys = [
            tuple(row)
            for row in conn.execute(
                'SELECT seq, "from", "table", "to", on_update, on_delete '
                "FROM pragma_foreign_key_list('chunks')"
            )
        ]
        if (
            len(foreign_keys) != len(_CHUNK_FOREIGN_KEYS)
            or set(foreign_keys) != _CHUNK_FOREIGN_KEYS
        ):
            raise RuntimeError("Unrecognized metadata schema foreign keys for table: chunks")

        if version == 0:
            # SQLite leaves existing rows NULL when adding a nullable column without a default.
            conn.execute("ALTER TABLE chunks ADD COLUMN text TEXT")
            conn.execute(
                """
                CREATE TABLE schema_version (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL
                )
                """
            )
            conn.execute("INSERT INTO schema_version (id, version) VALUES (1, 1)")

        if version < 2:
            conn.execute(
                "ALTER TABLE papers ADD COLUMN status TEXT NOT NULL DEFAULT 'pending' "
                "CHECK (status IN ('pending', 'complete'))"
            )
        if version < 3:
            conn.execute(
                "CREATE TABLE embedding_manifest ("
                "id INTEGER PRIMARY KEY CHECK (id = 1), manifest TEXT NOT NULL)"
            )
            conn.execute("UPDATE schema_version SET version = ? WHERE id = 1", (_SCHEMA_VERSION,))
        MetadataDB._read_embedding_manifest(conn)

    @staticmethod
    def _read_embedding_manifest(conn: sqlite3.Connection) -> EmbeddingManifest | None:
        MetadataDB._validate_columns(conn, "embedding_manifest", _MANIFEST_COLUMNS)
        rows = conn.execute("SELECT id, manifest FROM embedding_manifest").fetchall()
        if not rows:
            return None
        if len(rows) != 1 or rows[0]["id"] != 1:
            raise EmbeddingCompatibilityError("Invalid catalog embedding manifest binding")
        return EmbeddingManifest.from_json(rows[0]["manifest"])

    def require_embedding_manifest(self, manifest: EmbeddingManifest) -> None:
        """Verify a persisted catalog binding without creating or migrating any catalog."""
        try:
            uri = self.db_path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("BEGIN")
                self._validate_columns(conn, "schema_version", _VERSION_COLUMNS)
                versions = [
                    tuple(row) for row in conn.execute("SELECT id, version FROM schema_version")
                ]
                if versions != [(1, _SCHEMA_VERSION)]:
                    raise EmbeddingCompatibilityError(
                        "Catalog has no supported embedding manifest binding"
                    )
                require_compatible(manifest, self._read_embedding_manifest(conn))
                # The version check ensures this validates without running any migration.
                self._initialize_schema(conn)
        except EmbeddingCompatibilityError:
            raise
        except (sqlite3.Error, RuntimeError) as exc:
            raise EmbeddingCompatibilityError("Cannot verify catalog embedding manifest") from exc

    def get_embedding_manifest(self) -> EmbeddingManifest | None:
        with closing(self._conn()) as conn:
            return self._read_embedding_manifest(conn)

    @staticmethod
    def _validate_columns(
        conn: sqlite3.Connection, table: str, declarations: tuple[tuple[str, str, int, int], ...]
    ) -> None:
        actual = tuple(
            tuple(row)
            for row in conn.execute(
                'SELECT name, upper(type), "notnull", pk, dflt_value, hidden '
                "FROM pragma_table_xinfo(?) ORDER BY cid",
                (table,),
            )
        )
        expected = tuple(
            (*column, "'pending'" if column[0] == "status" else None, 0) for column in declarations
        )
        if actual != expected:
            raise RuntimeError(f"Unrecognized metadata schema columns for table: {table}")

    @staticmethod
    def _create_legacy_tables(conn: sqlite3.Connection) -> None:
        # Fresh databases use the same base schema and migration as existing ones.
        conn.execute(
            """
            CREATE TABLE papers (
                paper_id TEXT PRIMARY KEY,
                title TEXT,
                authors TEXT,
                published TEXT,
                pdf_url TEXT,
                ingested_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE vectors (
                vector_id TEXT PRIMARY KEY,
                dim INTEGER,
                stored_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
                chunk_index INTEGER,
                page_start INTEGER,
                page_end INTEGER,
                text_preview TEXT,
                vector_id TEXT REFERENCES vectors(vector_id),
                created_at TEXT
            )
            """
        )

    async def async_init(self, *, manifest: EmbeddingManifest | None = None) -> None:
        await asyncio.to_thread(self.init, manifest=manifest)

    # -------------------------
    # Paper operations
    # -------------------------
    def upsert_paper(self, paper: PaperRecord) -> None:
        """
        Insert or update a paper record.
        authors is a list => stored as JSON.
        """
        now = datetime.now(UTC).isoformat()
        ingested = paper.ingested_at or now
        sql = """
        INSERT INTO papers (paper_id, title, authors, published, pdf_url, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(paper_id) DO UPDATE SET
            title=excluded.title,
            authors=excluded.authors,
            published=excluded.published,
            pdf_url=excluded.pdf_url,
            ingested_at=excluded.ingested_at,
            status='pending'
        ;
        """
        conn = self._conn()
        try:
            conn.execute("BEGIN")
            conn.execute(
                sql,
                (
                    paper.paper_id,
                    paper.title,
                    json.dumps(paper.authors or []),
                    paper.published,
                    paper.pdf_url,
                    ingested,
                ),
            )
            conn.execute("COMMIT")
            logger.debug("Upserted paper %s", paper.paper_id)
        except Exception:
            conn.execute("ROLLBACK")
            logger.exception("Failed to upsert paper %s", paper.paper_id)
            raise
        finally:
            conn.close()

    async def async_upsert_paper(self, paper: PaperRecord) -> None:
        await asyncio.to_thread(self.upsert_paper, paper)

    def find_paper(self, paper_id: str) -> Optional[PaperRecord]:
        conn = self._conn()
        try:
            cur = conn.execute(
                "SELECT paper_id, title, authors, published, pdf_url, ingested_at, status FROM papers WHERE paper_id = ?",
                (paper_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            return PaperRecord(
                paper_id=row["paper_id"],
                title=row["title"],
                authors=json.loads(row["authors"] or "[]"),
                published=row["published"],
                pdf_url=row["pdf_url"],
                ingested_at=row["ingested_at"],
                status=row["status"],
            )
        finally:
            conn.close()

    async def async_find_paper(self, paper_id: str) -> Optional[PaperRecord]:
        return await asyncio.to_thread(self.find_paper, paper_id)

    def verify_cleanup_scope(self, paper_id: str, vector_ids: list[str]) -> None:
        """Refuse to delete a vector that another paper still references."""
        conn = self._conn()
        try:
            for vector_id in vector_ids:
                if conn.execute(
                    "SELECT 1 FROM chunks WHERE vector_id = ? AND paper_id != ? LIMIT 1",
                    (vector_id, paper_id),
                ).fetchone():
                    raise RuntimeError(f"Vector {vector_id} is linked to another paper")
        finally:
            conn.close()

    def clear_paper_chunks(self, paper_id: str) -> None:
        """Discard retry bookkeeping after the vector store confirms durable cleanup."""
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            vector_ids = conn.execute(
                "SELECT vector_id FROM chunks WHERE paper_id = ? AND vector_id IS NOT NULL",
                (paper_id,),
            ).fetchall()
            conn.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))
            conn.executemany(
                "DELETE FROM vectors WHERE vector_id = ? "
                "AND NOT EXISTS (SELECT 1 FROM chunks WHERE vector_id = vectors.vector_id)",
                vector_ids,
            )
            conn.execute("COMMIT")
        finally:
            conn.close()  # Uncommitted work rolls back on close.

    def mark_complete(self, paper_id: str, links: dict[str, str]) -> None:
        """Commit completion only if every expected chunk has its expected link."""
        conn = self._conn()
        try:
            conn.execute("BEGIN IMMEDIATE")
            actual = dict(
                conn.execute(
                    "SELECT chunk_id, vector_id FROM chunks WHERE paper_id = ?", (paper_id,)
                ).fetchall()
            )
            if not links or actual != links:
                raise RuntimeError(f"Chunk links do not match for paper {paper_id}")
            changed = conn.execute(
                "UPDATE papers SET status = 'complete' WHERE paper_id = ? AND status = 'pending'",
                (paper_id,),
            ).rowcount
            if changed != 1:
                raise RuntimeError(f"Paper {paper_id} is not pending")
            conn.execute("COMMIT")
        finally:
            conn.close()

    # -------------------------
    # Chunk operations
    # -------------------------
    def add_chunks(self, chunks: List[ChunkRecord]) -> None:
        """
        Insert multiple chunk records in a transaction.
        If a chunk_id already exists, it will be ignored (useful for idempotency).
        """
        if not chunks:
            return
        sql = """
        INSERT OR IGNORE INTO chunks
          (chunk_id, paper_id, chunk_index, page_start, page_end,
           text_preview, vector_id, created_at, text)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ;
        """
        conn = self._conn()
        try:
            conn.execute("BEGIN")
            for c in chunks:
                created = c.created_at or datetime.now(UTC).isoformat()
                conn.execute(
                    sql,
                    (
                        c.chunk_id,
                        c.paper_id,
                        c.chunk_index,
                        c.page_start,
                        c.page_end,
                        c.text_preview,
                        c.vector_id,
                        created,
                        getattr(c, "text", None),
                    ),
                )
            conn.execute("COMMIT")
            logger.debug(
                "Inserted %d chunks (paper_id=%s)",
                len(chunks),
                chunks[0].paper_id if chunks else None,
            )
        except Exception:
            conn.execute("ROLLBACK")
            logger.exception(
                "Failed to insert chunks (paper_id=%s)", chunks[0].paper_id if chunks else None
            )
            raise
        finally:
            conn.close()

    async def async_add_chunks(self, chunks: List[ChunkRecord]) -> None:
        await asyncio.to_thread(self.add_chunks, chunks)

    def get_chunks_by_paper(self, paper_id: str) -> List[ChunkRecord]:
        conn = self._conn()
        try:
            cur = conn.execute(
                "SELECT chunk_id, paper_id, chunk_index, page_start, page_end, "
                "text_preview, vector_id, created_at, text "
                "FROM chunks WHERE paper_id = ? ORDER BY chunk_index ASC",
                (paper_id,),
            )
            rows = cur.fetchall()
            records: List[ChunkRecord] = []
            for r in rows:
                records.append(
                    ChunkRecord(
                        chunk_id=r["chunk_id"],
                        paper_id=r["paper_id"],
                        chunk_index=r["chunk_index"],
                        page_start=r["page_start"],
                        page_end=r["page_end"],
                        text_preview=r["text_preview"],
                        vector_id=r["vector_id"],
                        created_at=r["created_at"],
                        text=r["text"],
                    )
                )
            return records

        except Exception as e:
            logger.exception(f"Failed to get the chunk for paper_id: {paper_id}")
            return []
        finally:
            conn.close()

    async def async_get_chunks_by_paper(self, paper_id: str) -> List[ChunkRecord]:
        return await asyncio.to_thread(self.get_chunks_by_paper, paper_id)

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        conn = self._conn()
        try:
            cur = conn.execute(
                "SELECT chunk_id, paper_id, chunk_index, page_start, page_end, "
                "text_preview, vector_id, created_at, text FROM chunks WHERE chunk_id = ?",
                (chunk_id,),
            )
            r = cur.fetchone()
            if not r:
                return None
            return ChunkRecord(
                chunk_id=r["chunk_id"],
                paper_id=r["paper_id"],
                chunk_index=r["chunk_index"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                text_preview=r["text_preview"],
                vector_id=r["vector_id"],
                created_at=r["created_at"],
                text=r["text"],
            )
        finally:
            conn.close()

    async def async_get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        return await asyncio.to_thread(self.get_chunk, chunk_id)

    # -------------------------
    # Vector bookkeeping
    # -------------------------
    def link_vector(self, chunk_id: str, vector_id: str, dim: Optional[int] = None) -> None:
        """
        Link a stored vector_id to a chunk. Also upsert the vectors table for bookkeeping.
        """
        now = datetime.now(UTC).isoformat()
        conn = self._conn()
        try:
            conn.execute("BEGIN")
            conn.execute(
                "INSERT OR IGNORE INTO vectors (vector_id, dim, stored_at) VALUES (?, ?, ?)",
                (vector_id, dim, now),
            )
            linked = conn.execute(
                "UPDATE chunks SET vector_id = ? WHERE chunk_id = ?", (vector_id, chunk_id)
            ).rowcount
            if linked != 1:
                raise RuntimeError(f"Chunk {chunk_id} is missing")
            conn.execute("COMMIT")
            logger.debug("Linked vector %s -> chunk %s", vector_id, chunk_id)
        except Exception:
            conn.execute("ROLLBACK")
            logger.exception("Failed to link vector %s to chunk %s", vector_id, chunk_id)
            raise
        finally:
            conn.close()

    async def async_link_vector(
        self, chunk_id: str, vector_id: str, dim: Optional[int] = None
    ) -> None:
        await asyncio.to_thread(self.link_vector, chunk_id, vector_id, dim)

    def delete_vectors(self, vector_ids: List[str]) -> int:
        """
        Delete vectors and nullify chunk links referencing them. Returns number of vectors removed.
        """
        if not vector_ids:
            return 0
        conn = self._conn()
        try:
            conn.execute("BEGIN")
            # Nullify references in chunks
            placeholders = ",".join("?" for _ in vector_ids)
            conn.execute(
                f"UPDATE chunks SET vector_id = NULL WHERE vector_id IN ({placeholders})",
                tuple(vector_ids),
            )
            # Delete from vectors table
            cur = conn.execute(
                f"DELETE FROM vectors WHERE vector_id IN ({placeholders})", tuple(vector_ids)
            )
            deleted = cur.rowcount if cur is not None else 0
            conn.execute("COMMIT")
            logger.debug("Deleted %d vectors", deleted)
            return deleted
        except Exception:
            conn.execute("ROLLBACK")
            logger.exception("Failed to delete vectors")
            raise
        finally:
            conn.close()

    async def async_delete_vectors(self, vector_ids: List[str]) -> int:
        return await asyncio.to_thread(self.delete_vectors, vector_ids)

    # -------------------------
    # Utilities
    # -------------------------
    def count_papers(self) -> int:
        conn = self._conn()
        try:
            cur = conn.execute("SELECT COUNT(1) as c FROM papers")
            return int(cur.fetchone()["c"])
        finally:
            conn.close()

    async def async_count_papers(self) -> int:
        return await asyncio.to_thread(self.count_papers)

    def count_chunks(self) -> int:
        conn = self._conn()
        try:
            cur = conn.execute("SELECT COUNT(1) as c FROM chunks")
            return int(cur.fetchone()["c"])
        finally:
            conn.close()

    async def async_count_chunks(self) -> int:
        return await asyncio.to_thread(self.count_chunks)

    # -------------------------
    # Close
    # -------------------------
    def close(self) -> None:
        # Nothing to close as connections are ephemeral; keep method for API compatibility
        self._closed = True
        logger.debug("MetadataDB marked closed")

    async def async_close(self) -> None:
        await asyncio.to_thread(self.close)
