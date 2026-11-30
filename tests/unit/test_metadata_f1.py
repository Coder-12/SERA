import sqlite3
from contextlib import closing

import pytest

from sera.memory.metadata_db import ChunkRecord, MetadataDB, PaperRecord

# Frozen schema from MetadataDB.init() at 0fcc42d. Do not use the current
# initializer to construct a legacy database.
LEGACY_SCHEMA = """
CREATE TABLE papers (
    paper_id TEXT PRIMARY KEY, title TEXT, authors TEXT, published TEXT,
    pdf_url TEXT, ingested_at TEXT
);
CREATE TABLE vectors (
    vector_id TEXT PRIMARY KEY, dim INTEGER, stored_at TEXT
);
CREATE TABLE chunks (
    chunk_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    chunk_index INTEGER, page_start INTEGER, page_end INTEGER, text_preview TEXT,
    vector_id TEXT REFERENCES vectors(vector_id), created_at TEXT
);
"""
LEGACY_PAPER = ("paper", "Old title", '["Ada"]', "2025-01-01", "file:///test.pdf", "old-paper")
LEGACY_VECTOR = ("vector", 3, "old-vector")
LEGACY_CHUNK = ("chunk", "paper", 0, 1, 2, "Old preview", "vector", "old-chunk")


@pytest.fixture
def legacy_path(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;" + LEGACY_SCHEMA)
        conn.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?)", LEGACY_PAPER)
        conn.execute("INSERT INTO vectors VALUES (?, ?, ?)", LEGACY_VECTOR)
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", LEGACY_CHUNK)
    return path


def test_fresh_database_starts_at_current_version(tmp_path):
    path = tmp_path / "new.sqlite"
    db = MetadataDB(path)
    db.init()

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(3,)]
        text_column = next(
            row for row in conn.execute("PRAGMA table_info(chunks)") if row[1] == "text"
        )
        assert text_column[2:5] == ("TEXT", 0, None)


def test_legacy_migration_preserves_rows_and_can_be_repeated(legacy_path):
    db = MetadataDB(legacy_path)
    db.init()
    db.init()
    db.close()

    reopened = MetadataDB(legacy_path)
    reopened.init()
    with closing(sqlite3.connect(legacy_path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(3,)]
        assert conn.execute("SELECT * FROM papers").fetchall() == [(*LEGACY_PAPER, "pending")]
        assert conn.execute("SELECT * FROM vectors").fetchall() == [LEGACY_VECTOR]
        assert conn.execute("SELECT * FROM chunks").fetchall() == [(*LEGACY_CHUNK, None)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    chunk = reopened.get_chunk("chunk")
    assert chunk == ChunkRecord(*LEGACY_CHUNK)
    assert chunk.text is None
    assert reopened.get_chunks_by_paper("paper") == [chunk]


def test_exact_text_round_trip_after_reopening(tmp_path):
    path = tmp_path / "round-trip.sqlite"
    db = MetadataDB(path)
    db.init()
    db.upsert_paper(PaperRecord("paper", "Title", [], None, None))
    text = "\n  " + "é e\u0301 日本語 🚀\n" * 40 + "  \n"
    assert len(text) > 200
    record = ChunkRecord("full", "paper", 0, 0, 1, "preview", text=text)
    empty = ChunkRecord("empty", "paper", 1, 0, 1, "", text="")
    db.add_chunks([record, empty])
    db.close()

    reopened = MetadataDB(path)
    reopened.init()
    reopened.add_chunks([ChunkRecord("full", "paper", 0, 0, 1, "other", text="other")])
    restored = reopened.get_chunk("full")
    assert restored is not None
    assert restored.text == text
    assert restored.text_preview == "preview"
    assert [chunk.text for chunk in reopened.get_chunks_by_paper("paper")] == [text, ""]
    assert reopened.get_chunk("missing") is None


def test_unsupported_schema_version_fails_without_altering_rows(legacy_path):
    with closing(sqlite3.connect(legacy_path)) as conn, conn:
        conn.executescript(
            "ALTER TABLE chunks ADD COLUMN text TEXT;"
            "CREATE TABLE schema_version (id INTEGER PRIMARY KEY CHECK (id = 1), "
            "version INTEGER NOT NULL);"
            "INSERT INTO schema_version VALUES (1, 999);"
            "UPDATE chunks SET text = 'foreign version data';"
        )
    with pytest.raises(RuntimeError, match="Unsupported metadata schema version: 999"):
        MetadataDB(legacy_path).init()
    with closing(sqlite3.connect(legacy_path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(999,)]
        assert conn.execute("SELECT * FROM chunks").fetchall() == [
            (*LEGACY_CHUNK, "foreign version data")
        ]


def test_migration_rolls_back_when_version_write_fails(legacy_path, monkeypatch):
    db = MetadataDB(legacy_path)
    connect = db._conn

    def deny_version_write():
        conn = connect()
        conn.set_authorizer(
            lambda action, table, *_: (
                sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_INSERT and table == "schema_version"
                else sqlite3.SQLITE_OK
            )
        )
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(db, "_conn", deny_version_write)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            db.init()
    with closing(sqlite3.connect(legacy_path)) as conn:
        assert conn.execute("SELECT * FROM chunks").fetchall() == [LEGACY_CHUNK]
        assert conn.execute("SELECT * FROM papers").fetchall() == [LEGACY_PAPER]
        assert conn.execute("SELECT * FROM vectors").fetchall() == [LEGACY_VECTOR]
        assert (
            conn.execute("SELECT name FROM sqlite_master WHERE name = 'schema_version'").fetchall()
            == []
        )
    db.init()
    assert db.get_chunk("chunk").text is None
