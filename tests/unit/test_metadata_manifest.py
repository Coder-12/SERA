import sqlite3
from contextlib import closing

import pytest

from sera.embeddings.manifest import EmbeddingCompatibilityError
from sera.memory.metadata_db import MetadataDB
from tests.embedding_fixtures import synthetic_manifest
from tests.unit.test_metadata_f1 import (
    LEGACY_CHUNK,
    LEGACY_PAPER,
    LEGACY_SCHEMA,
    LEGACY_VECTOR,
)

MANIFEST = synthetic_manifest(3)


def legacy_db(path, version):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(LEGACY_SCHEMA)
        conn.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?)", LEGACY_PAPER)
        conn.execute("INSERT INTO vectors VALUES (?, ?, ?)", LEGACY_VECTOR)
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", LEGACY_CHUNK)
        if version >= 1:
            conn.execute("ALTER TABLE chunks ADD COLUMN text TEXT")
            conn.execute("UPDATE chunks SET text = 'historical full text'")
            conn.execute(
                "CREATE TABLE schema_version (id INTEGER PRIMARY KEY, version INTEGER NOT NULL)"
            )
            conn.execute("INSERT INTO schema_version VALUES (1, ?)", (version,))
        if version >= 2:
            conn.execute(
                "ALTER TABLE papers ADD COLUMN status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','complete'))"
            )
            conn.execute("UPDATE papers SET status = 'complete'")


@pytest.mark.parametrize("version", [0, 1, 2])
def test_migrates_to_unbound_catalog_without_attributing_history(tmp_path, version):
    path = tmp_path / "metadata.db"
    legacy_db(path, version)
    db = MetadataDB(path)
    db.init()
    assert db.get_embedding_manifest() is None
    assert db.get_chunk("chunk").text == ("historical full text" if version else None)
    assert db.get_chunk("chunk").vector_id == "vector"
    assert db.find_paper("paper").status == ("complete" if version == 2 else "pending")
    with pytest.raises(EmbeddingCompatibilityError):
        db.init(manifest=MANIFEST)
    assert db.get_embedding_manifest() is None


def test_v2_manifest_table_rolls_back_on_version_update_failure(tmp_path, monkeypatch):
    path = tmp_path / "metadata.db"
    legacy_db(path, 2)
    db = MetadataDB(path)
    connect = db._conn

    def deny():
        conn = connect()
        conn.set_authorizer(
            lambda action, table, *_: (
                sqlite3.SQLITE_DENY
                if action == sqlite3.SQLITE_UPDATE and table == "schema_version"
                else sqlite3.SQLITE_OK
            )
        )
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(db, "_conn", deny)
        with pytest.raises(sqlite3.DatabaseError):
            db.init()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchone() == (2,)
        assert (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE name='embedding_manifest'"
            ).fetchone()
            is None
        )
        assert conn.execute("SELECT vector_id FROM chunks").fetchone() == ("vector",)


def test_rejects_invalid_manifest_schema_without_repair(tmp_path):
    db = MetadataDB(tmp_path / "metadata.db")
    db.init(manifest=MANIFEST)
    with closing(db._conn()) as conn:
        conn.execute("DROP TABLE embedding_manifest")
        conn.execute(
            "CREATE TABLE embedding_manifest(id INTEGER PRIMARY KEY, manifest INTEGER NOT NULL)"
        )
        conn.execute("INSERT INTO embedding_manifest VALUES(1, 123)")
    with pytest.raises(RuntimeError, match="columns.*embedding_manifest"):
        db.init()
    with pytest.raises(EmbeddingCompatibilityError):
        db.require_embedding_manifest(MANIFEST)
    with closing(db._conn()) as conn:
        assert tuple(conn.execute("SELECT * FROM embedding_manifest").fetchone()) == (1, 123)
