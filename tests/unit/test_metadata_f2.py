import sqlite3
from contextlib import closing

import pytest

from sera.memory.metadata_db import MetadataDB, PaperRecord
from tests.unit.test_metadata_f1 import (
    LEGACY_CHUNK,
    LEGACY_PAPER,
    LEGACY_SCHEMA,
    LEGACY_VECTOR,
)


@pytest.mark.parametrize("version", [0, 1])
def test_v2_migration_is_additive_and_conservative(tmp_path, version):
    path = tmp_path / "metadata.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(LEGACY_SCHEMA)
        conn.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?)", LEGACY_PAPER)
        conn.execute("INSERT INTO vectors VALUES (?, ?, ?)", LEGACY_VECTOR)
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", LEGACY_CHUNK)
        if version:
            conn.executescript(
                "ALTER TABLE chunks ADD COLUMN text TEXT;"
                "CREATE TABLE schema_version (id INTEGER PRIMARY KEY CHECK (id = 1), "
                "version INTEGER NOT NULL);"
                "INSERT INTO schema_version VALUES (1, 1);"
                "UPDATE chunks SET text = 'complete Unicode 日本語';"
            )
    db = MetadataDB(path)
    db.init()
    db.init()
    assert db.find_paper("paper").status == "pending"
    assert db.get_chunk("chunk").text == ("complete Unicode 日本語" if version else None)
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(3,)]
        assert conn.execute("SELECT * FROM papers").fetchall() == [(*LEGACY_PAPER, "pending")]
        assert conn.execute("SELECT * FROM vectors").fetchall() == [LEGACY_VECTOR]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_v2_migration_rolls_back_before_version_update(tmp_path, monkeypatch):
    path = tmp_path / "metadata.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            LEGACY_SCHEMA + "ALTER TABLE chunks ADD COLUMN text TEXT;"
            "CREATE TABLE schema_version (id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL);"
            "INSERT INTO schema_version VALUES (1, 1);"
        )
    db = MetadataDB(path)
    connect = db._conn

    def deny_update():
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
        patch.setattr(db, "_conn", deny_update)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            db.init()
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT version FROM schema_version").fetchall() == [(1,)]
        assert "status" not in {row[1] for row in conn.execute("PRAGMA table_info(papers)")}
    db.init()
    db.upsert_paper(PaperRecord("p", "Title", [], None, None))
    assert db.find_paper("p").status == "pending"
