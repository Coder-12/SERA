import sqlite3
from contextlib import closing

import pytest

from sera.memory.metadata_db import MetadataDB
from tests.unit.test_metadata_f1 import (
    LEGACY_CHUNK,
    LEGACY_PAPER,
    LEGACY_SCHEMA,
    LEGACY_VECTOR,
)

VERSION_ONE = """
CREATE TABLE schema_version (
    id INTEGER PRIMARY KEY CHECK (id = 1), version INTEGER NOT NULL
);
INSERT INTO schema_version VALUES (1, 1);
"""


def logical_state(path):
    with closing(sqlite3.connect(path)) as conn:
        return tuple(conn.iterdump())


@pytest.mark.parametrize(
    ("schema", "text_declaration", "versioned", "message"),
    [
        pytest.param(LEGACY_SCHEMA, "INTEGER", True, "columns.*chunks", id="v1-integer-text"),
        pytest.param(
            LEGACY_SCHEMA.replace(" REFERENCES papers(paper_id) ON DELETE CASCADE", "").replace(
                " REFERENCES vectors(vector_id)", ""
            ),
            "TEXT",
            False,
            "foreign keys.*chunks",
            id="legacy-missing-foreign-keys",
        ),
        pytest.param(
            LEGACY_SCHEMA.replace("ON DELETE CASCADE", "ON DELETE NO ACTION"),
            "TEXT",
            False,
            "foreign keys.*chunks",
            id="legacy-wrong-delete-action",
        ),
        pytest.param(
            LEGACY_SCHEMA.replace("paper_id TEXT NOT NULL", "paper_id TEXT"),
            "TEXT",
            False,
            "columns.*chunks",
            id="legacy-missing-not-null",
        ),
        pytest.param(
            LEGACY_SCHEMA.replace("chunk_id TEXT PRIMARY KEY", "chunk_id TEXT"),
            "TEXT",
            False,
            "columns.*chunks",
            id="legacy-missing-primary-key",
        ),
        pytest.param(
            LEGACY_SCHEMA, "TEXT DEFAULT ''", True, "columns.*chunks", id="v1-unexpected-default"
        ),
    ],
)
def test_rejects_incompatible_core_schema_without_changes(
    tmp_path, schema, text_declaration, versioned, message
):
    path = tmp_path / "metadata.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("PRAGMA journal_mode=WAL;" + schema)
        conn.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?)", LEGACY_PAPER)
        conn.execute("INSERT INTO vectors VALUES (?, ?, ?)", LEGACY_VECTOR)
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", LEGACY_CHUNK)
        if versioned:
            conn.execute(f"ALTER TABLE chunks ADD COLUMN text {text_declaration}")
            conn.executescript(VERSION_ONE)
            conn.execute("UPDATE chunks SET text = ?", ("00123",))
    before = logical_state(path)

    with pytest.raises(RuntimeError, match=message):
        MetadataDB(path).init()

    assert logical_state(path) == before


def test_rejects_malformed_version_table_without_changes(tmp_path):
    path = tmp_path / "metadata.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            "PRAGMA journal_mode=WAL;"
            + LEGACY_SCHEMA
            + "ALTER TABLE chunks ADD COLUMN text TEXT;"
            + VERSION_ONE.replace("id INTEGER PRIMARY KEY", "id INTEGER")
        )
    before = logical_state(path)

    with pytest.raises(RuntimeError, match="columns.*schema_version"):
        MetadataDB(path).init()

    assert logical_state(path) == before
