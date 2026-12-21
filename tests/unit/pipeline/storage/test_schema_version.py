"""Fresh schema initialization and compatibility guards for SQLite workspaces."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest

from nirs4all.pipeline.storage.store_schema import SCHEMA_VERSION, create_schema
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


def _user_version(conn: sqlite3.Connection) -> int:
    """Return the ``PRAGMA user_version`` of a connection."""
    return int(conn.execute("PRAGMA user_version").fetchone()[0])


def test_fresh_store_stamps_schema_version(tmp_path: Path) -> None:
    """A fresh WorkspaceStore stamps ``user_version`` == SCHEMA_VERSION."""
    store = WorkspaceStore(tmp_path / "workspace")
    try:
        db_path = tmp_path / "workspace" / "store.sqlite"
        conn = sqlite3.connect(str(db_path))
        try:
            assert _user_version(conn) == SCHEMA_VERSION
        finally:
            conn.close()
    finally:
        store.close()


@pytest.mark.parametrize("old_version", [0, 1, SCHEMA_VERSION - 1])
def test_old_db_is_refused_without_mutation(tmp_path: Path, old_version: int) -> None:
    """Older stamps and nonempty unversioned stores leave the database untouched."""
    path = tmp_path / "store.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, name TEXT NOT NULL)")
        conn.execute("INSERT INTO runs (run_id, name) VALUES ('r1', 'old_run')")
        conn.execute(f"PRAGMA user_version = {old_version}")
        conn.commit()
        original = path.read_bytes()
        original_files = set(tmp_path.iterdir())
        with pytest.raises(RuntimeError, match=rf"schema version {old_version} is unsupported"):
            create_schema(conn)
        assert _user_version(conn) == old_version
        assert conn.execute("SELECT * FROM runs").fetchall() == [("r1", "old_run")]
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 0
        assert not conn.in_transaction
        assert path.read_bytes() == original
        assert set(tmp_path.iterdir()) == original_files


def test_fresh_schema_has_relation_metadata_columns() -> None:
    """Fresh schemas contain all relation replay and prediction metadata."""
    with closing(sqlite3.connect(":memory:")) as conn:
        create_schema(conn)

        chain_columns = {row[1] for row in conn.execute("PRAGMA table_info('chains')")}
        assert {"relation_replay_manifest", "relation_replay_version", "relation_replay_fingerprint"} <= chain_columns

        prediction_columns = {row[1] for row in conn.execute("PRAGMA table_info('predictions')")}
        assert {
            "prediction_scope",
            "prediction_level",
            "evaluation_scope",
            "reduction_role",
            "reduction_id",
            "physical_sample_id",
            "origin_sample_id",
            "derived_unit_id",
            "unit_level",
            "unit_id",
            "row_id",
            "sample_influence_weight",
        } <= prediction_columns
        assert _user_version(conn) == SCHEMA_VERSION


def test_fresh_schema_preserves_callers_transaction(tmp_path: Path) -> None:
    path = tmp_path / "store.sqlite"
    with closing(sqlite3.connect(path)) as caller:
        caller.execute("BEGIN")
        create_schema(caller)
        assert caller.in_transaction
        assert _user_version(caller) == SCHEMA_VERSION
        caller.execute("INSERT INTO runs (run_id, name) VALUES ('new', 'new run')")
        with closing(sqlite3.connect(path)) as reader:
            assert _user_version(reader) == 0
            assert reader.execute("SELECT name FROM sqlite_schema").fetchall() == []
        caller.rollback()
        assert _user_version(caller) == 0
        assert caller.execute("SELECT name FROM sqlite_schema").fetchall() == []


def test_parallel_initializers_open_a_fresh_database(tmp_path: Path) -> None:
    path = tmp_path / "store.sqlite"
    start = Barrier(4)

    def initialize() -> None:
        with closing(sqlite3.connect(path, isolation_level=None)) as conn:
            start.wait(timeout=10)
            create_schema(conn)
            assert _user_version(conn) == SCHEMA_VERSION
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert conn.execute("SELECT COUNT(*) FROM v_chain_summary").fetchone()[0] == 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        initializers = [executor.submit(initialize) for _ in range(4)]
        for initializer in initializers:
            initializer.result(timeout=15)


def test_forward_incompatible_db_is_refused() -> None:
    """A DB stamped newer than SCHEMA_VERSION raises a clear RuntimeError."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        with pytest.raises(RuntimeError, match="newer than"):
            create_schema(conn)
    finally:
        conn.close()
