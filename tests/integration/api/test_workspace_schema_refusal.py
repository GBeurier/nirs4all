"""Earlier workspace files stay untouched when the SDK refuses to open them."""

import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import pytest

from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from nirs4all.workspace.compat import UnsupportedWorkspace, inspect_workspace_format


def _source(root):
    root.mkdir()
    with closing(sqlite3.connect(root / "store.sqlite")) as connection, connection:
        connection.executescript((Path(__file__).parents[2] / "fixtures" / "workspace_schema_v2.sql").read_text())
        connection.execute("INSERT INTO runs(run_id,name,status) VALUES ('historical', 'Original run', 'completed')")
    (root / "artifacts").mkdir()
    (root / "artifacts" / "opaque.joblib").write_bytes(b"preserved without unpickling")
    (root / "arrays").mkdir()
    (root / "arrays" / "other.dat").write_bytes(b"preserved auxiliary content")
    return root


def _bytes(root):
    return {path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("layout", ["plain", "empty-wal", "committed-wal"])
def test_earlier_workspace_cannot_be_upgraded_by_opening_it(tmp_path, layout):
    source = _source(tmp_path / "source")
    database = source / "store.sqlite"
    if layout != "plain":
        with closing(sqlite3.connect(database)) as setup:
            assert setup.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"

    session = nullcontext() if layout == "plain" else closing(sqlite3.connect(database))
    with session as writer:
        expected_name = "Original run"
        if writer is not None:
            if layout == "committed-wal":
                expected_name = "Committed WAL"
                writer.execute("UPDATE runs SET name = ? WHERE run_id = 'historical'", (expected_name,))
                writer.commit()
            assert writer.execute("PRAGMA user_version").fetchone()[0] == 2
            assert ((source / "store.sqlite-wal").stat().st_size != 0) is (layout == "committed-wal")
            assert (source / "store.sqlite-shm").exists()

        original = _bytes(source)
        entries = set(tmp_path.iterdir())
        info = inspect_workspace_format(source)
        assert info.format == "sqlite-workspace-v2" and not info.supported
        for opener in (Predictions.from_workspace, WorkspaceStore, WorkspaceStore.open_readonly):
            with pytest.raises(UnsupportedWorkspace, match="sqlite-workspace-v2"):
                opener(source)
            assert _bytes(source) == original
            assert set(tmp_path.iterdir()) == entries
        if writer is not None:
            assert writer.execute("SELECT name FROM runs WHERE run_id = 'historical'").fetchone() == (expected_name,)
