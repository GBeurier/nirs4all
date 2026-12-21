"""Earlier workspace files stay untouched when the SDK refuses to open them."""

import sqlite3
from pathlib import Path

import pytest

from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


def _source(root):
    root.mkdir()
    with sqlite3.connect(root / "store.sqlite") as connection:
        connection.executescript((Path(__file__).parents[2] / "fixtures" / "workspace_schema_v2.sql").read_text())
        connection.execute("INSERT INTO runs(run_id,name,status) VALUES ('historical', 'Original run', 'completed')")
    (root / "artifacts").mkdir()
    (root / "artifacts" / "opaque.joblib").write_bytes(b"preserved without unpickling")
    (root / "arrays").mkdir()
    (root / "arrays" / "other.dat").write_bytes(b"preserved auxiliary content")
    return root


def _bytes(root):
    return {path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns) for path in root.rglob("*") if path.is_file()}


def test_earlier_workspace_cannot_be_upgraded_by_opening_it(tmp_path):
    source = _source(tmp_path / "source")
    original = _bytes(source)
    entries = set(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match="requires schema 5, got 2"):
        Predictions.from_workspace(source)
    assert _bytes(source) == original
    with pytest.raises(RuntimeError, match="schema version 2 is unsupported"):
        WorkspaceStore(source)
    assert _bytes(source) == original
    assert set(tmp_path.iterdir()) == entries
