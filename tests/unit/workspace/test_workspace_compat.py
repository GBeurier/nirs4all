from __future__ import annotations

import sqlite3
import subprocess
import sys

import pytest

from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from nirs4all.workspace.compat import UnsupportedWorkspace, inspect_workspace_format


def test_inspect_new_or_empty_workspace(tmp_path):
    workspace = tmp_path / "workspace"

    info = inspect_workspace_format(workspace)

    assert info.format == "new-or-empty"
    assert info.supported is True


def test_inspect_duckdb_workspace_preserves_source(tmp_path):
    workspace = tmp_path / "legacy"
    workspace.mkdir()
    (workspace / "store.duckdb").touch()

    info = inspect_workspace_format(workspace)

    assert info.format == "duckdb-workspace"
    assert info.supported is False
    assert "nirs4all-tools" not in info.message
    assert list(workspace.iterdir()) == [workspace / "store.duckdb"]


def test_inspect_sqlite_prediction_arrays_reports_legacy(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with sqlite3.connect(workspace / "store.sqlite") as conn:
        conn.execute("CREATE TABLE prediction_arrays (prediction_id TEXT PRIMARY KEY)")

    info = inspect_workspace_format(workspace)

    assert info.format == "sqlite-workspace-legacy-arrays"
    assert info.supported is False
    assert "unsupported" in info.message


def test_inspect_sqlite_workspace_closes_format_probe(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    database = workspace / "store.sqlite"
    sqlite3.connect(database).close()
    connections = []
    original_connect = sqlite3.connect

    class TrackingConnection(sqlite3.Connection):
        closed = False

        def close(self):
            self.closed = True
            return super().close()

    def tracking_connect(*args, **kwargs):
        kwargs["factory"] = TrackingConnection
        connection = original_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", tracking_connect)

    info = inspect_workspace_format(workspace)

    assert info.format == "sqlite-workspace-v2"
    assert info.supported is False
    assert len(connections) == 1
    assert connections[0].closed is True


def test_refuse_retired_wal_database_without_creating_sidecars(tmp_path):
    project = tmp_path / "retired"
    project.mkdir()
    database = project / "store.sqlite"
    connection = sqlite3.connect(database)
    try:
        assert connection.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        connection.execute("CREATE TABLE runs (id TEXT)")
    finally:
        connection.close()
    before = database.read_bytes()
    for opener in (WorkspaceStore, WorkspaceStore.open_readonly):
        with pytest.raises(UnsupportedWorkspace, match="unsupported"):
            opener(project)
    assert list(project.iterdir()) == [database]
    assert database.read_bytes() == before


@pytest.mark.parametrize("name", ["legacy-model.n4a", "experiment.py", "sample.csv"])
def test_inspect_rejects_non_workspace_files_by_kind(tmp_path, name):
    artifact = tmp_path / name
    artifact.write_bytes(b"private bytes")
    info = inspect_workspace_format(artifact)
    assert info.format == "file"
    assert not info.supported
    assert artifact.read_bytes() == b"private bytes"


def test_workspace_store_refuses_filesystem_legacy_workspace(tmp_path):
    workspace = tmp_path / "old-workspace"
    manifest = workspace / "runs" / "run-1" / "pipeline-1" / "manifest.yaml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("run_id: run-1\n", encoding="utf-8")

    with pytest.raises(UnsupportedWorkspace) as caught:
        WorkspaceStore(workspace)

    assert caught.value.detected_format == "fs-runs-legacy"
    assert manifest.read_text(encoding="utf-8") == "run_id: run-1\n"
    assert not (workspace / "store.sqlite").exists()


def test_first_list_of_runs_does_not_load_the_training_api(tmp_path):
    code = """
import sys
from nirs4all.workspace.store import WorkspaceStore

with WorkspaceStore(sys.argv[1]) as store:
    assert store.list_runs().height == 0
assert "nirs4all.api" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "workspace")], check=True, timeout=120)
