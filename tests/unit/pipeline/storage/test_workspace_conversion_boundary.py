"""Unsupported workspaces must stay untouched on inspection and open."""

from __future__ import annotations

import hashlib
import importlib.util
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from nirs4all.workspace.compat import UnsupportedWorkspace, inspect_workspace_format


def _snapshot(root: Path) -> tuple[dict[str, tuple[int, int, str]], set[str]]:
    files = {
        path.name: (
            path.stat().st_ino,
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in root.iterdir()
        if path.is_file()
    }
    return files, {path.name for path in root.iterdir()}


def test_strict_package_has_no_runtime_migration_module() -> None:
    assert importlib.util.find_spec("nirs4all.pipeline.storage.migration") is None
    assert importlib.util.find_spec("nirs4all.workspace.upgrade") is None
    assert not hasattr(WorkspaceStore, "_qualify_migration_arrays")


def test_native_project_cannot_acquire_a_second_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nirs4all_core import native_workspace

    project = tmp_path / "native"
    identity = native_workspace(project, "create", project_id="fruit")
    workspace_id = identity["workspace_id"]
    revision = identity["revision"]
    before = _snapshot(project)
    info = inspect_workspace_format(project)
    assert info.format == "nirs4all.native-workspace.v1"
    assert info.message == f"Native project fruit ({workspace_id}) at revision {revision}."
    monkeypatch.chdir(project)
    assert inspect_workspace_format(".").message == info.message
    assert info.supported and "nirs4all-tools" not in info.message
    for read_only in (True, False):
        with WorkspaceStore(project, read_only=read_only) as store:
            store.check_identity(workspace_id, revision)
    assert not (project / "store.sqlite").exists()
    assert _snapshot(project) == before

    database = project / "store.sqlite"
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("CREATE TABLE runs (id TEXT)")
    before = _snapshot(project)
    for read_only in (True, False):
        with pytest.raises(RuntimeError, match="Ambiguous workspace"):
            WorkspaceStore(project, read_only=read_only)
    assert _snapshot(project) == before


def test_existing_sdk_store_with_an_unrelated_catalog(tmp_path: Path) -> None:
    with closing(sqlite3.connect(tmp_path / "store.sqlite")) as conn:
        conn.execute("CREATE TABLE runs (id TEXT)")
    (tmp_path / "catalog.sqlite").write_bytes(b"unrelated file")
    before = _snapshot(tmp_path)
    info = inspect_workspace_format(tmp_path)
    assert info.format == "sqlite-workspace-v2"
    assert not info.supported
    for read_only in (True, False):
        with pytest.raises(UnsupportedWorkspace, match="sqlite-workspace-v2"):
            WorkspaceStore(tmp_path, read_only=read_only)
    assert _snapshot(tmp_path) == before


def test_duckdb_open_is_refused_and_preserves_source(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "store.duckdb").write_bytes(b"legacy-duckdb-placeholder")
    before = _snapshot(workspace)

    info = inspect_workspace_format(workspace)
    assert info.format == "duckdb-workspace"
    assert not info.supported
    assert "nirs4all-tools" not in info.message

    with pytest.raises(UnsupportedWorkspace) as caught:
        WorkspaceStore(workspace)
    with pytest.raises(UnsupportedWorkspace):
        Predictions(workspace / "store.duckdb")

    assert caught.value.unsupported_capability == "unsupported_workspace_format"
    assert _snapshot(workspace) == before

    features = np.arange(24, dtype=np.float64).reshape(6, 4)
    with pytest.raises(UnsupportedWorkspace):
        nirs4all.run(
            [Ridge()], (features, features[:, 0]), workspace_path=workspace,
            engine="dag-ml", save_charts=False, verbose=0,
        )
    assert _snapshot(workspace) == before
    assert not (workspace / "store.sqlite").exists()
    assert not (workspace / "store.duckdb.bak").exists()


def test_sqlite_legacy_arrays_refusal_is_immutable(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    database = workspace / "store.sqlite"
    with closing(sqlite3.connect(database)) as conn:
        conn.execute("CREATE TABLE prediction_arrays (prediction_id TEXT PRIMARY KEY, y_true TEXT)")
    before = _snapshot(workspace)

    info = inspect_workspace_format(workspace)
    assert info.format == "sqlite-workspace-legacy-arrays"
    assert not info.supported

    with pytest.raises(UnsupportedWorkspace):
        WorkspaceStore(workspace)

    assert _snapshot(workspace) == before
    assert not (workspace / "store.sqlite-wal").exists()
    assert not (workspace / "store.sqlite-shm").exists()
