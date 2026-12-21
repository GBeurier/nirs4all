"""Unsupported workspaces must stay untouched on inspection and open."""

from __future__ import annotations

import hashlib
import importlib.util
import sqlite3
from pathlib import Path

import pytest

from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from nirs4all.workspace.compat import UnsupportedWorkspace, inspect_workspace_format
from tests._legacy_oracle import run


def _snapshot(root: Path) -> tuple[dict[str, tuple[int, str]], set[str]]:
    files = {
        path.name: (
            path.stat().st_ino,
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
    import nirs4all_core

    def native(path: Path, operation: str, *, read_only: bool) -> dict:
        assert path.resolve() == tmp_path and operation == "identity" and read_only
        return {"schema": "nirs4all.native-workspace.v1", "project_id": "fruit", "workspace_id": "abc", "revision": 4}

    monkeypatch.setattr(nirs4all_core, "native_workspace", native, raising=False)
    (tmp_path / "catalog.sqlite").write_bytes(b"owned by Core")
    (tmp_path / "objects").mkdir()
    before = _snapshot(tmp_path)
    info = inspect_workspace_format(tmp_path)
    assert info.format == "nirs4all.native-workspace.v1"
    monkeypatch.chdir(tmp_path)
    assert inspect_workspace_format(".").message == info.message
    assert info.supported and "nirs4all-tools" not in info.message
    for read_only in (True, False):
        with pytest.raises(RuntimeError, match=r"fruit \(abc\) at revision 4"):
            WorkspaceStore(tmp_path, read_only=read_only)
    assert _snapshot(tmp_path) == before
    (tmp_path / "store.sqlite").write_bytes(b"earlier SDK store")
    before = _snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="Ambiguous workspace"):
        WorkspaceStore(tmp_path)
    assert _snapshot(tmp_path) == before


def test_existing_sdk_store_with_an_unrelated_catalog(tmp_path: Path) -> None:
    WorkspaceStore(tmp_path).close()
    (tmp_path / "catalog.sqlite").write_bytes(b"unrelated file")
    assert inspect_workspace_format(tmp_path).format == "sqlite-workspace-v2"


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

    with pytest.raises(UnsupportedWorkspace):
        run([], {}, engine="legacy", workspace_path=workspace)

    # The legacy runner may initialize its ordinary log directory before it
    # opens the workspace. It must still leave the DuckDB source byte-identical
    # and must not create a converted store or backup.
    assert _snapshot(workspace)[0]["store.duckdb"] == before[0]["store.duckdb"]
    assert not (workspace / "store.sqlite").exists()
    assert not (workspace / "store.duckdb.bak").exists()


def test_sqlite_legacy_arrays_refusal_is_immutable(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    database = workspace / "store.sqlite"
    with sqlite3.connect(database) as conn:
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
