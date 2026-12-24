"""Read-only format detection and explicit workspace refusals."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from nirs4all.pipeline.dagml.rt import RtError

NATIVE_WORKSPACE_FORMAT = "nirs4all.native-workspace.v1"


@dataclass(frozen=True)
class WorkspaceFormatInfo:
    """The detected format, whether a runtime can open it and an explanation."""

    path: Path
    format: str
    supported: bool
    message: str


class UnsupportedWorkspace(RtError, ValueError):
    """The input format cannot be opened as an active workspace.

    ``explain`` of SDK 1.10.0 raised ``ValueError`` for a chain that it could not
    load. Code that catches this type still works.
    """

    def __init__(self, info: WorkspaceFormatInfo) -> None:
        self.path = info.path
        self.detected_format = info.format
        super().__init__(
            "replay",
            "unsupported_capability",
            f"Cannot open workspace at {info.path} ({info.format}). {info.message} Rename this folder and run again, or give a new "
            "one with workspace_path= or the environment variable NIRS4ALL_WORKSPACE. The old folder was not changed.",
            mitigation="Rename this folder and run again, or give a new one with workspace_path= or the environment variable NIRS4ALL_WORKSPACE.",
            unsupported_capability="unsupported_workspace_format",
        )


def _sqlite_has_prediction_arrays(path: Path) -> bool:
    # Detection only. A retired database must never gain WAL or SHM files
    # when the project is inspected, even if its journal mode was WAL.
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    try:
        # ``sqlite3.Connection``'s context manager controls transactions; it
        # does not close the connection.  Close this format-probe explicitly so
        # it cannot retain a WAL/SHM sidecar after ``WorkspaceStore`` closes.
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='prediction_arrays'").fetchone()
            return row is not None
    except sqlite3.DatabaseError:
        return False


def has_sqlite_store(root: Path) -> bool:
    """Return whether 1.10 wrote a store here. ``sqlite3.connect`` leaves an empty file when there was none."""
    path = root / "store.sqlite"
    return path.exists() and path.stat().st_size > 0


def _has_legacy_runs_tree(path: Path) -> bool:
    runs_dir = path / "runs"
    if not runs_dir.is_dir():
        return False
    return any(runs_dir.glob("*/*/manifest.yaml"))


def inspect_workspace_format(path: Path | str) -> WorkspaceFormatInfo:
    """Inspect a workspace or artifact without opening it through WorkspaceStore."""
    root = Path(path)

    if root.is_file():
        return WorkspaceFormatInfo(root, "file", False, "A workspace must be a directory.")

    sqlite_path = root / "store.sqlite"
    duckdb_path = root / "store.duckdb"

    # A filename can prompt a probe. Only Core can identify a native catalog.
    if (root / "catalog.sqlite").exists() and ((root / "objects").is_dir() or not (has_sqlite_store(root) or duckdb_path.exists())):
        import nirs4all_core

        native = getattr(nirs4all_core, "native_workspace", None)
        if not callable(native):
            raise RuntimeError("Inspecting catalog.sqlite requires a Core build with native workspace support")
        identity = native(root, "identity", read_only=True)
        if identity["schema"] != NATIVE_WORKSPACE_FORMAT:
            raise RuntimeError(f"Unsupported native workspace schema {identity['schema']!r}")
        if has_sqlite_store(root) or duckdb_path.exists():
            raise RuntimeError("Ambiguous workspace contains both native and SDK stores. Keep both histories and reconcile them separately.")
        return WorkspaceFormatInfo(
            root,
            NATIVE_WORKSPACE_FORMAT,
            True,
            f"Native project {identity['project_id']} ({identity['workspace_id']}) at revision {identity['revision']}.",
        )

    if duckdb_path.exists() and not has_sqlite_store(root):
        return WorkspaceFormatInfo(root, "duckdb-workspace", False, "DuckDB workspaces are unsupported.")

    if has_sqlite_store(root):
        if _sqlite_has_prediction_arrays(sqlite_path):
            return WorkspaceFormatInfo(root, "sqlite-workspace-legacy-arrays", False, "Embedded prediction arrays are unsupported.")
        return WorkspaceFormatInfo(root, "sqlite-workspace-v2", False, "nirs4all 1.10 or an earlier version wrote it, and this version cannot read it. To read its scores or export its models to .n4a, use that version.")

    if _has_legacy_runs_tree(root):
        return WorkspaceFormatInfo(root, "fs-runs-legacy", False, "Filesystem run manifests are unsupported.")

    return WorkspaceFormatInfo(root, "new-or-empty", True, "No existing nirs4all store was detected.")


def is_native_project(path: Path | str) -> bool:
    """Return whether *path* is a native Core project, as identified by Core."""
    return (Path(path) / "catalog.sqlite").exists() and inspect_workspace_format(path).format == NATIVE_WORKSPACE_FORMAT


__all__ = [
    "NATIVE_WORKSPACE_FORMAT",
    "UnsupportedWorkspace",
    "WorkspaceFormatInfo",
    "inspect_workspace_format",
    "is_native_project",
]
