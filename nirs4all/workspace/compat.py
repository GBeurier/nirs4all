"""Transition helpers for legacy workspace detection and conversion guidance."""

from __future__ import annotations

import shlex
import sqlite3
import warnings
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from nirs4all.pipeline.dagml.rt import RtError

TARGET_WORKSPACE_FORMAT = "nirs4all-workspace-v2"
NATIVE_WORKSPACE_FORMAT = "nirs4all.native-workspace.v1"


@dataclass(frozen=True)
class WorkspaceFormatInfo:
    """Read-only workspace format diagnosis used by the transition release."""

    path: Path
    format: str
    conversion_required: bool
    message: str
    conversion_command: str | None = None


class ConversionRequired(RtError):
    """A legacy workspace must be converted by an explicit Tools command."""

    def __init__(self, info: WorkspaceFormatInfo) -> None:
        command = info.conversion_command or build_conversion_command(info.path)
        self.path = info.path
        self.detected_format = info.format
        self.conversion_command = command
        super().__init__(
            "replay",
            "unsupported_capability",
            f"workspace at {info.path} uses detected format {info.format!r} and cannot be opened implicitly",
            mitigation=f"leave the source intact and convert it explicitly with: {command}",
            unsupported_capability="workspace_conversion_required",
            portable_level="legacy",
        )


def _quote_path(path: Path | str) -> str:
    return shlex.quote(str(path))


def default_conversion_output(path: Path) -> Path:
    """Return the default fresh output directory for a converted workspace."""
    if not path.name or path.name == "..":
        path = path.resolve()
    return path.with_name(f"{path.name}-workspace-v2")


def build_conversion_command(path: Path | str, output: Path | str | None = None) -> str:
    """Build the recommended no-in-place conversion command."""
    source = Path(path)
    target = Path(output) if output is not None else default_conversion_output(source)
    return "nirs4all-tools workspace convert " f"{_quote_path(source)} --output {_quote_path(target)} --verify"


def _sqlite_has_prediction_arrays(path: Path) -> bool:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    try:
        # ``sqlite3.Connection``'s context manager controls transactions; it
        # does not close the connection.  Close this format-probe explicitly so
        # it cannot retain a WAL/SHM sidecar after ``WorkspaceStore`` closes.
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='prediction_arrays'").fetchone()
            return row is not None
    except sqlite3.DatabaseError:
        return False


def _has_legacy_runs_tree(path: Path) -> bool:
    runs_dir = path / "runs"
    if not runs_dir.is_dir():
        return False
    return any(runs_dir.glob("*/*/manifest.yaml"))


def inspect_workspace_format(path: Path | str) -> WorkspaceFormatInfo:
    """Inspect a workspace or artifact without opening it through WorkspaceStore."""
    root = Path(path)

    if root.is_file():
        if root.suffix in {".n4a", ".py"} or root.name.endswith(".n4a.py"):
            return WorkspaceFormatInfo(
                path=root,
                format="legacy-artifact",
                conversion_required=True,
                message="Legacy nirs4all artifact detected; convert it before using V1 runtimes.",
                conversion_command=build_conversion_command(root),
            )
        return WorkspaceFormatInfo(root, "unknown-file", False, "File is not a recognized nirs4all workspace artifact.")

    sqlite_path = root / "store.sqlite"
    duckdb_path = root / "store.duckdb"

    # A filename can prompt a probe. Only Core can identify a native catalog.
    if (root / "catalog.sqlite").exists() and ((root / "objects").is_dir() or not (sqlite_path.exists() or duckdb_path.exists())):
        import nirs4all_core

        native = getattr(nirs4all_core, "native_workspace", None)
        if not callable(native):
            raise RuntimeError("Inspecting catalog.sqlite requires a Core build with native workspace support")
        identity = native(root, "identity", read_only=True)
        if identity["schema"] != NATIVE_WORKSPACE_FORMAT:
            raise RuntimeError(f"Unsupported native workspace schema {identity['schema']!r}")
        if sqlite_path.exists() or duckdb_path.exists():
            raise RuntimeError("Ambiguous workspace contains both native and SDK stores. Keep both histories and reconcile them separately.")
        return WorkspaceFormatInfo(
            root,
            NATIVE_WORKSPACE_FORMAT,
            False,
            f"Native project {identity['project_id']} ({identity['workspace_id']}) at revision {identity['revision']}. "
            "Use nirs4all_core.native_workspace for this project. Choose a separate directory for an SDK store.",
        )

    if duckdb_path.exists() and not sqlite_path.exists():
        return WorkspaceFormatInfo(
            path=root,
            format="duckdb-workspace",
            conversion_required=True,
            message=(
                "Legacy DuckDB workspace detected. Runtime opens are read-only with respect "
                f"to this source; convert it explicitly into a fresh {TARGET_WORKSPACE_FORMAT} workspace."
            ),
            conversion_command=build_conversion_command(root),
        )

    if sqlite_path.exists():
        if _sqlite_has_prediction_arrays(sqlite_path):
            return WorkspaceFormatInfo(
                path=root,
                format="sqlite-workspace-legacy-arrays",
                conversion_required=True,
                message=(
                    "Workspace uses the legacy prediction_arrays table. Convert it "
                    f"to {TARGET_WORKSPACE_FORMAT} before publishing or sharing it."
                ),
                conversion_command=build_conversion_command(root),
            )
        return WorkspaceFormatInfo(root, "sqlite-workspace-v2", False, "Workspace is already in the V1 SQLite format.")

    if _has_legacy_runs_tree(root):
        return WorkspaceFormatInfo(
            path=root,
            format="fs-runs-legacy",
            conversion_required=True,
            message=(
                "Legacy filesystem run manifests detected. This format cannot be "
                "opened in-place by V1 runtimes without risking a blank store; "
                "convert it into a fresh workspace first."
            ),
            conversion_command=build_conversion_command(root),
        )

    return WorkspaceFormatInfo(root, "new-or-empty", False, "No existing nirs4all store was detected.")


def is_native_project(path: Path | str) -> bool:
    """Return whether *path* is a native Core project, as identified by Core."""
    return (Path(path) / "catalog.sqlite").exists() and inspect_workspace_format(path).format == NATIVE_WORKSPACE_FORMAT


def warn_if_legacy_workspace(path: Path | str) -> WorkspaceFormatInfo:
    """Warn with a concrete conversion command when *path* is a legacy workspace."""
    info = inspect_workspace_format(path)
    if info.conversion_required:
        command = info.conversion_command or build_conversion_command(info.path)
        warnings.warn(f"{info.message} Conversion command: {command}", RuntimeWarning, stacklevel=2)
    return info


__all__ = [
    "ConversionRequired",
    "TARGET_WORKSPACE_FORMAT",
    "WorkspaceFormatInfo",
    "build_conversion_command",
    "default_conversion_output",
    "inspect_workspace_format",
    "is_native_project",
    "warn_if_legacy_workspace",
]
