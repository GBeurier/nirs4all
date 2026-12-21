"""Open or initialize SDK history through the native Core catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .compat import NATIVE_WORKSPACE_FORMAT, UnsupportedWorkspace, inspect_workspace_format


def project_pin(workspace_id: str | None, revision: int | None) -> dict[str, Any]:
    """Validate a host's optional workspace and revision precondition as one pair."""
    if workspace_id is None and revision is None:
        return {}
    if not isinstance(workspace_id, str) or not workspace_id or type(revision) is not int or revision < 0:
        raise ValueError("A workspace pin requires both expected_workspace_id and expected_revision")
    return {"expected_workspace_id": workspace_id, "expected_revision": revision}


def require_project(path: str | Path, *, pin: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the identity of an existing native project without creating files."""
    from nirs4all_core import native_workspace

    root = Path(path)
    if not (root / "catalog.sqlite").exists() or (root / "store.sqlite").exists() or (root / "store.duckdb").exists():
        info = inspect_workspace_format(root)
        if info.format == "new-or-empty":
            raise FileNotFoundError(f"Workspace store does not exist: {root}")
        raise UnsupportedWorkspace(info)
    receipt = native_workspace(root, "identity", read_only=True, **(pin or {}))
    if receipt["schema"] != NATIVE_WORKSPACE_FORMAT:
        raise RuntimeError(f"Unsupported native workspace schema {receipt['schema']!r}")
    return receipt


def ensure_project(path: str | Path) -> dict[str, Any]:
    """Create only the two Core project entries and preserve unrelated files."""
    from nirs4all_core import native_workspace

    root = Path(path)
    if (root / "catalog.sqlite").exists():
        return require_project(root)
    info = inspect_workspace_format(root)
    if info.format != "new-or-empty":
        raise UnsupportedWorkspace(info)
    root.parent.mkdir(parents=True, exist_ok=True)
    return native_workspace(root, "create", project_id="workspace", allow_existing_directory=True)
