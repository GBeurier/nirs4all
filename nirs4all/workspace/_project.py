"""Open or initialize SDK history through the native Core catalog."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .compat import NATIVE_WORKSPACE_FORMAT, UnsupportedWorkspace, inspect_workspace_format


def run_timestamp(run_id: str, created_at: str | None) -> datetime | None:
    """Read the recorded UTC time or the publication time of an early native run."""
    if created_at is not None:
        parsed = datetime.fromisoformat(created_at)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    # Older native predictions used local wall time. Only an SDK-issued
    # run ID carries an unambiguous UTC timestamp for that profile.
    generated = re.fullmatch(r"(\d{8}T\d{12})Z-[0-9a-f]{8}", run_id)
    if generated is None:
        return None
    return datetime.strptime(generated[1], "%Y%m%dT%H%M%S%f").replace(tzinfo=UTC)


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
