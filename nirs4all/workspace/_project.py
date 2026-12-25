"""Open or initialize SDK history through the native Core catalog."""

from __future__ import annotations

import random
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from .compat import NATIVE_WORKSPACE_FORMAT, UnsupportedWorkspace, has_sqlite_store, inspect_workspace_format

if TYPE_CHECKING:
    from nirs4all_core import Workspace

PROFILE = "nirs4all.python.run.v1"
RUN_END = "nirs4all.python.run-end.v1"
_T = TypeVar("_T")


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


def snapshot_pin(workspace_id: str, revision: int) -> dict[str, Any]:
    """Return the fields of a Core read that sees one revision, whatever other writers commit later."""
    from nirs4all_core import open_workspace_experiment

    # A Core without this field can only refuse the read when the revision is no longer the last one.
    reads_history = "at_revision" in signature(open_workspace_experiment).parameters
    return {"expected_workspace_id": workspace_id, "at_revision" if reads_history else "expected_revision": revision}


def open_snapshot(path: str | Path) -> Workspace:
    """Open a project whose reads keep the opened state, whatever other writers commit later."""
    from nirs4all_core import open_workspace

    # A Core without this option can only refuse the read after a foreign write.
    reads_history = "snapshot" in signature(open_workspace).parameters
    return open_workspace(path, snapshot=True) if reads_history else open_workspace(path)


def require_project(path: str | Path, *, pin: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the identity of an existing native project without creating files."""
    from nirs4all_core import native_workspace

    root = Path(path)
    if not (root / "catalog.sqlite").exists() or has_sqlite_store(root) or (root / "store.duckdb").exists():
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
    try:
        return native_workspace(root, "create", project_id="workspace", allow_existing_directory=True)
    except RuntimeError:
        # Core publishes the catalog last. Another process may have created the project first.
        for _ in range(50):
            if (root / "catalog.sqlite").exists():
                return require_project(root)
            time.sleep(0.02)
        if (root / "objects").exists():
            raise RuntimeError(f"{root / 'objects'} exists but is not part of a nirs4all workspace. Rename it, or give a new folder.") from None
        raise


def retry_on_conflict(action: Callable[[], _T]) -> _T:
    """Run a read and the write that depends on it again when another writer commits between them."""
    attempts = 50
    while True:
        attempts -= 1
        try:
            return action()
        except RuntimeError as exc:
            if "revision_conflict" not in str(exc):
                raise
            if not attempts:
                raise RuntimeError("revision_conflict: other writers changed the workspace at each of 50 attempts to publish. "
                                   "Nothing was stored. Try again when they have finished.") from exc
        time.sleep(random.uniform(0.0, 0.1))


def publish_at_current_revision(
    path: str | Path, operation: str, *, expected_workspace_id: str, check: Callable[[int], None] | None = None, **fields: Any,
) -> dict[str, Any]:
    """Publish one record or run after the last commit, whatever other writers add to the workspace.

    Only for records that another commit cannot make wrong: a new run, or the
    start or end of a group. ``check(revision)`` verifies what the record
    depends on at the revision of the publication, and raises if it changed.
    """
    from nirs4all_core import native_workspace

    def attempt() -> dict[str, Any]:
        revision = native_workspace(path, "identity", read_only=True, expected_workspace_id=expected_workspace_id)["revision"]
        if check is not None:
            check(revision)
        # Core copies the files of a run before it takes its place in the catalog. With a revision, each commit of
        # another process would refuse the run and copy a large model again. Only a check needs the revision.
        pinned = {} if check is None and operation.startswith("import_") else {"expected_revision": revision}
        return native_workspace(path, operation, expected_workspace_id=expected_workspace_id, **pinned, **fields)

    return retry_on_conflict(attempt)


def group_is_open(path: str | Path, workspace_id: str, run_id: str) -> Callable[[int], None]:
    """Return a check that a run group is still open at the revision of a publication."""
    from nirs4all_core import native_workspace

    def check(revision: int) -> None:
        end = native_workspace(path, "read_record", read_only=True, profile=RUN_END, record_id=run_id,
                               expected_workspace_id=workspace_id, expected_revision=revision)["result"]
        if end is not None:
            raise ValueError(f"The run group {run_id} was closed before this result was published")

    return check
