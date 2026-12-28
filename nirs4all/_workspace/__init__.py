"""The workspace of the runs: its default folder, and the reader and writer of Core.

Every language opens the same folder. ``Workspace`` lists the runs, ranks their predictions, keeps named recipes,
exports models, merges other workspaces and removes runs.
"""

import os
from pathlib import Path


def get_active_workspace() -> Path:
    """Read NIRS4ALL_WORKSPACE, defaulting to the workspace in the current directory."""
    path = os.environ.get("NIRS4ALL_WORKSPACE")
    return Path(path) if path else Path.cwd() / "workspace"


def set_active_workspace(path: str | Path | None = None) -> Path:
    """Set NIRS4ALL_WORKSPACE for this process and its children, or clear it with None."""
    if path is None:
        os.environ.pop("NIRS4ALL_WORKSPACE", None)
    else:
        os.environ["NIRS4ALL_WORKSPACE"] = str(Path(path).resolve())
    return get_active_workspace()
