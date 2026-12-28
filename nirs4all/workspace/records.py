"""The calibrations and reports that a workspace keeps next to its runs. Core stores each of them as one record."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nirs4all_core._native_pipeline import _invoke


def save_record(path: str | Path, profile: str, result: Mapping[str, Any], *, record_id: str | None, name: str, metadata: Mapping[str, Any] | None) -> str:
    """Add a result to a workspace, which is made when it does not exist, and return its identifier."""
    payload = {"record_id": record_id, "name": name, "metadata": dict(metadata or {}), "result": dict(result)}
    saved = _invoke(None, "workspace-save-result", payload, workspace=path, profile=profile)
    return str(saved["record_id"])


def read_record(path: str | Path, profile: str, record_id: str) -> dict[str, Any]:
    """Read a result of a workspace by its identifier."""
    try:
        return _invoke(None, "workspace-load-result", None, workspace=path, profile=profile, record_id=record_id)
    except RuntimeError as error:
        if f"no record `{record_id}`" in str(error):
            raise KeyError(f"the workspace {path} has no record {record_id!r} of {profile}") from error
        raise
