"""The calibrations and reports that a workspace keeps next to its runs. Core stores each of them as one record."""

from __future__ import annotations

import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from nirs4all_core import create_workspace, native_workspace, open_workspace


def save_record(path: str | Path, profile: str, result: Mapping[str, Any], *, record_id: str | None, name: str, metadata: Mapping[str, Any] | None) -> str:
    """Add a result to a workspace, which is made when it does not exist, and return its identifier."""
    if not (Path(path) / "catalog.sqlite").exists():
        create_workspace(path).close()
    key = str(uuid4()) if record_id is None else record_id
    payload = json.dumps({"name": name, "metadata": dict(metadata or {}), "result": dict(result)}, sort_keys=True, allow_nan=False)
    native_workspace(path, "append_record", profile=profile, record_id=key, fingerprint=sha256(payload.encode()).hexdigest(), payload_json=payload)
    return key


def read_record(path: str | Path, profile: str, record_id: str) -> dict[str, Any]:
    """Read a result of a workspace by its identifier."""
    with open_workspace(path) as workspace:
        record = workspace.record(profile, record_id)
    if record is None:
        raise KeyError(f"the workspace {path} has no record {record_id!r} of {profile}")
    return cast(dict[str, Any], json.loads(record["payload_json"])["result"])
