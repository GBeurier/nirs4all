"""Immutable SDK result documents in a native Core project.

Only the SDK interprets the JSON and verifies scientific fingerprints.
The labels in a document do not establish native run or prediction ownership.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from ._fields import canonical_optional_id, strict_json_mapping

ResultKind = Literal["tuning", "conformal", "robustness"]


def _profile(kind: ResultKind) -> str:
    return f"nirs4all.python.{kind}-result.v1"


def append_result(
    path: str | Path,
    kind: ResultKind,
    record_id: str | None,
    result: dict[str, Any],
    *,
    name: str,
    metadata: Mapping[str, Any] | None,
    labels: Mapping[str, str | None],
    provenance: Mapping[str, Any] | None = None,
) -> str:
    """Save a host result and its declared context as a single Core object."""
    from nirs4all_core import native_workspace

    operation = f"save_{kind}_result"
    key = canonical_optional_id(record_id, f"{operation}.{kind}_id") or str(uuid4())
    if not isinstance(name, str):
        raise TypeError(f"{operation}.name must be a string")
    document = {
        "name": name,
        "metadata": strict_json_mapping(metadata, f"{operation}.metadata"),
        "labels": {
            field: canonical_optional_id(value, f"{operation}.{field}")
            for field, value in labels.items() if value is not None
        },
        "provenance": dict(provenance or {}),
        "result": result,
    }
    native_workspace(
        path, "append_record", profile=_profile(kind), record_id=key, fingerprint=result["fingerprint"],
        payload_json=json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False),
    )
    return key


def read_result(path: str | Path, kind: ResultKind, key: str) -> dict[str, Any]:
    """Resolve an exact ID first, then a declared fingerprint in revision order.

    Callers decode the result with the profile's verifying constructor. The
    embedded fingerprint is mandatory and must match the catalogue claim.
    """
    from nirs4all_core import native_workspace

    profile = _profile(kind)
    record = native_workspace(path, "read_record", profile=profile, record_id=key, read_only=True)["result"]
    by_fingerprint = record is None
    if by_fingerprint:
        entries = native_workspace(path, "list", read_only=True)["result"].get("records", [])
        for entry in entries:
            if entry["profile"] == profile and entry["fingerprint"] == key:
                record = native_workspace(path, "read_record", profile=profile, record_id=entry["record_id"], read_only=True)["result"]
                break
    if record is None:
        label = "robustness report" if kind == "robustness" else f"{kind} result"
        raise KeyError(f"{label} not found: {key}")
    document: dict[str, Any] = json.loads(record["payload_json"])
    payload = document.get("result")
    if not isinstance(payload, dict) or not isinstance(document.get("provenance"), dict):
        raise ValueError(f"invalid workspace {kind} document")
    if payload.get("fingerprint") != record["fingerprint"] or (by_fingerprint and record["fingerprint"] != key):
        raise ValueError(f"workspace {kind} result fingerprint mismatch")
    return document
