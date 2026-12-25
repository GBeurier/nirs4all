"""Immutable SDK result documents in a native Core project.

Only the SDK interprets the JSON and verifies scientific fingerprints.
A label names an existing run, pipeline, chain, prediction or calibration, and
the result is no longer listed once that is removed. Core keeps the record.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload
from uuid import uuid4

from ._fields import canonical_optional_id, strict_json_mapping

if TYPE_CHECKING:
    from nirs4all.api.robustness import RobustnessReport
    from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult
    from nirs4all.pipeline.dagml.tuning_contracts import TuningResult

    from .store import WorkspaceStore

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
    pin: dict[str, Any] | None = None,
    check_labels: bool = True,
) -> str:
    """Save a host result and its declared context as a single Core object."""
    from nirs4all_core import native_workspace

    from ._project import ensure_project, require_project

    operation = f"save_{kind}_result"
    key = canonical_optional_id(record_id, f"{operation}.{kind}_id") or str(uuid4())
    if not isinstance(name, str):
        raise TypeError(f"{operation}.name must be a string")
    named = {field: canonical_optional_id(value, f"{operation}.{field}") for field, value in labels.items() if value is not None}
    document = {
        "name": name,
        "metadata": strict_json_mapping(metadata, f"{operation}.metadata"),
        "labels": named,
        "provenance": dict(provenance or {}),
        "result": result,
    }
    fingerprint = result["fingerprint"]
    payload_json = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if pin:
        require_project(path, pin=pin)
    else:
        pin = {"expected_workspace_id": ensure_project(path)["workspace_id"]}
    if named and check_labels:  # Reads all runs. Not needed for the run that the caller has just stored.
        from .store import WorkspaceStore

        with WorkspaceStore.open_readonly(path) as store:
            owners = _owners(store, kind)
        for field, value in named.items():
            if value not in owners[field]:
                raise ValueError(f"{operation}.{field}: the workspace {path} has no {value!r}")
    native_workspace(
        path, "append_record", profile=_profile(kind), record_id=key, fingerprint=fingerprint,
        payload_json=payload_json, **pin,
    )
    return key


@overload
def read_result(path: str | Path, kind: Literal["tuning"], key: str) -> TuningResult: ...


@overload
def read_result(path: str | Path, kind: Literal["conformal"], key: str) -> CalibratedRunResult: ...


@overload
def read_result(path: str | Path, kind: Literal["robustness"], key: str, *, pin: dict[str, Any] | None = None) -> RobustnessReport: ...


def read_result(
    path: str | Path, kind: ResultKind, key: str, *, pin: dict[str, Any] | None = None,
) -> TuningResult | CalibratedRunResult | RobustnessReport:
    """Verify a result by exact ID or by fingerprint in revision order."""
    from nirs4all_core import native_workspace

    from ._project import require_project, snapshot_pin

    label = "robustness report" if kind == "robustness" else f"{kind} result"
    try:
        identity = require_project(path, pin=pin)
    except FileNotFoundError as exc:
        raise KeyError(f"{label} not found: {key}") from exc
    pin = {"read_only": True, **snapshot_pin(identity["workspace_id"], identity["revision"])}
    profile = _profile(kind)
    owners = _remaining_owners(path, kind)
    record = native_workspace(path, "read_record", profile=profile, record_id=key, **pin)["result"]
    if record is not None:
        document = _decode_result(kind, record)
        if _is_listed(document, owners):
            return _verify_result(kind, document)
    for entry in native_workspace(path, "list", **pin)["result"].get("records", []):
        if entry["profile"] == profile and entry["fingerprint"] == key:
            record = native_workspace(path, "read_record", profile=profile, record_id=entry["record_id"], **pin)["result"]
            document = _decode_result(kind, record, expected_fingerprint=key)
            if _is_listed(document, owners):
                return _verify_result(kind, document)
    raise KeyError(f"{label} not found: {key}")


def _owners(store: WorkspaceStore, kind: ResultKind) -> dict[str, set[str]]:
    """List the IDs that a result of this kind can name."""
    from nirs4all_core import native_workspace

    owners = store._owner_ids()
    if kind == "robustness":
        records = native_workspace(store.workspace_path, "read_records", profile=_profile("conformal"), offset=0, limit=None,
                                   read_only=True, **store.snapshot())["result"]
        owners["conformal_id"] = {record["record_id"] for record in records if _is_listed(_decode_result("conformal", record), owners)}
    return owners


def _remaining_owners(path: str | Path, kind: ResultKind) -> dict[str, set[str]] | None:
    """List the IDs that a result can name, or return None while nothing was removed from the workspace."""
    from .store import WorkspaceStore

    with WorkspaceStore.open_readonly(path) as store:
        return _owners(store, kind) if store._has_removals() else None


def _is_listed(document: dict[str, Any], owners: dict[str, set[str]] | None) -> bool:
    """Say if everything that a result names is still there. A result goes away with its run, chain or prediction."""
    return owners is None or all(value in owners[field] for field, value in document["labels"].items())


def _decode_result(kind: ResultKind, record: dict[str, Any], *, expected_fingerprint: str | None = None) -> dict[str, Any]:
    document = json.loads(record["payload_json"])
    if not isinstance(document, dict):
        raise ValueError(f"invalid workspace {kind} document")
    payload = document.get("result")
    if not isinstance(payload, dict) or not isinstance(document.get("provenance"), dict):
        raise ValueError(f"invalid workspace {kind} document")
    fingerprint = record["fingerprint"]
    if payload.get("fingerprint") != fingerprint or (expected_fingerprint is not None and fingerprint != expected_fingerprint):
        raise ValueError(f"workspace {kind} result fingerprint mismatch")
    return document


def _verify_result(kind: ResultKind, document: dict[str, Any]) -> TuningResult | CalibratedRunResult | RobustnessReport:
    payload = document["result"]
    provenance = document["provenance"]
    if kind == "tuning":
        from nirs4all.pipeline.dagml.tuning_contracts import TuningResult

        study = TuningResult.from_dict(payload)
        if provenance.get("tuning_fingerprint") != study.tuning.fingerprint:
            raise ValueError("workspace tuning contract fingerprint mismatch")
        if provenance.get("score_scope") != "original_objective":
            raise ValueError("workspace tuning result has an unknown score scope")
        return study

    if kind == "conformal":
        from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult

        calibrated = CalibratedRunResult.from_dict(payload)
        if provenance.get("artifact_fingerprint") != calibrated.artifact.fingerprint:
            raise ValueError("workspace conformal artifact fingerprint mismatch")
        return calibrated

    from nirs4all.api.robustness import RobustnessReport

    report = RobustnessReport.from_dict(payload)
    if provenance.get("mode") != report.mode:
        raise ValueError("workspace robustness report mode mismatch")
    if provenance.get("scenario_count") != len(report.scenarios):
        raise ValueError("workspace robustness report scenario count mismatch")
    return report


def list_result_rows(path: str | Path, kind: ResultKind, *, limit: int, offset: int) -> list[dict[str, Any]]:
    """Verify and project one native history page in newest-first revision order."""
    from nirs4all_core import native_workspace

    from ._project import require_project, snapshot_pin

    identity = require_project(path)
    owners = _remaining_owners(path, kind)
    first, count = max(0, offset), None if limit < 0 else limit
    records = native_workspace(
        path, "read_records", profile=_profile(kind), offset=first if owners is None else 0,
        limit=count if owners is None else None, read_only=True,
        **snapshot_pin(identity["workspace_id"], identity["revision"]),
    )["result"]
    documents = [(record["record_id"], _decode_result(kind, record)) for record in records]
    if owners is not None:
        documents = [item for item in documents if _is_listed(item[1], owners)][first:None if count is None else first + count]
    rows = []
    for key, document in documents:
        _verify_result(kind, document)
        rows.append(_result_row(kind, key, document))
    return rows


def _compact_result_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"


def _result_row(kind: ResultKind, key: str, document: dict[str, Any]) -> dict[str, Any]:
    payload = document["result"]
    labels = document["labels"]
    row = {
        f"{kind}_id": key,
        "name": document["name"],
        "run_id": labels.get("run_id"),
        "pipeline_id": labels.get("pipeline_id"),
        "chain_id": labels.get("chain_id"),
        "result_fingerprint": payload["fingerprint"],
        "metadata": json.dumps(document["metadata"]),
        "created_at": None,  # Core records have a catalogue revision but no timestamp.
    }
    if kind == "tuning":
        tuning = payload["tuning"]
        tuning_fingerprint = document["provenance"]["tuning_fingerprint"]
        row.update(
            tuning_fingerprint=tuning_fingerprint,
            engine=tuning["engine"],
            metric=tuning["metric"],
            direction=tuning["direction"],
            best_value=payload["best_value"],
            n_trials=len(payload["trials"]),
            tuning_json=json.dumps(tuning | {"fingerprint": tuning_fingerprint}),
            result_json=_compact_result_json(payload),
        )
    elif kind == "conformal":
        artifact = payload["artifact"]
        row.update(
            prediction_id=labels.get("prediction_id"),
            artifact_fingerprint=artifact["fingerprint"],
            target_name=artifact["target_name"],
            coverages=json.dumps([interval["coverage"] for interval in payload["prediction"]["intervals"]]),
            artifact_json=_compact_result_json(artifact),
            result_json=_compact_result_json(payload),
        )
    else:
        row.update(
            prediction_id=labels.get("prediction_id"),
            conformal_id=labels.get("conformal_id"),
            mode=payload["mode"],
            scenario_count=len(payload["scenarios"]),
            slice_by=json.dumps(payload["slice_by"]),
            report_json=_compact_result_json(payload),
        )
    return row
