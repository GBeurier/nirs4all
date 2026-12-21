"""Immutable SDK result documents in a native Core project.

Only the SDK interprets the JSON and verifies scientific fingerprints.
The labels in a document do not establish native run or prediction ownership.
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
) -> str:
    """Save a host result and its declared context as a single Core object."""
    from nirs4all_core import native_workspace

    from ._project import ensure_project, require_project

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
    fingerprint = result["fingerprint"]
    payload_json = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if pin:
        require_project(path, pin=pin)
    else:
        pin = {"expected_workspace_id": ensure_project(path)["workspace_id"]}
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

    from ._project import require_project

    label = "robustness report" if kind == "robustness" else f"{kind} result"
    try:
        identity = require_project(path, pin=pin)
    except FileNotFoundError as exc:
        raise KeyError(f"{label} not found: {key}") from exc
    pin = {
        "read_only": True, "expected_workspace_id": identity["workspace_id"], "expected_revision": identity["revision"],
    }
    profile = _profile(kind)
    record = native_workspace(path, "read_record", profile=profile, record_id=key, **pin)["result"]
    by_fingerprint = record is None
    if by_fingerprint:
        entries = native_workspace(path, "list", **pin)["result"].get("records", [])
        for entry in entries:
            if entry["profile"] == profile and entry["fingerprint"] == key:
                record = native_workspace(path, "read_record", profile=profile, record_id=entry["record_id"], **pin)["result"]
                break
    if record is None:
        raise KeyError(f"{label} not found: {key}")
    document = _decode_result(kind, record, expected_fingerprint=key if by_fingerprint else None)
    return _verify_result(kind, document)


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

    from ._project import require_project

    identity = require_project(path)
    records = native_workspace(
        path, "read_records", profile=_profile(kind), offset=max(0, offset),
        limit=None if limit < 0 else limit, read_only=True,
        expected_workspace_id=identity["workspace_id"], expected_revision=identity["revision"],
    )["result"]
    rows = []
    for record in records:
        document = _decode_result(kind, record)
        _verify_result(kind, document)
        rows.append(_result_row(kind, record["record_id"], document))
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
