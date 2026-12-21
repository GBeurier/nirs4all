"""Standalone regression predictions in an existing native Core project.

DAG-ML owns the stored points and interval arithmetic. The SDK annotation keeps
the identity, provenance and display fields needed to rebuild a
``PredictResult``, including the original calibration evidence behind any
guarantee. Nothing here creates, migrates or falls back to an SDK store.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from nirs4all_core import native_workspace

from nirs4all.api.result import (
    PredictResult,
    _index_labels,
    _metadata_mapping,
    _metadata_sample_ids,
    _non_empty_array_or_none,
    _predict_result_result_metadata,
    _prediction_record_preprocessing_steps,
    _prediction_row_ids,
    _strict_json_mapping,
)
from nirs4all.pipeline.dagml.conformal_contracts import (
    CalibratedPredictionBlock,
    CalibratedRunResult,
    ConformalCalibrationArtifact,
    ConformalIntervalBlock,
)
from nirs4all.pipeline.dagml.training_contracts import tcv1_sha256

_ANNOTATION_PROFILE = "nirs4all.sdk.prediction.v1"
_CALIBRATION_PROFILE = "nirs4all.python.conformal-calibration-artifact.v1"
_CALIBRATION_ROUTE = "provided_arrays"
_PHYSICAL_ROLE = "physical_sample_ids"
_PAYLOAD_KEYS = frozenset(
    {
        "dataset_name",
        "metadata",
        "metric",
        "model_classname",
        "model_name",
        "n_features",
        "point_ndim",
        "preprocessings",
        "result_metadata",
        "sample_indices",
        "sample_label_role",
    }
)
_CALIBRATION_EVIDENCE = (
    "calibrated_result_fingerprint",
    "calibration_replay_source",
    "conformal_artifact",
    "conformal_guarantee_status",
    "source_calibrated_result_fingerprint",
    "tuning_calibration_source",
)


def save_native_prediction(
    workspace_path: str | Path,
    result: PredictResult,
    *,
    dataset_name: str | None,
    metadata: Mapping[str, Any] | None,
    result_metadata: Mapping[str, Any] | None,
    X: Any | None,
    spectra: Any | None,
    sample_indices: Any | None,
    model_name: str | None,
    model_classname: str | None,
    pipeline_id: str | None,
    chain_id: str | None,
    partition: str,
    metric: str | None,
    task_type: str,
    n_features: int | None,
    preprocessings: str | Sequence[str] | None,
) -> str:
    """Append a standalone regression prediction to an existing Core project.

    Arguments have the meaning documented by ``save_workspace_predict_result``.
    The calibration evidence is verified, then stored unchanged so that a loaded
    result can be verified again and saved to another project. It includes the
    residual scores and the calibration sample IDs, groups and metadata.

    Returns:
        The new catalog prediction ID.

    Raises:
        ValueError: If the result needs replay, lineage or calibration semantics
            that a standalone prediction cannot hold, its evidence conflicts, or
            a value cannot be stored exactly.
    """
    prediction_metadata = _metadata_mapping(result.metadata)
    provenance = _metadata_mapping(prediction_metadata.get("native_prediction"))
    if provenance.get("profile") != _ANNOTATION_PROFILE:
        provenance = {}
    if n_features is None:
        n_features = provenance.get("n_features")
    sources = [_metadata_mapping(source) for source in (prediction_metadata, prediction_metadata.get("result_metadata"), result_metadata, metadata)]
    if partition != "prediction":
        raise ValueError(f"Native standalone predictions support only partition='prediction', not {partition!r}")
    if task_type != "regression" or any("scoring_target_projection" in source for source in sources):
        raise ValueError("Native standalone predictions support only regression values")
    if pipeline_id is not None or chain_id is not None:
        raise ValueError("Native standalone predictions cannot link to a pipeline_id or chain_id")
    if any(_non_empty_array_or_none(value) is not None for value in (X, spectra, *(source.get(key) for source in sources for key in ("X", "spectra")))):
        raise ValueError("Native standalone predictions cannot store X or spectra replay matrices")

    row_ids = _prediction_row_ids(result, _index_labels(sample_indices), _metadata_sample_ids(metadata), _metadata_sample_ids(result_metadata))
    sample_metadata = _strict_json_mapping(metadata, "save_workspace_predict_result.metadata")
    prediction: dict[str, Any] = {"schema_version": 1, "points": _matrix(_regression_points(result.y_pred))}
    if row_ids is not None:
        prediction["sample_labels"] = list(row_ids)
    fields: dict[str, Any] = {}
    if result.intervals:
        if result.y_pred.ndim == 2 and result.y_pred.shape[1] != 1:
            raise ValueError("SDK provided_arrays calibration requires a single target")
        artifact = _verified_artifact(result, row_ids)
        evidence, loaded_metadata = _calibration_evidence(result.metadata)
        if {**evidence, **(result_metadata or {})} != evidence or any(key in sample_metadata for key in _CALIBRATION_EVIDENCE):
            raise ValueError("Publication metadata cannot change a calibrated result. Pass additional fields through metadata")
        stored_metadata = _strict_json_mapping(evidence, "save_workspace_predict_result.result_metadata")
        sample_metadata = {**_strict_json_mapping(loaded_metadata, "save_workspace_predict_result.metadata"), **sample_metadata}
        calibrated_fields, fields["bounds"] = _calibration_fields(artifact, result)
        prediction.update(calibrated_fields)
    elif _claims_calibration(*sources):
        raise ValueError("A conformal artifact or active guarantee requires its materialized intervals")
    else:
        stored_metadata = _predict_result_result_metadata(result, result_metadata, None)

    if provenance:
        sample_metadata.pop("native_prediction", None)
        stored_metadata.pop("native_prediction", None)
    payload = {
        "dataset_name": provenance.get("dataset_name", "prediction_dataset") if dataset_name is None else dataset_name,
        "metadata": sample_metadata,
        "metric": provenance.get("metric", "") if metric is None else metric,
        "model_classname": provenance.get("model_classname", "") if model_classname is None else model_classname,
        "model_name": model_name if model_name is not None else result.model_name,
        "n_features": None if n_features is None else int(n_features),
        "point_ndim": len(result.shape),
        "preprocessings": _prediction_record_preprocessing_steps({"preprocessings": result.preprocessing_steps if preprocessings is None else preprocessings}),
        "result_metadata": stored_metadata,
        "sample_indices": _positional_indices(result, sample_indices),
        "sample_label_role": None if row_ids is None else _PHYSICAL_ROLE,
    }
    # Core JSON rounds integers outside the TCV1 range to binary64; TCV1 refuses them.
    tcv1_sha256(payload)
    prediction_id = f"sdk.prediction.{uuid4().hex}"
    native_workspace(
        workspace_path,
        "append_prediction",
        prediction_id=prediction_id,
        prediction=prediction,
        annotation={"profile": _ANNOTATION_PROFILE, "payload": payload},
        **fields,
    )
    return prediction_id


def load_native_prediction(workspace_path: str | Path, prediction_id: str) -> PredictResult:
    """Load one standalone prediction from a Core project.

    Entries are immutable, so a concurrent append does not affect this read.

    Raises:
        KeyError: If the catalog has no standalone prediction with this ID.
        ValueError: If the record cannot be represented without losing meaning.
    """
    if not isinstance(prediction_id, str):
        raise TypeError("prediction_id must be a string")
    records = native_workspace(workspace_path, "read_predictions", read_only=True, prediction_id=prediction_id)["result"]
    if not records:
        raise KeyError(f"workspace prediction not found: {prediction_id}")
    record, = records
    return _to_predict_result(record)


def load_native_predictions(workspace_path: str | Path, dataset_name: str | None = None) -> list[PredictResult]:
    """Load standalone predictions in catalog order from a single Core revision.

    A dataset filter selects only records with an SDK annotation. Generic Core
    predictions declare no dataset.
    """
    records = native_workspace(workspace_path, "read_predictions", read_only=True)["result"]
    return [
        _to_predict_result(record) for record in records
        if dataset_name is None or (_sdk_payload(record) or {}).get("dataset_name") == dataset_name
    ]


def _regression_points(y_pred: Any) -> np.ndarray:
    """Convert predictions to binary64, refusing masked or inexact values."""
    if np.ma.is_masked(y_pred):
        raise ValueError("Native standalone predictions cannot store masked values")
    values = np.asarray(y_pred)
    if values.dtype.kind not in "fiu" or values.ndim not in (1, 2) or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Native standalone predictions require a nonempty finite numeric vector or matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        points = values.astype(np.float64, copy=False)
        # Compare in the original dtype. A mixed integer/float comparison would
        # first round both operands to binary64, losing low bits of int64.
        if (values.dtype.itemsize > 8 or (values.dtype.kind in "iu" and values.dtype.itemsize == 8)) and not np.array_equal(points.astype(values.dtype), values):
            raise ValueError("Native standalone predictions require values that binary64 represents exactly")
    return points


def _matrix(values: np.ndarray) -> list[list[float]]:
    rows: list[list[float]] = np.asarray(values, dtype=np.float64).reshape(len(values), -1).tolist()
    return rows


def _positional_indices(result: PredictResult, explicit: Any | None) -> list[int] | None:
    """Return row positions, leaving physical labels to the owner block."""
    for candidate in (explicit, result.sample_indices):
        indices = _non_empty_array_or_none(candidate)
        if indices is None or _index_labels(candidate) is not None:
            continue
        if np.ma.is_masked(candidate) or indices.dtype.kind not in "iu" or indices.shape != (len(result),) or int(indices.max()) > np.iinfo(np.int64).max:
            raise ValueError("sample_indices must contain one unmasked int64 position or physical label per prediction")
        return [int(index) for index in indices]
    return None


def _claims_calibration(*sources: Any) -> bool:
    """Report whether any metadata carries an artifact or an active guarantee."""
    return any(
        "conformal_artifact" in source or _metadata_mapping(source.get("conformal_guarantee_status")).get("status") == "active"
        for source in map(_metadata_mapping, sources)
    )


def _calibration_evidence(metadata: Mapping[str, Any]) -> tuple[Mapping[str, Any], dict[str, Any]]:
    """Separate the calibrated result's own metadata from sample metadata.

    A direct result holds only its own metadata. A loaded result nests it under
    ``result_metadata``, beside the sample metadata and copies of the guarantee.
    """
    nested = _metadata_mapping(metadata.get("result_metadata"))
    if "conformal_artifact" not in nested:
        return metadata, {}
    if any(key in metadata and metadata[key] != nested.get(key) for key in _CALIBRATION_EVIDENCE):
        raise ValueError("The prediction metadata conflicts with its calibration evidence")
    return nested, {key: value for key, value in metadata.items() if key != "result_metadata" and key not in _CALIBRATION_EVIDENCE}


def _verified_artifact(result: PredictResult, row_ids: tuple[str, ...] | None) -> ConformalCalibrationArtifact:
    """Rebuild the calibrated result to check its bounds, labels and guarantee.

    Its fingerprint covers the artifact, prediction, row order and metadata, so
    any change made after calibration is refused, both on save and on load.
    """
    evidence = dict(_calibration_evidence(result.metadata)[0])
    artifact_payload = evidence.pop("conformal_artifact", None)
    fingerprint = evidence.pop("calibrated_result_fingerprint", None)
    if not isinstance(artifact_payload, Mapping) or fingerprint is None:
        raise ValueError("Native conformal intervals require the original evidence of CalibratedRunResult.to_predict_result()")
    artifact = ConformalCalibrationArtifact.from_dict(artifact_payload)
    if artifact.spec.group_by or artifact.group_calibrators or artifact.spec.multi_target != "marginal":
        raise ValueError("Native standalone predictions support only ungrouped marginal calibration")
    if _metadata_mapping(result.calibration_replay_source).get("route") != _CALIBRATION_ROUTE or result.tuning_calibration_source is not None:
        raise ValueError(f"Native standalone predictions support only the {_CALIBRATION_ROUTE!r} calibration route")
    calibrated = CalibratedRunResult(
        artifact=artifact,
        prediction=CalibratedPredictionBlock(y_pred=result.y_pred, intervals=result.intervals),
        sample_ids=row_ids or (),
        metadata=evidence,
    )
    if calibrated.fingerprint != fingerprint:
        raise ValueError("The prediction no longer matches its calibrated_result_fingerprint")
    return artifact


def _calibration_fields(artifact: ConformalCalibrationArtifact, result: PredictResult) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the owner fields of a calibration and the endpoints DAG-ML must reproduce."""
    quantiles, bounds = [], []
    for coverage in result.interval_coverages:
        interval = result.interval(coverage)
        bounded = np.isfinite(interval.qhat)
        quantiles.append({"coverage": coverage, "radii": [float(interval.qhat)] if bounded else None})
        bounds.append({"coverage": coverage, "bounds": {"lower": _matrix(interval.lower), "upper": _matrix(interval.upper)} if bounded else None})
    calibration = {
        "authority": "host_declared",
        "source": {"profile": _CALIBRATION_PROFILE, "fingerprint": artifact.fingerprint},
        "method": artifact.spec.method,
        "unit": artifact.spec.unit,
        "interval_arithmetic": "binary64_point_minus_plus_radius",
        "calibration_sample_count": artifact.calibration_size,
        "multi_target_policy": artifact.spec.multi_target,
        "small_sample_policy": "unbounded",
        "quantiles": quantiles,
    }
    target_names = None if artifact.target_name is None else [artifact.target_name]
    return {"calibration": calibration, "target_names": target_names}, bounds


def _sdk_payload(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    annotation = _metadata_mapping(record.get("annotation"))
    return _metadata_mapping(annotation["payload"]) if annotation.get("profile") == _ANNOTATION_PROFILE else None


def _to_predict_result(record: Mapping[str, Any]) -> PredictResult:
    payload = _sdk_payload(record)
    return _generic_result(record) if payload is None else _sdk_result(record, payload)


def _generic_result(record: Mapping[str, Any]) -> PredictResult:
    """Expose a host-neutral record without promoting its labels to sample IDs."""
    prediction = record["prediction"]
    points = np.asarray(prediction["points"], dtype=np.float64)
    evidence = {key: record.get(key) for key in ("prediction_id", "result_fingerprint", "annotation")}
    evidence.update({key: prediction.get(key) for key in ("sample_labels", "target_names", "calibration")})
    return PredictResult(y_pred=points, metadata={"native_prediction": evidence}, intervals=_intervals(record, points.shape))


def _sdk_result(record: Mapping[str, Any], payload: Mapping[str, Any]) -> PredictResult:
    """Rebuild an SDK result after checking its annotation against the owner block."""
    prediction = record["prediction"]
    points = np.asarray(prediction["points"], dtype=np.float64)
    labels = prediction.get("sample_labels")
    if set(payload) != _PAYLOAD_KEYS or payload["sample_label_role"] != (None if labels is None else _PHYSICAL_ROLE):
        raise ValueError(f"Prediction {record['prediction_id']} has an invalid {_ANNOTATION_PROFILE} annotation")
    indices = payload["sample_indices"]
    if payload["point_ndim"] not in (1, 2) or (payload["point_ndim"] == 1 and points.shape[1] != 1) or (indices is not None and len(indices) != len(points)):
        raise ValueError(f"Prediction {record['prediction_id']} has an annotation that does not match its points")
    if payload["point_ndim"] == 1:
        points = points[:, 0]
    result = PredictResult.from_prediction_record(
        {
            "y_pred": points,
            "sample_ids": labels,
            "sample_indices": indices,
            "model_name": payload["model_name"],
            "preprocessings": payload["preprocessings"],
            "metadata": payload["metadata"],
            "result_metadata": payload["result_metadata"],
            "intervals": _intervals(record, points.shape),
        }
    )
    _check_calibration(result, prediction)
    result.metadata["native_prediction"] = {
        "profile": _ANNOTATION_PROFILE,
        **{key: payload[key] for key in ("dataset_name", "model_classname", "metric", "n_features")},
    }
    return result


def _intervals(record: Mapping[str, Any], shape: tuple[int, ...]) -> dict[float, ConformalIntervalBlock]:
    """Wrap the intervals derived by DAG-ML, including explicit unbounded coverage."""
    calibration = record["prediction"].get("calibration")
    if calibration is None:
        return {}
    intervals = {}
    for entry, quantile in zip(record["intervals"], calibration["quantiles"], strict=True):
        coverage, bounds = entry["coverage"], entry["bounds"]
        if bounds is None:
            intervals[coverage] = ConformalIntervalBlock(coverage, np.inf, np.full(shape, -np.inf), np.full(shape, np.inf))
            continue
        radii = quantile["radii"]
        qhat = radii[0] if len(radii) == 1 else np.asarray([radii], dtype=np.float64)
        lower, upper = (np.asarray(bounds[side], dtype=np.float64).reshape(shape) for side in ("lower", "upper"))
        intervals[coverage] = ConformalIntervalBlock(coverage, qhat, lower, upper)
    return intervals


def _check_calibration(result: PredictResult, prediction: Mapping[str, Any]) -> None:
    """Refuse SDK evidence that does not reproduce the owner's calibration."""
    if prediction.get("calibration") is None:
        if _claims_calibration(result.metadata, result.metadata.get("result_metadata")):
            raise ValueError("A conformal artifact or active guarantee has no stored calibration")
        return
    artifact = _verified_artifact(result, _prediction_row_ids(result))
    expected, _ = _calibration_fields(artifact, result)
    if any(prediction.get(key) != value for key, value in expected.items()):
        raise ValueError("The stored calibration does not match its conformal artifact")
