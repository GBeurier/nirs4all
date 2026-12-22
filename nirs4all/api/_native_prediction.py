"""Standalone predictions in a native Core project.

DAG-ML owns the stored points and interval arithmetic. The SDK annotation keeps
the identity, provenance and display fields needed to rebuild a
``PredictResult``, including the original calibration evidence behind any
guarantee. A fresh destination initializes a Core project.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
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
from nirs4all.workspace._project import ensure_project, require_project

if TYPE_CHECKING:
    from nirs4all_io import Dataset

    from nirs4all.pipeline.dagml.host_workspace import RetainedExperiment

_CLASSIFICATION_PROFILE = "dag-ml.standalone-classification-prediction.v1"
_CLASSIFICATION_TASKS = frozenset({"classification", "binary_classification", "multiclass_classification"})
_INPUT_SOURCES = ("X", "spectra")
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
    spectra: Any | None = None,
    input_dataset: Dataset | None = None,
    sample_indices: Any | None = None,
    model_name: str | None,
    model_classname: str | None = None,
    pipeline_id: str | None = None,
    chain_id: str | None = None,
    partition: str = "prediction",
    metric: str | None = None,
    task_type: str,
    class_vocabulary: Mapping[str, Any] | None,
    observed_class_ids: Sequence[int] | None = None,
    probabilities: Mapping[str, Any] | None = None,
    n_features: int | None = None,
    preprocessings: str | Sequence[str] | None,
    source: RetainedExperiment | None = None,
) -> str:
    """Append a standalone prediction, creating the Core project if needed.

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
    classification = task_type in _CLASSIFICATION_TASKS
    if partition != "prediction":
        raise ValueError(f"Native standalone predictions support only partition='prediction', not {partition!r}")
    if not classification and (task_type != "regression" or any("scoring_target_projection" in source for source in sources)):
        raise ValueError("Native standalone classification requires a declared task_type and class_vocabulary")
    if not classification and any(value is not None for value in (class_vocabulary, observed_class_ids, probabilities)):
        raise ValueError("class_vocabulary, observed_class_ids and probabilities require classification")
    if pipeline_id is not None or chain_id is not None:
        raise ValueError("Native standalone predictions cannot link to a pipeline_id or chain_id")

    row_ids = _prediction_row_ids(result, _index_labels(sample_indices), _metadata_sample_ids(metadata), _metadata_sample_ids(result_metadata))
    sample_metadata = _strict_json_mapping(_without_inputs(metadata), "save_workspace_predict_result.metadata")
    result_metadata = _without_inputs(result_metadata)
    fields: dict[str, Any] = {}
    dataset = _input_dataset(result, row_ids, X, spectra, input_dataset, sources)
    if dataset is not None:
        arrays = _input_arrays(dataset, row_ids, len(result))
        fields["input_dataset"] = dataset.to_dict()
        if n_features is None:
            n_features = next(iter(arrays.values())).shape[1]
    if classification:
        if result.intervals or _claims_calibration(*sources):
            raise ValueError("Standalone classification has no conformal intervals or guarantee")
        fields["profile"] = _CLASSIFICATION_PROFILE
        prediction = _classification_block(result, class_vocabulary, observed_class_ids, probabilities)
    else:
        prediction = {"schema_version": 1, "points": _matrix(_regression_points(result.y_pred))}
    if row_ids is not None:
        prediction["sample_labels"] = list(row_ids)
    if result.intervals:
        if result.y_pred.ndim == 2 and result.y_pred.shape[1] != 1:
            raise ValueError("SDK provided_arrays calibration requires a single target")
        artifact = _verified_artifact(result, row_ids)
        evidence, loaded_metadata = _calibration_evidence(result.metadata)
        if {**evidence, **(result_metadata or {})} != evidence or any(key in sample_metadata for key in _CALIBRATION_EVIDENCE):
            raise ValueError("Publication metadata cannot change a calibrated result. Pass additional fields through metadata")
        stored_metadata = _strict_json_mapping(evidence, "save_workspace_predict_result.result_metadata")
        sample_metadata = {**_strict_json_mapping(_without_inputs(loaded_metadata), "save_workspace_predict_result.metadata"), **sample_metadata}
        calibrated_fields, fields["bounds"] = _calibration_fields(artifact, result)
        prediction.update(calibrated_fields)
    elif _claims_calibration(*sources):
        raise ValueError(
            "A conformal artifact or active guarantee requires its materialized intervals. "
            "Use save_workspace_calibrated_result() with the original calibrated result."
        )
    else:
        stored_metadata = _predict_result_result_metadata(result, result_metadata, None)
        if classification:
            if stored_metadata.get("scoring_target_projection") != prediction_metadata.get("scoring_target_projection"):
                raise ValueError("Publication metadata cannot change the captured scoring target projection")
            stored_metadata["task_type"] = task_type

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
    if source is None:
        project = ensure_project(workspace_path)
        workspace_id, revision = project["workspace_id"], project["revision"]
    else:
        workspace_id, revision = source.workspace_id, source.revision
        fields["source_run"] = {"run_id": source.run_id, "sha256": source.sha256}
        if source.output_binding_id is not None:
            fields["source_run"]["output_binding_id"] = source.output_binding_id
    native_workspace(
        workspace_path,
        "append_prediction",
        expected_workspace_id=workspace_id,
        expected_revision=revision,
        prediction_id=prediction_id,
        prediction=prediction,
        annotation={"profile": _ANNOTATION_PROFILE, "payload": payload},
        **fields,
    )
    return prediction_id


def _without_inputs(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep replay arrays in the IO attachment and out of JSON annotations."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise ValueError("Prediction metadata must be a mapping")
    return {key: value for key, value in metadata.items() if key not in _INPUT_SOURCES}


def _input_dataset(
    result: PredictResult,
    row_ids: tuple[str, ...] | None,
    X: Any | None,
    spectra: Any | None,
    dataset: Dataset | None,
    metadata: Sequence[Mapping[str, Any]],
) -> Dataset | None:
    arrays = {}
    for key, explicit in zip(_INPUT_SOURCES, (X, spectra), strict=True):
        value = explicit if explicit is not None else next((source[key] for source in metadata if source.get(key) is not None), None)
        if value is not None:
            arrays[key] = value

    if dataset is None and not arrays:
        return None

    from nirs4all_io import Dataset

    if dataset is not None:
        if arrays or not isinstance(dataset, Dataset):
            raise ValueError("input_dataset must be an IO Dataset supplied without separate X or spectra matrices")
        return dataset

    # These are names within the IO attachment, not physical sample identities.
    labels = row_ids if row_ids is not None else tuple(f"observation:{index}" for index in range(len(result)))
    return Dataset.from_sources(arrays, sample_ids=labels)


def _input_arrays(dataset: Dataset, row_ids: Sequence[str] | None, row_count: int) -> dict[str, np.ndarray]:
    """Expose complete dense SDK inputs by role without sorting their IO rows."""
    from nirs4all_io import TensorSource

    ids = tuple(dataset.sample_ids)
    if len(ids) != row_count or (row_ids is not None and ids != tuple(row_ids)):
        raise ValueError("IO input_dataset sample_ids must match the prediction row count and exact order")
    sources = dataset.multimodal.sources
    if not sources or sources.keys() - set(_INPUT_SOURCES):
        raise ValueError("IO input_dataset supports only named X and spectra sources")
    result = {}
    for name in _INPUT_SOURCES:
        if name not in sources:
            continue
        source = sources[name]
        if not isinstance(source, TensorSource) or source.values.ndim != 2 or tuple(source.sample_ids) != ids or not np.all(source.presence_mask):
            raise ValueError(f"IO input_dataset {name} must be a complete row-aligned dense matrix")
        result[name] = source.values
    return result


def _classification_block(
    result: PredictResult,
    vocabulary: Mapping[str, Any] | None,
    observed_class_ids: Sequence[int] | None,
    probabilities: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Translate original labels into the explicitly declared DAG class IDs."""
    declared = _strict_json_mapping(vocabulary, "class_vocabulary")
    names = declared.get("label_names")
    ids = declared.get("class_labels")
    if not isinstance(names, list) or not isinstance(ids, list) or len(names) != len(ids) or not names:
        raise ValueError("Classification requires class_vocabulary with matching label_names and class_labels")
    kind = type(names[0])
    if kind not in (int, str) or any(type(name) is not kind for name in names) or len(set(names)) != len(names):
        raise ValueError("class_vocabulary label_names must contain unique homogeneous strings or int64 values")
    values = result.y_pred
    if np.ma.is_masked(values) or values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] != 1):
        raise ValueError("Standalone classification requires one unmasked target")
    name_to_id = dict(zip(names, ids, strict=True))
    predicted = []
    for value in values.ravel().tolist():
        if isinstance(value, np.generic):
            value = value.item()
        if (kind is int and type(value) is float and value.is_integer() and abs(value) < 2**53
                and getattr(result, "_prediction_class_axis", None) is not None):
            # The captured DAG callback transports categorical IDs as f64.
            value = int(value)
        if type(value) is not kind or value not in name_to_id:
            raise ValueError("Prediction contains a class label outside the declared class_vocabulary")
        predicted.append(name_to_id[value])
    targets = result.metadata.get("target_names")
    return {
        "schema_version": 1,
        "target_name": targets[0] if isinstance(targets, (list, tuple)) and len(targets) == 1 else None,
        "vocabulary": declared,
        "predicted_class_ids": predicted,
        "observed_class_ids": None if observed_class_ids is None else list(observed_class_ids),
        "probabilities": None if probabilities is None else _strict_json_mapping(probabilities, "probabilities"),
    }


def _verify_revision(workspace_path: str | Path, receipt: Mapping[str, Any]) -> None:
    """Require an unchanged catalog across standalone and evaluation reads."""
    native_workspace(
        workspace_path, "identity", read_only=True,
        expected_workspace_id=receipt["workspace_id"], expected_revision=receipt["revision"],
    )


def load_native_prediction(workspace_path: str | Path, prediction_id: str) -> PredictResult:
    """Load one standalone result or one SDK evaluation from a Core project.

    An absent standalone entry can resolve to a linked evaluation row. Errors
    verifying a standalone entry are propagated before evaluating that lookup.
    """
    from nirs4all.workspace.store import WorkspaceStore

    if not isinstance(prediction_id, str):
        raise TypeError("prediction_id must be a string")
    identity = require_project(workspace_path)
    receipt = native_workspace(
        workspace_path, "read_predictions", read_only=True, prediction_id=prediction_id,
        expected_workspace_id=identity["workspace_id"],
    )
    if receipt["result"] and "experiment_output" not in receipt["result"][0]:
        record, = receipt["result"]
        return _to_predict_result(record)
    with WorkspaceStore.open_readonly(workspace_path) as store:
        store.check_identity(receipt["workspace_id"], receipt["revision"])
        evaluation = store.get_prediction(prediction_id, load_arrays=True)
    _verify_revision(workspace_path, receipt)
    if evaluation is None:
        if receipt["result"]:
            return _to_predict_result(receipt["result"][0])
        raise KeyError(f"workspace prediction not found: {prediction_id}")
    return _evaluation_result(evaluation)


def native_prediction_records(
    workspace_path: str | Path, dataset_name: str | None = None, *, prediction_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return standalone records and SDK evaluations from a single revision.

    Preserve score-only rows for diagnostics. A dataset filter selects only
    records with an SDK dataset label.
    """
    from nirs4all.data import Predictions
    from nirs4all.workspace.store import WorkspaceStore

    with Predictions() as evaluations, WorkspaceStore.open_readonly(workspace_path) as store:
        filters = {"prediction_id": prediction_id} if prediction_id is not None else {}
        receipt = native_workspace(workspace_path, "read_predictions", read_only=True, **filters)
        store.check_identity(receipt["workspace_id"], receipt["revision"])
        store.load_predictions(evaluations, dataset_name=dataset_name, load_arrays=True)
        rows = evaluations.to_dicts()
    _verify_revision(workspace_path, receipt)
    if prediction_id is not None:
        rows = [row for row in rows if row["prediction_id"] == prediction_id]
    # A same-run prediction has both a typed Core block and an SDK
    # descriptor. Present it once, using the descriptor when available.
    linked = {row["prediction_id"] for row in rows if row["partition"] == "prediction"}
    standalone = [
        record for record in receipt["result"]
        if not ("experiment_output" in record and record["prediction_id"] in linked)
        and (dataset_name is None or (_sdk_payload(record) or {}).get("dataset_name") == dataset_name)
    ]
    return standalone, rows


def load_native_predictions(workspace_path: str | Path, dataset_name: str | None = None) -> list[PredictResult]:
    """Load point-bearing standalone predictions followed by evaluations."""
    standalone, rows = native_prediction_records(workspace_path, dataset_name)
    return [_to_predict_result(record) for record in standalone] + [_evaluation_result(row) for row in rows if row["n_samples"]]


def _evaluation_result(row: Mapping[str, Any]) -> PredictResult:
    """Wrap a stored measurement while keeping source evidence descriptive."""
    from nirs4all.pipeline.dagml.workspace_record import PROFILE

    sample_metadata = dict(_metadata_mapping(row.get("sample_metadata", row.get("metadata"))))
    sample_metadata.pop("result_metadata", None)
    result_metadata = dict(_metadata_mapping(row.get("result_metadata")))
    for metadata in (sample_metadata, result_metadata):
        metadata.pop("conformal_guarantee_status", None)
    point_fields = ("y_pred", "sample_ids", "sample_indices", "model_name", "preprocessing_steps", "preprocessings")
    result = PredictResult.from_prediction_record({
        **{key: row[key] for key in point_fields if key in row},
        "metadata": sample_metadata,
        "result_metadata": result_metadata,
    })
    projection = _metadata_mapping(result_metadata.get("dagml_projection"))
    workspace_run = _metadata_mapping(result_metadata.get("workspace_run"))
    result.metadata["native_prediction"] = {
        "profile": PROFILE,
        "prediction_id": row["prediction_id"],
        "run_id": workspace_run.get("run_id"),
        "pipeline_id": row["pipeline_id"],
        "chain_id": row["chain_id"],
        "dataset_name": row["dataset_name"],
        "model_classname": row.get("model_classname", row.get("model_class")),
        "partition": row["partition"],
        "fold_id": row["fold_id"],
        "task_type": row["task_type"],
        "metric": row["metric"],
        "scores": row["scores"],
        **{key: projection[key] for key in ("variant_id", "producer_node", "target_names") if key in projection},
    }
    for key in ("y_true", "y_proba", "weights"):
        values = _non_empty_array_or_none(row.get(key))
        if values is not None:
            result.metadata[key] = values.tolist()
    return result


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
        raise ValueError(
            "Native conformal intervals require the original evidence of CalibratedRunResult.to_predict_result(). "
            "Use save_workspace_calibrated_result() to store the original calibrated result."
        )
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
    result = _generic_result(record) if payload is None else _sdk_result(record, payload)
    if "source_run" in record:
        result.metadata["native_prediction"]["source_run"] = record["source_run"]
    if "experiment_output" in record:
        result.metadata["native_prediction"]["experiment_output"] = record["experiment_output"]
    return result


def _result_arrays(record: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Project the verified owner result and its optional IO feature sources."""
    prediction = record["prediction"]
    category = {}
    if "vocabulary" in prediction:
        names = prediction["vocabulary"]["label_names"]
        labels = [names[class_id] for class_id in prediction["predicted_class_ids"]]
        points = np.asarray(labels, dtype=np.int64 if isinstance(names[0], int) else str).reshape(-1, 1)
        category = {key: prediction[key] for key in ("vocabulary", "observed_class_ids", "probabilities", "target_name")}
    else:
        points = np.asarray(prediction["points"], dtype=np.float64)
    inputs = {}
    if "input_dataset" in record:
        from nirs4all_io import Dataset

        dataset = Dataset.from_dict(record["input_dataset"])
        inputs = _input_arrays(dataset, prediction.get("sample_labels"), len(points))
    return points, category, inputs


def _generic_result(record: Mapping[str, Any]) -> PredictResult:
    """Expose a host-neutral record without promoting its labels to sample IDs."""
    prediction = record["prediction"]
    points, category, inputs = _result_arrays(record)
    evidence = {key: record.get(key) for key in ("prediction_id", "result_fingerprint", "annotation")}
    evidence.update({key: prediction.get(key) for key in ("sample_labels", "target_names", "calibration")})
    if category:
        evidence["classification"] = category
    return PredictResult.from_prediction_record({
        "y_pred": points, "metadata": {"native_prediction": evidence}, "intervals": _intervals(record, points.shape), **inputs,
    })


def _sdk_result(record: Mapping[str, Any], payload: Mapping[str, Any]) -> PredictResult:
    """Rebuild an SDK result after checking its annotation against the owner block."""
    prediction = record["prediction"]
    points, category, inputs = _result_arrays(record)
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
            **inputs,
        }
    )
    _check_calibration(result, prediction)
    provenance = {
        "profile": _ANNOTATION_PROFILE,
        **{key: payload[key] for key in ("dataset_name", "model_classname", "metric", "n_features")},
    }
    if category:
        provenance["classification"] = category
    result.metadata["native_prediction"] = provenance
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
