"""Prediction intervals from held-out rows. Core computes the calibration, the intervals and their coverage."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from nirs4all.api._model_rows import LabelledRows, comparable, labelled_rows, named_rows, names, predictor, training_samples
from nirs4all.api.result import PredictResult, _matching_sample_ids, _prediction_row_ids
from nirs4all.pipeline.dagml.training_contracts import tcv1_sha256


@dataclass(frozen=True)
class PredictionInterval:
    """The lower and upper limits at one coverage, with the shape of the predictions."""

    coverage: float
    lower: np.ndarray
    upper: np.ndarray


def calibrate(
    model: Any,
    data: Any,
    *,
    selector: Mapping[str, Any] | None = None,
    coverages: float | Sequence[float] = (0.9,),
    unit: str | None = None,
    group_by: str | Sequence[str] = (),
    multi_target_policy: str = "marginal",
    small_sample_policy: str = "error",
    training_ids: Sequence[str] | None = None,
    training_unit_ids: Sequence[str] | None = None,
    workspace_path: str | Path | None = None,
    archive: str | Path | None = None,
) -> dict[str, Any]:
    """Calibrate the prediction intervals of a model on labelled rows that it never saw.

    The intervals of new samples then hold the measured value with the requested frequency, when
    these samples come from the same population as the calibration rows. Use
    :func:`nirs4all.calibrate_predictions`, the function of Core, when the predictions are already known.

    Args:
        model: What :func:`nirs4all.predict` accepts, a fitted estimator, or the result of
            ``nirs4all_core.run_pipeline``.
        data: The rows to calibrate with: ``(X, y)``, a mapping with ``X``, ``y``, ``sample_ids`` and
            ``metadata``, or a dataset with ``selector``. A result of Core also accepts a public
            dataset record.
        coverages: One coverage or several, such as ``0.9``.
        unit: Metadata column of a unit larger than the sample, such as ``"plot"``, when the rows of one
            plot are not independent. Each unit gives one score. For a dataset with a declared
            repetition or sample column, this column is the default.
        group_by: Metadata columns whose values have their own intervals. The coverage is then promised in
            each group.
        multi_target_policy: ``"marginal"`` promises the coverage for each target alone, and
            ``"joint_max"`` for all targets of a sample together.
        small_sample_policy: ``"error"``, or ``"unbounded"`` for infinite intervals when there are too few
            units for a coverage.
        training_ids: Samples of the model, when it does not record them, like an estimator or a file.
        training_unit_ids: The same for the units.
        workspace_path: The workspace of a chain that ``model`` names.
        archive: A new ``.n4a`` file for the model and its calibration, when ``model`` is a ``.n4a`` file.

    Returns:
        The calibration, for :func:`predict_calibrated`. ``guarantee`` is ``"invalidated"`` when some of
        its samples trained or chose the model, and ``training_overlap`` says how this was checked.
    """
    import nirs4all_core as core

    if isinstance(model, (core.RunResult, core.NativePipeline)):
        if training_ids is not None:
            raise ValueError("a result of nirs4all_core.run_pipeline knows its training samples: omit training_ids")
        if not (isinstance(data, Mapping) and "schema" in data):
            rows = named_rows(data, selector)
            data, unit = rows.record(), unit if unit is not None else rows.unit
        return _calibrated(
            core.calibrate_pipeline, model, data, coverages=coverages, unit=unit, group_by=names(group_by), multi_target_policy=multi_target_policy,
            small_sample_policy=small_sample_policy, training_unit_ids=training_unit_ids, archive=archive)
    rows = labelled_rows(data, selector)
    points = predictor(model, workspace_path)(rows, rows.X)
    if points.y_proba is not None or points.class_names is not None or np.asarray(points.y_pred).dtype.kind not in "biuf":
        raise ValueError("prediction intervals need a regression. For the sets of classes of a classifier, give its probabilities and "
                         "`classes` to nirs4all.calibrate_predictions")
    rows.read_numbers()
    unit = unit if unit is not None else rows.unit
    known = training_ids if training_ids is not None else comparable(training_samples(model, workspace_path), rows)
    if known is not None and training_unit_ids is None and unit is not None and rows.spectro is not None:
        training_unit_ids = _units_of(rows.spectro, set(known), unit)
    return _calibrated(
        core.calibrate_predictions, rows.y, points.y_pred, rows.sample_ids, coverages=coverages, multi_target_policy=multi_target_policy,
        small_sample_policy=small_sample_policy, unit=unit, unit_ids=None if unit is None else _column(rows, unit),
        group_by=names(group_by), groups={name: _column(rows, name) for name in names(group_by)},
        training_ids=None if known is None else sorted(known), training_unit_ids=training_unit_ids,
        model=None if archive is None else model, archive=archive)


def _calibrated(function: Any, *args: Any, **options: Any) -> dict[str, Any]:
    """Call Core, and show its warnings at the line that called :func:`calibrate`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibration = cast(dict[str, Any], function(*args, **options))
    for entry in caught:
        warnings.warn(entry.message, UserWarning, stacklevel=3)
    return calibration


def _column(rows: LabelledRows, name: str) -> list[Any]:
    if name not in rows.metadata:
        raise ValueError(f"the rows have no metadata column {name!r}. Their columns are: {', '.join(rows.metadata) or 'none'}")
    return rows.metadata[name]


def _units_of(spectro: Any, known: set[str], unit: str) -> list[Any]:
    """The units of the training samples that are in the dataset of the calibration rows."""
    rows = labelled_rows(spectro)
    return sorted({str(value) for sample, value in zip(rows.sample_ids, _column(rows, unit), strict=True) if sample in known})


def predict_calibrated(
    calibration: Mapping[str, Any] | str | Path, y_pred: Any, sample_ids: Any = None, *, unit_ids: Any = None, groups: Mapping[str, Any] | None = None,
) -> PredictResult:
    """Prediction intervals of new samples.

    Args:
        calibration: What :func:`calibrate` returned, or a ``.n4a`` file that holds its calibration.
        y_pred: Predictions of the calibrated model for new samples, or the result of :func:`nirs4all.predict`.
        sample_ids: The names of these samples. They must not be calibration samples.
        unit_ids: The unit of each row, when the calibration has a ``unit``.
        groups: The columns of ``group_by``, when the calibration has some.

    Returns:
        The predictions, with ``interval(coverage)``. ``conformal_guarantee_status`` says if the coverage is still
        promised.
    """
    result = y_pred if isinstance(y_pred, PredictResult) else PredictResult(y_pred=np.asarray(y_pred, dtype=float))
    ids = _matching_sample_ids(sample_ids, _prediction_row_ids(result))
    if ids is None:
        raise ValueError("predict_calibrated needs sample_ids, the names of the new samples")
    applied = _apply(calibration, result.y_pred, ids, unit_ids=unit_ids, groups=groups)
    if applied["classes"]:
        raise ValueError("this calibration gives sets of classes: use nirs4all_core.apply_calibration")
    stored = _file_calibration(calibration) if isinstance(calibration, (str, Path)) else dict(calibration)
    return PredictResult(
        y_pred=result.y_pred, sample_ids=list(ids), sample_indices=result.sample_indices, model_name=result.model_name,
        preprocessing_steps=result.preprocessing_steps, intervals=_intervals(applied, np.shape(result.y_pred)),
        metadata={**result.metadata, "calibration": stored, "conformal_guarantee_status": guarantee_status(stored)})


def _file_calibration(path: str | Path) -> dict[str, Any]:
    from nirs4all.pipeline.dagml.host_container import open_n4a_source

    with open_n4a_source(Path(path)) as source:
        assert source.container is not None
        return cast(dict[str, Any], source.container.read_json("conformal/calibration.json"))


def guarantee_status(calibration: Mapping[str, Any]) -> dict[str, Any]:
    """What the intervals of a calibration still promise."""
    return {"status": calibration["guarantee"], "coverages": calibration["options"]["coverages"], "training_overlap": calibration["training_overlap"]}


def _apply(calibration: Any, y_pred: Any, sample_ids: Sequence[str], **columns: Any) -> dict[str, Any]:
    import nirs4all_core as core

    return cast(dict[str, Any], core.apply_calibration(calibration, y_pred, sample_ids, **columns))


def _intervals(applied: Mapping[str, Any], shape: tuple[int, ...]) -> dict[float, PredictionInterval]:
    """The limits of all targets at each coverage. A calibration for each target alone has one result for each."""
    limits: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for result in applied["results"]:
        empty = np.empty((shape[0], int(np.prod(shape[1:]))))
        lower, upper = limits.setdefault(result["coverage"], (empty, empty.copy()))
        for row, cells in enumerate(result["cells"]):
            for column, cell in zip(result["columns"], cells, strict=True):
                # A limit that is absent, or beyond the largest number, is infinite.
                limit = {side: cell.get(side) for side in ("lower", "upper")}
                lower[row, column] = -np.inf if limit["lower"] is None else limit["lower"]
                upper[row, column] = np.inf if limit["upper"] is None else limit["upper"]
    return {coverage: PredictionInterval(coverage, lower.reshape(shape), upper.reshape(shape)) for coverage, (lower, upper) in limits.items()}


def conformal_metrics(
    prediction: PredictResult, y_true: Any, *, sample_ids: Any = None, unit_ids: Any = None, groups: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Coverage and width of the intervals of :func:`predict_calibrated` against measured values.

    Args:
        prediction: The result of :func:`predict_calibrated`.
        y_true: The measured values, in the order of the predictions.
        sample_ids: The names of the measured samples. When given, they must match those of the predictions.
        unit_ids: The unit of each row, when the calibration has a ``unit``.
        groups: The columns of ``group_by``, when the calibration has some.

    Returns:
        One result for each coverage, and for each target when they were calibrated alone: ``coverage``, ``columns``,
        ``unit_coverage``, ``row_metrics`` and ``groups``. A width that is infinite is ``None``.
    """
    calibration = _calibration_of(prediction)
    ids = _matching_sample_ids(sample_ids, _prediction_row_ids(prediction))
    applied = _apply(calibration, prediction.y_pred, cast(Sequence[str], ids), y_true=y_true, unit_ids=unit_ids, groups=groups)
    return [{name: value for name, value in result.items() if name != "cells"} for result in applied["results"]]


def _calibration_of(prediction: PredictResult) -> dict[str, Any]:
    metadata = prediction.metadata or {}
    calibration = metadata.get("calibration") or (metadata.get("result_metadata") or {}).get("calibration")
    if calibration is None:
        raise ValueError("this prediction has no calibration: use the result of nirs4all.predict_calibrated")
    return cast(dict[str, Any], calibration)


def save_workspace_calibrated_result(
    workspace_path: str | Path,
    calibration: Mapping[str, Any],
    *,
    name: str = "",
    conformal_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    pipeline_id: str | None = None,
    chain_id: str | None = None,
    prediction_id: str | None = None,
) -> str:
    """Save a calibration in a workspace, and return its ID."""
    from nirs4all.workspace._results import append_result

    document = dict(calibration)
    return append_result(
        workspace_path, "conformal", conformal_id, {"fingerprint": tcv1_sha256(document), "calibration": document}, name=name, metadata=metadata,
        labels={"run_id": run_id, "pipeline_id": pipeline_id, "chain_id": chain_id, "prediction_id": prediction_id},
    )


def load_workspace_calibrated_result(workspace_path: str | Path, conformal_id: str) -> dict[str, Any]:
    """Read a calibration by its ID or fingerprint."""
    from nirs4all.workspace._results import read_result

    return read_result(workspace_path, "conformal", conformal_id)
