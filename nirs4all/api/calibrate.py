"""Prediction intervals from held-out rows. Core computes the calibration, the intervals and their coverage."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import nirs4all_core as core
import numpy as np

from nirs4all.hosts import PythonHost
from nirs4all.workspace.records import read_record, save_record

from ._model_rows import core_run_of, labelled_rows, metadata_column, names, predictor, rows_of_a_run
from .predict import predict
from .results import PredictionInterval, PredictResult, row_names

#: The profile of the calibrations in a workspace.
PROFILE = "nirs4all.python.conformal-result.v1"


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
    archive: str | Path | None = None,
) -> dict[str, Any]:
    """Calibrate the prediction intervals of a model on labelled rows that it never saw.

    The intervals of new samples then hold the measured value with the requested frequency, when
    these samples come from the same population as the calibration rows. Use
    :func:`nirs4all.calibrate_predictions`, the function of Core, when the predictions are already known.

    Args:
        model: What :func:`nirs4all.predict` accepts, a fitted estimator, or the result of
            ``nirs4all_core.run_pipeline``.
        data: The rows to calibrate with: ``(X, y)``, a mapping with ``X``, ``y``, ``sample_ids``,
            ``groups`` and ``metadata``, or a dataset with ``selector``. An estimator receives the names, the
            groups and the metadata, one mapping for each row, when its ``predict`` has an argument for them. A result of Core also accepts a public
            dataset record, with ``partition`` and ``samples`` in the selector.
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
        archive: A new ``.n4a`` file for the model and its calibration, when ``model`` is a ``.n4a`` file.

    Returns:
        The calibration, for :func:`predict_calibrated`. ``guarantee`` is ``"invalidated"`` when some of
        its samples trained or chose the model, and ``training_overlap`` says how this was checked.
    """
    if (run := core_run_of(model)) is not None:
        dataset, chosen, repetition = rows_of_a_run(data, selector)
        return _calibrated(
            core.calibrate_pipeline, run if archive is None else model, dataset, partition=chosen, host=PythonHost(), coverages=coverages, unit=unit,
            group_by=names(group_by), multi_target_policy=multi_target_policy, small_sample_policy=small_sample_policy,
            training_ids=None if training_ids is None else sorted(training_ids), training_unit_ids=training_unit_ids, archive=archive, repetition=repetition)
    rows = labelled_rows(data, selector)
    points = predictor(model)(rows, rows.X)
    if points.y_proba is not None or points.class_names is not None or np.asarray(points.y_pred).dtype.kind not in "iuf":
        raise ValueError("prediction intervals need a regression. For the sets of classes of a classifier, give its probabilities and "
                         "`classes` to nirs4all.calibrate_predictions")
    rows.learn_task(points)
    unit = unit if unit is not None else rows.unit
    # The numbers of rows without names belong to the whole dataset, which a model of Core identifies.
    known = rows.spectro is not None and "row_identity" in points.metadata
    identity = predict(model, data).metadata["row_identity"] if known else None
    return _calibrated(
        core.calibrate_predictions, rows.y, points.y_pred, rows.sample_ids, coverages=coverages, multi_target_policy=multi_target_policy,
        small_sample_policy=small_sample_policy, unit=unit, unit_ids=None if unit is None else metadata_column(rows, unit),
        group_by=names(group_by), groups={name: metadata_column(rows, name) for name in names(group_by)},
        training_ids=None if training_ids is None else sorted(training_ids), training_unit_ids=training_unit_ids, row_identity=identity,
        model=None if archive is None else model, archive=archive)


def _calibrated(function: Any, *args: Any, **options: Any) -> dict[str, Any]:
    """Call Core, and show its warnings at the line that called :func:`calibrate`."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibration = cast(dict[str, Any], function(*args, **options))
    for entry in caught:
        warnings.warn(entry.message, UserWarning, stacklevel=3)
    return calibration


def predict_calibrated(
    calibration: Mapping[str, Any] | str | Path, y_pred: Any, sample_ids: Any = None, *, unit_ids: Any = None, groups: Mapping[str, Any] | None = None,
) -> PredictResult:
    """Prediction intervals of new samples.

    Args:
        calibration: What :func:`calibrate` returned, or a ``.n4a`` file that holds its calibration.
        y_pred: Predictions of the calibrated model for new samples, or the result of :func:`nirs4all.predict`.
        sample_ids: The names of these samples. They must not be calibration samples. Rows that nobody named are compared
            with those of the calibration in the same dataset alone.
        unit_ids: The unit of each row, when the calibration has a ``unit``.
        groups: The columns of ``group_by``, when the calibration has some.

    Returns:
        The predictions, with ``interval(coverage)``. ``conformal_guarantee_status`` says if the coverage is still
        promised.
    """
    result = y_pred if isinstance(y_pred, PredictResult) else PredictResult(y_pred=np.asarray(y_pred))
    if result.y_pred.dtype.kind not in "iuf":
        raise ValueError(f"prediction intervals need predictions that are numbers, not {result.y_pred.dtype}")
    ids = _names_of(result, sample_ids)
    if ids is None:
        raise ValueError("predict_calibrated needs sample_ids, the names of the new samples")
    applied = _apply(calibration, result, ids, unit_ids=unit_ids, groups=groups)
    if applied["classes"]:
        raise ValueError("this calibration gives sets of classes: use nirs4all_core.apply_calibration")
    columns = {"unit_ids": None if unit_ids is None else np.asarray(unit_ids).tolist(), "groups": {name: np.asarray(cells).tolist() for name, cells in (groups or {}).items()}}
    stored = _file_calibration(calibration) if isinstance(calibration, (str, Path)) else dict(calibration)
    return PredictResult(
        y_pred=result.y_pred, sample_ids=ids, model_name=result.model_name, intervals=_intervals(applied, np.shape(result.y_pred)),
        metadata={**result.metadata, "calibration": stored, "calibration_columns": columns,
                  "conformal_guarantee_status": guarantee_status(stored)})


def _names_of(prediction: PredictResult, given: Any) -> list[str] | None:
    """The names of the predicted rows. Those that the user gives again must be the same."""
    if given is None:
        return prediction.sample_ids
    ids = row_names(given, len(prediction))
    if prediction.sample_ids not in (None, ids):
        raise ValueError("sample_ids must match the names of the predictions, in their order")
    return ids


def _file_calibration(path: str | Path) -> dict[str, Any]:
    with core.open_n4a_file(path) as file:
        return cast(dict[str, Any], json.loads(file.member("conformal/calibration.json")))


def guarantee_status(calibration: Mapping[str, Any]) -> dict[str, Any]:
    """What the intervals of a calibration still promise."""
    return {"status": calibration["guarantee"], "coverages": calibration["options"]["coverages"], "training_overlap": calibration["training_overlap"]}


def _apply(calibration: Any, prediction: PredictResult, sample_ids: Sequence[str], **columns: Any) -> dict[str, Any]:
    return cast(dict[str, Any], core.apply_calibration(calibration, prediction.y_pred, sample_ids, row_identity=prediction.metadata.get("row_identity"), **columns))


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


def conformal_metrics(prediction: PredictResult, y_true: Any, *, sample_ids: Any = None) -> list[dict[str, Any]]:
    """Coverage and width of the intervals of :func:`predict_calibrated` against measured values, with its units and groups.

    Args:
        prediction: The result of :func:`predict_calibrated`.
        y_true: The measured values, in the order of the predictions.
        sample_ids: The names of the measured samples. When given, they must match those of the predictions.

    Returns:
        One result for each coverage, and for each target when they were calibrated alone: ``coverage``, ``columns``,
        ``unit_coverage``, ``row_metrics`` and ``groups``. A width that is infinite is ``None``.
    """
    calibration = prediction.metadata.get("calibration")
    if calibration is None or prediction.sample_ids is None:
        raise ValueError("this prediction has no calibration or no sample_ids: use the result of nirs4all.predict_calibrated")
    columns = prediction.metadata["calibration_columns"]
    applied = _apply(calibration, prediction, _names_of(prediction, sample_ids) or [], y_true=y_true, **columns)
    return [{name: value for name, value in result.items() if name != "cells"} for result in applied["results"]]


def save_workspace_calibrated_result(
    workspace_path: str | Path, calibration: Mapping[str, Any], *, name: str = "", conformal_id: str | None = None, metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save a calibration in a workspace, and return its identifier. ``metadata`` can hold what you want to keep with it."""
    return save_record(workspace_path, PROFILE, calibration, record_id=conformal_id, name=name, metadata=metadata)


def load_workspace_calibrated_result(workspace_path: str | Path, conformal_id: str) -> dict[str, Any]:
    """Read a calibration of a workspace by its identifier."""
    return read_record(workspace_path, PROFILE, conformal_id)
