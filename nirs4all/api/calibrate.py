"""Prediction intervals from held-out rows. Core computes the calibration, the intervals and their coverage."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from nirs4all_core._conformal import _apply, _labels, calibrate_pipeline

from nirs4all._workspace.records import read_record, save_record
from nirs4all.hosts import PythonHost

from ._model_rows import external_model, model_source, points, prediction_columns, rows_of_a_run
from .core_run import methods_library
from .results import PredictionInterval, PredictResult, row_names

#: The profile of the calibrations in a workspace.
PROFILE = "nirs4all.python.conformal-result.v1"


def calibrate(
    model: Any,
    data: Any,
    *,
    coverages: float | Sequence[float] = (0.9,),
    unit: str | None = None,
    group_by: str | Sequence[str] = (),
    multi_target_policy: str = "marginal",
    small_sample_policy: str = "error",
    training_ids: Sequence[str] | None = None,
    training_unit_ids: Sequence[str] | None = None,
    selector: Mapping[str, Any] | None = None,
    archive: str | Path | None = None,
) -> dict[str, Any]:
    """Calibrate intervals or class sets on labelled rows that the model never saw.

    The intervals of new samples then hold the measured value with the requested frequency, when
    these samples come from the same population as the calibration rows. Use
    :func:`nirs4all.calibrate_predictions`, the function of Core, when the predictions are already known.

    Args:
        model: What :func:`nirs4all.predict` accepts, a fitted estimator, or the result of
            ``nirs4all.run``.
        data: The rows to calibrate with: ``(X, y)``, a mapping with ``X``, ``y``, ``sample_ids``,
            ``groups`` and ``metadata``, or a dataset with ``selector``. An estimator receives the names, the
            groups and the metadata, one mapping for each row, when its ``predict`` or ``predict_proba`` asks for them.
        selector: Conditions on ``partition``, ``sample`` or metadata, as in ``rows``.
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
        The calibration, for :func:`predict_calibrated` or ``nirs4all.apply_calibration`` with class probabilities.
        ``guarantee`` is ``"invalidated"`` when some of
        its samples trained or chose the model, and ``training_overlap`` says how this was checked.
    """
    dataset, chosen, repetition = rows_of_a_run(data, selector)
    options: dict[str, Any] = {
        "coverages": coverages, "unit": unit, "group_by": group_by, "multi_target_policy": multi_target_policy, "small_sample_policy": small_sample_policy,
        "training_ids": training_ids, "training_unit_ids": training_unit_ids, "repetition": repetition,
    }
    model = external_model(model)
    with model_source(model, load=archive is None) as source, warnings.catch_warnings(record=True) as caught:
        if source is None and archive is not None:
            raise ValueError("archive needs a .n4a file as model")
        predictor = source if source is not None else lambda rows: points(model, rows)
        warnings.simplefilter("always")
        calibration = calibrate_pipeline(predictor, dataset, selector=chosen, host=PythonHost(), methods_library_path=methods_library(), archive=archive, **options)
    for entry in caught:
        warnings.warn(entry.message, UserWarning, stacklevel=2)
    return cast(dict[str, Any], calibration)


def predict_calibrated(
    calibration: Mapping[str, Any] | str | Path, prediction: Any, sample_ids: Any = None, *, unit_ids: Any = None, groups: Mapping[str, Any] | None = None,
) -> PredictResult:
    """Prediction intervals of new samples.

    Args:
        calibration: What :func:`calibrate` returned, or a ``.n4a`` file that holds its calibration.
        prediction: Predictions of the calibrated model for new samples, or the result of :func:`nirs4all.predict`.
        sample_ids: The names of these samples. They must not be calibration samples. Rows that nobody named are compared
            with those of the calibration in the same dataset alone.
        unit_ids: The unit of each row, when the calibration has a ``unit``.
        groups: The columns of ``group_by``, when the calibration has some.

    Returns:
        The predictions, with ``interval(coverage)``. ``conformal_guarantee_status`` says if the coverage is still
        promised.
    """
    if isinstance(prediction, PredictResult):
        result = prediction
    else:
        labels = _labels(prediction)
        result = PredictResult(y_pred=np.asarray(prediction), metadata={
            "target_names": labels["prediction_names"], "counted_predictions": labels["counted_predictions"],
        })
    if result.y_pred.dtype.kind not in "iuf":
        raise ValueError(f"prediction intervals need predictions that are numbers, not {result.y_pred.dtype}")
    given = None if sample_ids is None else row_names(sample_ids, len(result))
    applied = _apply(calibration, result.y_pred, result.sample_ids, view="intervals", given_ids=given,
                     **prediction_columns(result),
                     row_identity=result.metadata.get("row_identity"), unit_ids=unit_ids, groups=groups)
    shape = result.y_pred.shape
    applied_width = int(np.prod(shape[1:]))
    limits: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for band in applied.pop("intervals"):
        coverage = band["coverage"]
        if coverage not in limits:
            limits[coverage] = (np.empty((len(result), applied_width)), np.empty((len(result), applied_width)))
        lower, upper = limits[coverage]
        lower[:, band["target"]] = band["lower"]
        upper[:, band["target"]] = band["upper"]
    intervals = {c: PredictionInterval(c, lo.reshape(shape), hi.reshape(shape)) for c, (lo, hi) in limits.items()}
    return PredictResult(y_pred=result.y_pred, sample_ids=applied.pop("sample_ids"), model_name=result.model_name, intervals=intervals,
                         metadata={**result.metadata, "calibration": json.loads(applied.pop("calibration_json")), **applied})


def conformal_metrics(prediction: PredictResult, y_true: Any, *, sample_ids: Any = None, unit_ids: Any = None, groups: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Coverage and width of the intervals of :func:`predict_calibrated` against measured values, with its units and groups.

    Args:
        prediction: The result of :func:`predict_calibrated`.
        y_true: The measured values. Named columns match by name. Arrays follow the prediction order.
        sample_ids: The names of the measured samples. When given, they must match those of the predictions.
        unit_ids: Units of the measured rows.
        groups: Grouping columns of the measured rows.

    Returns:
        One result for each coverage, and for each target when they were calibrated alone: ``coverage``, ``columns``,
        ``unit_coverage``, ``row_metrics`` and ``groups``. A width that is infinite is ``None``.
    """
    calibration = prediction.metadata.get("calibration")
    if calibration is None or prediction.sample_ids is None:
        raise ValueError("this prediction has no calibration or no sample_ids: use the result of nirs4all.predict_calibrated")
    given = None if sample_ids is None else row_names(sample_ids, len(prediction))
    applied = _apply(calibration, prediction.y_pred, prediction.sample_ids, view="metrics", given_ids=given, y_true=y_true,
                     **prediction_columns(prediction),
                     row_identity=prediction.metadata.get("row_identity"), calibration_columns=prediction.metadata["calibration_columns"],
                     unit_ids=unit_ids, groups=groups)
    return cast(list[dict[str, Any]], applied["results"])


def save_workspace_calibrated_result(
    workspace_path: str | Path, calibration: Mapping[str, Any], *, name: str = "", conformal_id: str | None = None, metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save a calibration in a workspace, and return its identifier. ``metadata`` can hold what you want to keep with it."""
    return save_record(workspace_path, "conformal", calibration, record_id=conformal_id, name=name, metadata=metadata)


def load_workspace_calibrated_result(workspace_path: str | Path, conformal_id: str) -> dict[str, Any]:
    """Read a calibration of a workspace by its identifier."""
    return read_record(workspace_path, "conformal", conformal_id)
