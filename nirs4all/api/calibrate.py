"""Prediction intervals from held-out rows. Core computes the calibration, the intervals and their coverage."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from nirs4all_core._conformal import _apply, calibrate_pipeline
from nirs4all_core._native import read_calibration
from nirs4all_core._native_pipeline import plain
from nirs4all_core._predictions import Predictions

from nirs4all._workspace.records import read_record, save_record
from nirs4all.hosts import PythonHost

from ._model_rows import predictor_of, rows_of_a_run
from .core_run import methods_library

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
    predictor = model if archive is not None and isinstance(model, (str, Path)) else predictor_of(model)
    if archive is not None and callable(predictor):
        raise ValueError("archive needs a .n4a file as model")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibration = calibrate_pipeline(predictor, dataset, selector=chosen, host=PythonHost(), methods_library_path=methods_library(), archive=archive, **options)
    for entry in caught:
        warnings.warn(entry.message, UserWarning, stacklevel=2)
    return cast(dict[str, Any], calibration)


def predict_calibrated(calibration: Mapping[str, Any] | str | Path, prediction: Predictions) -> Predictions:
    """Prediction intervals, or sets of classes, of new samples.

    Args:
        calibration: What :func:`calibrate` returned, or a ``.n4a`` file that holds its calibration.
        prediction: What :func:`nirs4all.predict` gave for new samples, or :func:`nirs4all.predictions` for another program. They must
            not be calibration samples. Rows that nobody named are compared with those of the calibration in the same dataset
            alone. Their ``metadata`` has the columns of ``unit`` and of ``group_by``, when the calibration has some.

    Returns:
        The predictions with ``intervals``, or with ``class_sets``. The column ``guarantee`` of the intervals says if the coverage is
        still promised.

    Example:
        >>> prediction = nirs4all.predict(model, {"X": X_new, "sample_ids": names})
        >>> nirs4all.predict_calibrated(calibration, prediction).intervals
    """
    if not isinstance(prediction, Predictions):
        raise TypeError("`predict_calibrated` reads the answer of `nirs4all.predict`. Give the values of another program with `nirs4all.predictions(values, sample_ids)`.")
    text = read_calibration(Path(calibration).resolve()) if isinstance(calibration, (str, Path)) else json.dumps(calibration, default=plain)
    made = prediction._calibrated(text)
    for warning in made.warnings:
        if warning not in prediction.warnings:
            warnings.warn(warning, UserWarning, stacklevel=2)
    return made


def conformal_metrics(prediction: Predictions, measured: Any = None) -> list[dict[str, Any]]:
    """Coverage and width of the intervals of :func:`predict_calibrated` against measured values, with its units and groups.

    Args:
        prediction: The answer of :func:`predict_calibrated`.
        measured: The measured values, as for ``Predictions.with_measured``. Without them, those that the predictions have.

    Returns:
        One result for each coverage, and for each target when they were calibrated alone: ``coverage``, ``columns``,
        ``unit_coverage``, ``row_metrics`` and ``groups``. A width that is infinite is ``None``.

    Example:
        >>> nirs4all.conformal_metrics(nirs4all.predict_calibrated(calibration, prediction), y_new)[0]["unit_coverage"]
    """
    made = prediction._calibration
    if made is None:
        raise ValueError("this prediction has no calibration: use the result of nirs4all.predict_calibrated")
    if measured is not None:
        prediction = prediction.with_measured(measured)
    calibration = json.loads(made)
    options, metadata = calibration["options"], prediction._starting("metadata")
    columns = {"group": prediction.group, **metadata}
    names, targets = prediction.sample_ids.tolist(), [target["name"] for target in prediction.targets]
    applied = _apply(
        calibration, prediction.predicted, names, view="metrics", y_true=prediction.measured, prediction_names=targets if len(targets) > 1 else [],
        unit_ids=None if options.get("unit_is_sample") or options.get("unit") is None else columns[options["unit"]],
        groups={name: columns[name] for name in options["group_by"]},
        # `predict_calibrated` compared these names with those of the calibration already.
        row_identity={"numbered_rows": sorted(set(names))},
    )
    return cast(list[dict[str, Any]], applied["results"])


def save_workspace_calibrated_result(
    workspace_path: str | Path, calibration: Mapping[str, Any], *, name: str = "", conformal_id: str | None = None, metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save a calibration in a workspace, and return its identifier. ``metadata`` can hold what you want to keep with it."""
    return save_record(workspace_path, "conformal", calibration, record_id=conformal_id, name=name, metadata=metadata)


def load_workspace_calibrated_result(workspace_path: str | Path, conformal_id: str) -> dict[str, Any]:
    """Read a calibration of a workspace by its identifier."""
    return read_record(workspace_path, "conformal", conformal_id)
