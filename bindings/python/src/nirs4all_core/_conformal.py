"""Portable calibration facades over the authenticated native archive cycle."""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from ._dataset import dataset
from ._native_pipeline import NativePipeline, _hosts, _invoke, _library, _warned
from ._run_result import RunResult


def _column(values: Any) -> Any:
    values = values.tolist() if hasattr(values, "tolist") else values
    if isinstance(values, (list, tuple, set, frozenset)):
        return [_column(value) for value in values]
    # JSON has no NaN: Core names the row of a null.
    return None if isinstance(values, float) and not math.isfinite(values) else values


def _matrix(values: Any) -> list[list[Any]] | None:
    rows = _column(values.to_numpy() if hasattr(values, "to_numpy") else values)
    return rows and [row if isinstance(row, list) else [row] for row in rows]


def _labels(values: Any, what: str = "prediction") -> dict[str, Any]:
    from nirs4all_io import column_names, counted_columns

    names, counted = column_names(values) or [], counted_columns(values)
    if what == "truth":
        return {"truth_names": names, "counted_truth": counted}
    return {"prediction_names": names, "counted_predictions": counted}


def _rows(y_pred: Any, sample_ids: Any, y_true: Any, row_identity: Any = None, **columns: Any) -> dict[str, Any]:
    groups = {name: _column(values) for name, values in (columns.pop("groups") or {}).items()}
    columns = {name: _column(values) for name, values in columns.items()}
    return {**_labels(y_pred), **_labels(y_true, "truth"), "predictions": _matrix(y_pred), "sample_ids": _column(sample_ids),
            "truth": _matrix(y_true), "groups": groups, **columns, **({"row_identity": row_identity} if row_identity else {})}


def calibrate_predictions(y_true: Any, y_pred: Any, sample_ids: Any, *, coverages: Any = (0.9,),
                          multi_target_policy: str = "marginal", small_sample_policy: str = "error",
                          unit: str | None = None, unit_ids: Any = None,
                          group_by: Any = (), groups: Any = None, classes: Any = (),
                          origin_ids: Any = None, augmented: Any = None, training_ids: Any = None,
                          training_unit_ids: Any = None, row_identity: dict[str, Any] | None = None, model: str | Path | None = None,
                          archive: str | Path | None = None, cli: str | Path | None = None) -> dict[str, Any]:
    """Calibrate intervals or class sets from the held-out predictions of any model.

    Rows of one ``sample_ids`` value are repeated scans and give one score. ``unit`` names a
    larger independent unit, such as ``"plot"``, that ``unit_ids`` holds. ``group_by`` names
    columns of ``groups`` whose values have their own radius. With ``classes``, ``y_pred``
    holds one probability per class. Named probability columns can supply the classes.
    ``training_ids`` are the samples of the model, which
    invalidate the guarantee when they are calibration rows too. ``row_identity`` is as in ``apply_calibration``. With ``model``, a ``.n4a``,
    the calibration is written with it to ``archive``.
    """
    options = _options(coverages, unit, group_by, multi_target_policy, small_sample_policy, training_unit_ids, training_ids)
    options["classes"] = _column(classes)
    rows = _rows(y_pred, sample_ids, y_true, unit_ids=unit_ids, groups=groups,
                 origin_ids=origin_ids, augmented=augmented, row_identity=row_identity)
    return _warned(_invoke(cli, "calibrate_predictions", {"rows": rows, "options": options}, archive=model, destination=archive))


def apply_calibration(calibration: dict[str, Any] | str | Path, y_pred: Any, sample_ids: Any, *, y_true: Any = None,
                      unit_ids: Any = None, groups: Any = None, origin_ids: Any = None,
                      row_identity: dict[str, Any] | None = None, given_ids: Any = None, cli: str | Path | None = None) -> dict[str, Any]:
    """Intervals or class sets of new predictions, and their coverage when ``y_true`` is known.

    ``calibration`` is the one of ``calibrate_predictions``, or the ``.n4a`` that holds it. ``row_identity`` is the
    member of this name in the answer that has the predictions: it tells rows without names from the calibration rows.
    ``given_ids`` are names supplied after the prediction.
    """
    return _apply(calibration, y_pred, sample_ids, y_true=y_true, unit_ids=unit_ids, groups=groups,
                  origin_ids=origin_ids, row_identity=row_identity, given_ids=given_ids, cli=cli)


def _apply(calibration: Any, y_pred: Any, sample_ids: Any, *, view: str = "cells", y_true: Any = None,
           unit_ids: Any = None, groups: Any = None, origin_ids: Any = None, row_identity: Any = None,
           given_ids: Any = None, calibration_columns: Any = None, prediction_names: Any = None, counted_predictions: bool = False, cli: Any = None) -> dict[str, Any]:
    rows = _rows(y_pred, [] if sample_ids is None else sample_ids, y_true, unit_ids=unit_ids, groups=groups, origin_ids=origin_ids, row_identity=row_identity)
    if prediction_names is not None:
        rows.update(prediction_names=list(prediction_names), counted_predictions=counted_predictions)
    request = {"view": view, "rows": rows, "given_ids": _column(given_ids), "calibration_columns": calibration_columns}
    archive = calibration if isinstance(calibration, (str, Path)) else None
    if archive is None:
        request["calibration"] = calibration
    return _warned(_invoke(cli, "apply_calibration", request, archive=archive))


def _on_dataset(model: Any, data: Any, selector: dict[str, Any] | None, host: Any, cli: Any, library: Any,
                archive: Any = None, command: str = "calibrate", **request: Any) -> dict[str, Any]:
    """The answer of a command that reads rows with a model, whose warnings are shown."""
    pipeline = model.pipeline if isinstance(model, RunResult) else model
    request |= {"dataset": dataset(data).to_dict(), "selector": selector}
    source = None
    if isinstance(pipeline, NativePipeline):
        if archive is not None:
            raise ValueError("export the model to a .n4a file, and give this file with `archive`")
        request["model"] = pipeline._record
        host, cli, library = host or pipeline._hosts, cli or pipeline._cli, library or pipeline._methods_library_path
    elif callable(pipeline):
        request["callback"] = 0
    else:
        source = Path(pipeline).resolve()
    answers = []
    run_id = f"run:{command}:" + uuid4().hex
    while True:
        answer = _invoke(cli, command, request, hosts=_hosts(host), archive=source, destination=archive,
                         methods_library=_library(library), run_id=run_id)
        if "predict" not in answer:
            break
        answers.extend(pipeline(batch) for batch in answer["predict"])
        request["callback"] = answer.get("next", answers)
    for message in answer.get("warnings") or []:
        warnings.warn(message, UserWarning, stacklevel=3)
    return answer


def _options(coverages: Any = (0.9,), unit: str | None = None, group_by: Any = (), multi_target_policy: str = "marginal",
             small_sample_policy: str = "error", training_unit_ids: Any = None, training_ids: Any = None) -> dict[str, Any]:
    return {"coverages": [coverages] if isinstance(coverages, (int, float)) else _column(coverages),
            "multi_target_policy": multi_target_policy, "small_sample_policy": small_sample_policy,
            "unit": unit, "group_by": [group_by] if isinstance(group_by, str) else list(group_by),
            "training_unit_ids": _column(training_unit_ids), "training_ids": _column(training_ids)}


def calibrate_pipeline(model: NativePipeline | RunResult | str | Path | Callable[[dict[str, Any]], dict[str, Any]], data: Any, *, coverages: Any = (0.9,),
                       multi_target_policy: str = "marginal", small_sample_policy: str = "error",
                       unit: str | None = None, group_by: Any = (), selector: dict[str, Any] | None = None,
                       training_ids: Any = None, training_unit_ids: Any = None, archive: str | Path | None = None,
                       repetition: str | None = None,
                       host: Any = None, methods_library_path: str | Path | None = None,
                       cli: str | Path | None = None) -> dict[str, Any]:
    """Calibrate the model of a recipe run on a labelled dataset that it never saw.

    ``unit`` and ``group_by`` name metadata columns, with the meaning of
    ``calibrate_predictions``. Use ``selector`` as in ``rows``. The samples that fitted or selected the model invalidate the guarantee when
    they are calibration rows too. When ``model`` is a ``.n4a`` file, ``archive`` names the
    new file that holds the model and its calibration.

    Rows without names have numbers, which Core compares with those of the training rows when ``data``
    is the whole dataset of the run: choose its rows with ``selector``. ``training_ids`` are more
    samples that the model has seen.
    ``repetition`` is the metadata column that names the sample of repeated scans, the default ``unit``.
    """
    options = _options(coverages, unit, group_by, multi_target_policy, small_sample_policy, training_unit_ids, training_ids)
    return _on_dataset(model, data, selector, host, cli, methods_library_path, archive, options=options, repetition=repetition)


def predict_intervals(model: NativePipeline | RunResult | str | Path, data: Any, calibration: dict[str, Any] | None = None, *,
                      selector: dict[str, Any] | None = None, host: Any = None, methods_library_path: str | Path | None = None,
                      cli: str | Path | None = None) -> dict[str, Any]:
    """Intervals or class sets of a dataset, and their coverage when it has targets.

    ``calibration`` is the one of ``calibrate_pipeline``. A ``.n4a`` file that holds its
    calibration does not need it.
    """
    request = {} if calibration is None else {"calibration": calibration}
    return _on_dataset(model, data, selector, host, cli, methods_library_path, **request)
