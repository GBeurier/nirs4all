"""Errors and prediction intervals of a model on changed spectra. Core computes the reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import nirs4all_core as core
import numpy as np
import pandas as pd

from nirs4all.hosts import PythonHost
from nirs4all.workspace.records import read_record, save_record

from ._model_rows import core_run_of, labelled_rows, predictor, rows_of_a_run
from .results import PredictResult

#: The profile of the reports in a workspace.
PROFILE = "nirs4all.python.robustness-result.v1"


def robustness(
    model: Any,
    data: Any,
    *,
    selector: Mapping[str, Any] | None = None,
    scenarios: Sequence[Mapping[str, Any]] = (),
    mode: str = "clean_frozen",
    slice_by: str | Sequence[str] = (),
    calibration: Mapping[str, Any] | None = None,
    training: Any = None,
    training_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Measure a model on labelled rows, as they are and after each change of their spectra.

    Args:
        model: What :func:`nirs4all.predict` accepts, a fitted estimator, or the result of
            ``nirs4all_core.run_pipeline``.
        data: Rows that did not train the model: ``(X, y)``, a mapping with ``X``, ``y``,
            ``sample_ids`` and ``metadata``, or a dataset with ``selector``. A result of Core
            also accepts a public dataset record, with ``partition`` and ``samples`` in the selector.
        scenarios: Mappings such as ``{"kind": "spectral_noise", "severity": 0.1, "seed": 1}``.
            The kinds are ``spectral_noise`` (``severity`` times the standard deviation of each
            spectrum), ``spectral_offset`` (added), ``spectral_slope`` (from ``-severity / 2`` to
            ``severity / 2``), ``spectral_scale`` (times ``1 + severity``) and ``spectral_shift`` (in
            columns). ``{"operator": {"class": "n4m:augmentation...", "params": {...}}}`` names any
            other augmentation of Methods.
        mode: ``"clean_frozen"`` keeps the model and its calibration.
            ``"matched_recalibration"`` calibrates again on changed spectra.
            ``"structural_refit"`` fits the recipe again on ``training`` after the change, and
            needs a result of Core.
        slice_by: Metadata columns whose values have their own results.
        calibration: A mapping with ``data``, labelled like ``data``, and the options
            ``coverages``, ``unit``, ``group_by``, ``multi_target_policy`` and
            ``small_sample_policy`` of ``nirs4all_core.calibrate_predictions``. With
            ``"clean_frozen"``, also what :func:`nirs4all.calibrate` returned.
        training: Labelled rows to fit again.
        training_ids: Samples of the model, when it does not record them.

    Returns:
        The report: ``mode``, ``slice_by``, ``reference`` (unchanged spectra) and ``scenarios``, each
        with ``metrics``, ``conformal`` and ``slices``. See :func:`robustness_rows` for a table.
    """
    options = dict(calibration) if calibration is not None else None
    cohort = options.pop("data") if options is not None and "data" in options else None
    if options is not None and cohort is None and "calibrators" not in options:
        raise ValueError("calibration needs `data`, the labelled rows to calibrate with, or a calibration of nirs4all.calibrate")
    if (run := core_run_of(model)) is not None:
        (rows, chosen, _), again = rows_of_a_run(data, selector), None if training is None else rows_of_a_run(training)[0]
        if cohort is not None:
            held_out, kept, repetition = rows_of_a_run(cohort)
            options = {"repetition": repetition, **cast(dict[str, Any], options), "dataset": held_out, "partition": kept}
        return cast(dict[str, Any], core.pipeline_robustness(
            run, rows, scenarios, partition=chosen, host=PythonHost(), mode=mode, slice_by=slice_by, training=again, training_ids=training_ids, calibration=options))
    if training is not None or mode == "structural_refit":
        raise ValueError("structural_refit fits a recipe again: give the result of nirs4all_core.run_pipeline, not a model without its recipe")
    ask = predictor(model)
    cohorts = [labelled_rows(data, selector)] + ([] if cohort is None else [labelled_rows(cohort, unnamed="calibration")])
    unchanged = [ask(rows, rows.X) for rows in cohorts]
    for rows, result in zip(cohorts, unchanged, strict=True):
        rows.learn_task(result)
    records = [rows.record() for rows in cohorts]
    if cohort is not None:
        cast(dict[str, Any], options)["repetition"] = cohorts[1].unit

    def changed(scenario: Mapping[str, Any]) -> dict[str, Any]:
        spectra = [_spectra(record) for record in core.change_spectra(records, dict(scenario))]
        return case(scenario, [ask(rows, X) for rows, X in zip(cohorts, spectra, strict=True)])

    def case(scenario: Mapping[str, Any] | None, results: list[PredictResult]) -> dict[str, Any]:
        points = [_points(result, record) for result, record in zip(results, records, strict=True)]
        return {"scenario": scenario, "points": points[0], "calibration": points[1] if cohort is not None else None}

    return cast(dict[str, Any], core.robustness_report(
        records[0], case(None, unchanged), [changed(scenario) for scenario in scenarios],
        mode=mode, slice_by=slice_by, training_ids=None if training_ids is None else sorted(training_ids),
        calibration=options if cohort is None else {**cast(dict[str, Any], options), "dataset": records[1]}))


def _spectra(record: Mapping[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(source["array"]["values"], dtype=float) for source in record["dataset"]["sources"]], axis=1)


def _points(result: PredictResult, record: Mapping[str, Any]) -> dict[str, Any]:
    points: dict[str, Any] = {"sample_ids": record["dataset"]["sample_ids"]}
    y_pred = np.asarray(result.y_pred)
    if len(y_pred) != len(points["sample_ids"]):
        raise ValueError(f"the model gives {len(y_pred)} predictions for {len(points['sample_ids'])} rows")
    if result.sample_ids not in (None, points["sample_ids"], record["origin_ids"]):
        raise ValueError("the model gives its predictions in another order than the rows: their sample_ids differ")
    if result.y_proba is None and result.class_names is None:
        return points | {"values": y_pred.reshape(len(points["sample_ids"]), -1)}
    points["labels"] = y_pred.reshape(-1)
    if result.y_proba is None:
        return points | {"values": [[] for _ in points["sample_ids"]]}
    return points | {"values": result.y_proba, "classes": result.class_names}


def robustness_rows(report: Mapping[str, Any]) -> pd.DataFrame:
    """One row for each scenario, slice, target and coverage of a report of :func:`robustness`.

    ``to_markdown``, ``to_html`` and ``to_parquet`` of the table write it to a file.
    """
    return pd.DataFrame(core.robustness_rows(report))


def save_workspace_robustness_report(
    workspace_path: str | Path, report: Mapping[str, Any], *, name: str = "", robustness_id: str | None = None, metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save a report in a workspace, and return its identifier. ``metadata`` can hold what you want to keep with it."""
    return save_record(workspace_path, PROFILE, report, record_id=robustness_id, name=name, metadata=metadata)


def load_workspace_robustness_report(workspace_path: str | Path, robustness_id: str) -> dict[str, Any]:
    """Read a report of a workspace by its identifier."""
    return read_record(workspace_path, PROFILE, robustness_id)
