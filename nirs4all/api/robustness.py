"""Errors and prediction intervals of a model on changed spectra. Core computes the reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import nirs4all_core as core
import pandas as pd
from nirs4all_core.host import prediction_rows

from nirs4all.hosts import PythonHost
from nirs4all._workspace.records import read_record, save_record

from ._model_rows import model_source, points, rows_of_a_run

#: The profile of the reports in a workspace.
PROFILE = "nirs4all.python.robustness-result.v1"


def robustness(
    model: Any,
    data: Any,
    scenarios: Sequence[Mapping[str, Any]] = (),
    *,
    selector: Mapping[str, Any] | None = None,
    mode: str = "clean_frozen",
    slice_by: str | Sequence[str] = (),
    calibration: Mapping[str, Any] | None = None,
    training: Any = None,
    training_ids: Sequence[str] | None = None,
    sources: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Measure a model on labelled rows, as they are and after each change of their spectra.

    Args:
        model: What :func:`nirs4all.predict` accepts, a fitted estimator, or the result of
            ``nirs4all_core.run_pipeline``.
        data: Rows that did not train the model: ``(X, y)``, a mapping with ``X``, ``y``,
            ``sample_ids``, ``groups`` and ``metadata``, or a dataset with ``selector``.
            A public dataset record accepts ``partition`` and ``samples`` in the selector.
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
        sources: Names of the sources to change. The default is all of them.

    Returns:
        The report: ``mode``, ``slice_by``, ``reference`` (unchanged spectra) and ``scenarios``, each
        with ``metrics``, ``conformal`` and ``slices``. See :func:`robustness_rows` for a table.
    """
    options = dict(calibration) if calibration is not None else None
    cohort = options.pop("data") if options is not None and "data" in options else None
    if options is not None and cohort is None and "calibrators" not in options:
        raise ValueError("calibration needs `data`, the labelled rows to calibrate with, or a calibration of nirs4all.calibrate")
    rows, chosen, _ = rows_of_a_run(data, selector)
    datasets, partitions = [rows], [chosen]
    if options is not None and cohort is not None:
        held_out, kept, repetition = rows_of_a_run(cohort, options.pop("selector", None))
        options = {"repetition": repetition, "partition": kept, **options, "dataset": held_out}
        datasets.append(held_out)
        partitions.append(options["partition"])
    with model_source(model) as source:
        if source is not None:
            again = None if training is None else rows_of_a_run(training)[0]
            return cast(dict[str, Any], core.pipeline_robustness(
                source, rows, scenarios, partition=chosen, host=PythonHost(), sources=sources, mode=mode, slice_by=slice_by, training=again, training_ids=training_ids, calibration=options))
    if training is not None or mode == "structural_refit":
        raise ValueError("structural_refit fits a recipe again: give the result of nirs4all_core.run_pipeline, not a model without its recipe")

    def case(scenario: Mapping[str, Any] | None) -> dict[str, Any]:
        count = 1 if scenario and mode == "clean_frozen" else len(datasets)
        given = prediction_rows(datasets[:count], partitions[:count], scenario, sources)
        return {"scenario": scenario, "points": points(model, given[0]), "calibration": points(model, given[1]) if count == 2 else None}

    return cast(dict[str, Any], core.robustness_report(rows, case(None), [case(scenario) for scenario in scenarios],
                                                      mode=mode, slice_by=slice_by, training_ids=training_ids, calibration=options))


def robustness_rows(report: Mapping[str, Any]) -> pd.DataFrame:
    """One row for each scenario, slice, target and coverage of a report of :func:`robustness`.

    ``to_markdown``, ``to_html`` and ``to_parquet`` of the table write it to a file.
    """
    return pd.DataFrame(core.robustness_rows(report))


def save_workspace_robustness_report(
    workspace_path: str | Path, report: Mapping[str, Any], *, name: str = "", robustness_id: str | None = None, metadata: Mapping[str, Any] | None = None,
) -> str:
    """Save a report in a workspace, and return its identifier. ``metadata`` can hold what you want to keep with it."""
    return save_record(workspace_path, "robustness", report, record_id=robustness_id, name=name, metadata=metadata)


def load_workspace_robustness_report(workspace_path: str | Path, robustness_id: str) -> dict[str, Any]:
    """Read a report of a workspace by its identifier."""
    return read_record(workspace_path, "robustness", robustness_id)
