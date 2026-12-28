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
    mode: str = "clean_frozen",
    slice_by: str | Sequence[str] = (),
    calibration: Mapping[str, Any] | None = None,
    training: Any = None,
    training_ids: Sequence[str] | None = None,
    selector: Mapping[str, Any] | None = None,
    sources: Sequence[str] | None = None,
    operands: Mapping[str, Any] | None = None,
    random_state: int = 0,
) -> dict[str, Any]:
    """Measure a model on labelled rows, as they are and after each change of their spectra.

    Args:
        model: What :func:`nirs4all.predict` accepts, a fitted estimator, or the result of
            ``nirs4all_core.run_pipeline``.
        data: Rows that did not train the model: ``(X, y)``, a mapping with ``X``, ``y``,
            ``sample_ids``, ``groups`` and ``metadata``, or a dataset with ``selector``.
        selector: Conditions on ``partition``, ``sample`` or metadata, as in ``rows``.
        scenarios: Mappings such as ``{"kind": "spectral_noise", "severity": 0.1, "random_state": 1}``.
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
        operands: Inputs of a structural refit.
        random_state: Seed of changes without a seed of their own.

    Returns:
        The report: ``mode``, ``slice_by``, ``reference`` (unchanged spectra) and ``scenarios``, each
        with ``metrics``, ``conformal`` and ``slices``. See :func:`robustness_rows` for a table.
    """
    options = _calibration(calibration)
    rows, chosen, _ = rows_of_a_run(data, selector)
    datasets, selectors = [rows], [chosen]
    if options is not None and "dataset" in options:
        datasets.append(options["dataset"])
        selectors.append(options["selector"])
    with model_source(model) as source:
        if source is not None:
            again = None if training is None else rows_of_a_run(training)[0]
            return cast(dict[str, Any], core.pipeline_robustness(
                source, rows, scenarios, selector=chosen, host=PythonHost(), sources=sources, operands=operands, random_state=random_state, mode=mode, slice_by=slice_by, training=again, training_ids=training_ids, calibration=options))
    if training is not None or operands is not None or mode == "structural_refit":
        raise ValueError("structural_refit fits a recipe again: give the result of nirs4all_core.run_pipeline, not a model without its recipe")

    def case(scenario: Mapping[str, Any] | None) -> dict[str, Any]:
        count = 1 if scenario and mode == "clean_frozen" else len(datasets)
        given = prediction_rows(datasets[:count], selectors[:count], scenario, sources, random_state)
        change = None if scenario is None else {"random_state": random_state, **scenario}
        return {"scenario": change, "points": points(model, given[0]), "calibration": points(model, given[1]) if count == 2 else None}

    return cast(dict[str, Any], core.robustness_report(rows, case(None), [case(scenario) for scenario in scenarios],
                                                      mode=mode, slice_by=slice_by, training_ids=training_ids, calibration=options))


def _calibration(calibration: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if calibration is None:
        return None
    options = dict(calibration)
    if "calibrators" in options:
        return options
    if "data" not in options:
        raise ValueError("calibration needs `data`, the labelled rows to calibrate with, or a calibration of nirs4all.calibrate")
    rows, selector, repetition = rows_of_a_run(options.pop("data"), options.pop("selector", None))
    return {"dataset": rows, "selector": selector, "repetition": repetition, **options}


def robustness_report(
    data: Any, reference: dict[str, Any], scenarios: Sequence[dict[str, Any]], *, mode: str = "clean_frozen",
    selector: Mapping[str, Any] | None = None, slice_by: str | Sequence[str] = (),
    calibration: Mapping[str, Any] | None = None, training_ids: Sequence[str] | None = None,
    methods_library_path: str | Path | None = None, cli: str | Path | None = None,
) -> dict[str, Any]:
    """Score supplied predictions on the selected rows, as in :func:`robustness`.

    Give the reference and each scenario as a mapping with ``points`` containing
    ``sample_ids`` and ``values``. Each scenario also names its change in ``scenario``.
    """
    rows, chosen, _ = rows_of_a_run(data, selector)
    return core.robustness_report(rows, reference, scenarios, mode=mode, selector=chosen, slice_by=slice_by,
                                  calibration=_calibration(calibration), training_ids=training_ids,
                                  methods_library_path=methods_library_path, cli=cli)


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
