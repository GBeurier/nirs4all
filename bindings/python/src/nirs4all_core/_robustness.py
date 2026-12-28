"""Errors and intervals of a model on spectra that changed."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ._conformal import _column, _on_dataset, _options
from ._dataset import dataset
from ._native_pipeline import NativePipeline, _invoke, _library, _warned
from ._run_result import RunResult


def _audit(calibration: Any, slice_by: Any, training_ids: Any) -> dict[str, Any]:
    audit = {"slice_by": [slice_by] if isinstance(slice_by, str) else list(slice_by),
             "training_ids": _column(training_ids)}
    if isinstance(calibration, dict) and "dataset" in calibration:
        options = dict(calibration)
        beside = {name: options.pop(name, None) for name in ("partition", "repetition")}
        data = dataset(options.pop("dataset")).to_dict()
        return audit | {"calibration": {"dataset": data, **beside, "options": _options(**options)}}
    return audit if calibration is None else audit | {"calibrated": calibration}


def pipeline_robustness(model: NativePipeline | RunResult | str | Path, data: Any, scenarios: Any, *,
                        mode: str = "clean_frozen", partition: str | dict[str, Any] | None = None, slice_by: Any = (),
                        calibration: dict[str, Any] | None = None, training: Any = None, sources: Any = None,
                        training_ids: Any = None, operands: dict[str, Any] | None = None,
                        host: Any = None, methods_library_path: str | Path | None = None,
                        cli: str | Path | None = None) -> dict[str, Any]:
    """Errors of the model of a recipe run on a labelled dataset, as it is and after each scenario.

    A scenario is ``{"kind": ..., "severity": ..., "seed": ...}``. The kinds are ``spectral_noise``
    (``severity`` times the standard deviation of each spectrum), ``spectral_offset`` (added),
    ``spectral_slope`` (from ``-severity / 2`` to ``severity / 2``), ``spectral_scale`` (times
    ``1 + severity``) and ``spectral_shift`` (in columns, toward the last one). A scenario can name another
    augmentation instead: ``{"operator": {"class": "n4m:augmentation...", "params": {...}}}``.

    ``calibration`` is ``{"dataset": ..., "coverages": ..., "unit": ...}`` with the options of
    ``calibrate_pipeline``, also ``partition`` and ``repetition``. In the mode ``clean_frozen`` it is made once, on unchanged spectra, and
    can also be a calibration that exists. ``matched_recalibration`` calibrates again on the
    changed spectra. ``structural_refit`` fits the recipe again on ``training`` after the change,
    then calibrates on changed spectra. ``slice_by`` names metadata columns whose values have
    their own results.
    """
    request = _audit(calibration, slice_by, training_ids) | {
        "mode": mode, "scenarios": _column(list(scenarios)), "sources": sources, "operands": operands,
        "training": None if training is None else dataset(training).to_dict()}
    return _on_dataset(model, data, partition, host, cli, methods_library_path, command="robustness-pipeline", **request)


def change_spectra(datasets: Any, scenario: dict[str, Any], *, sources: Any = None,
                   methods_library_path: str | Path | None = None,
                   cli: str | Path | None = None) -> list[dict[str, Any]]:
    """The records of ``datasets`` after one scenario of ``pipeline_robustness``.

    Give the datasets of one scenario together: each row then has its own draw.
    """
    request = {"datasets": [dataset(data).to_dict() for data in datasets], "scenario": scenario, "sources": sources}
    return _invoke(cli, "robustness-datasets", request, methods_library=_library(methods_library_path))["datasets"]


def robustness_report(data: Any, reference: dict[str, Any], scenarios: Any, *, mode: str = "clean_frozen",
                      partition: str | None = None, slice_by: Any = (), calibration: dict[str, Any] | None = None,
                      training_ids: Any = None, methods_library_path: str | Path | None = None,
                      cli: str | Path | None = None) -> dict[str, Any]:
    """The report of ``pipeline_robustness`` from the predictions of a model outside a recipe.

    ``reference`` and each of ``scenarios`` are ``{"scenario": ..., "points": {"sample_ids": ...,
    "values": ...}, "calibration": ...}``, where ``calibration`` holds the points of the
    calibration rows. A classifier gives one probability per class, and ``classes`` in its points.
    Predict the datasets of ``change_spectra``. ``training_ids`` are the samples of the model: without
    them, ``trained_samples`` is None and ``training_overlap`` is ``"not checked"``.
    """
    request = _audit(calibration, slice_by, training_ids) | {
        "dataset": dataset(data).to_dict(), "partition": partition, "mode": mode,
        "reference": _points(reference), "scenarios": [_points(case) for case in scenarios]}
    return _warned(_invoke(cli, "robustness-predictions", request, methods_library=_library(methods_library_path)))


def robustness_rows(report: Any, *, cli: str | Path | None = None) -> list[dict[str, Any]]:
    """One row for each scenario, slice, target and coverage of a robustness report.

    ``run_command(["robustness-report", "--input", "report.json", "--format", "html"])`` gives the
    same rows as a page.
    """
    return _invoke(cli, "robustness-report", report, format="json")["rows"]


def _points(case: dict[str, Any]) -> dict[str, Any]:
    columns = {name: case.get(name) for name in ("points", "calibration")}
    return {"scenario": case.get("scenario")} | {
        name: points and {key: _column(cells) for key, cells in points.items()} for name, points in columns.items()}
