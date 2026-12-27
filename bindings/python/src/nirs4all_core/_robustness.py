"""Errors and intervals of a model on spectra that changed."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from ._conformal import CalibratedWorkflow, _column, _library, _on_dataset, _options, _uncertainty_input
from ._dataset import dataset
from ._native_pipeline import NativePipeline
from ._run_result import RunResult
from ._workflow import Workflow, _invoke


def robustness(model: Workflow | CalibratedWorkflow | str | Path, x: Any, y: Any, *,
               sample_ids: Any = None, source_id: str | None = None, scenarios: Any = None,
               methods_library_path: str | Path | None = None,
               cli: str | Path | None = None) -> dict[str, Any]:
    """Audit a schema-checked Dataset or positional X with explicit identities.

    Native diagnostics qualify positional schema/physical-identity limits.
    """
    archive = model.archive if isinstance(model, (Workflow, CalibratedWorkflow)) else Path(model)
    values = y.tolist() if hasattr(y, "tolist") else list(y)
    if values and not isinstance(values[0], (list, tuple)):
        values = [[value] for value in values]
    return _invoke(cli, "robustness", {
        **_uncertainty_input(x, sample_ids, source_id),
        "truth": values, "scenarios": list(scenarios) if scenarios is not None else [
            {"id": "observed", "kind": "observed", "severity": 0.0, "seed": 0},
            {"id": "gaussian", "kind": "spectral_noise", "severity": 0.01, "seed": 1},
        ]}, archive=Path(archive).resolve(), methods_library=_library(methods_library_path),
        run_id="run:robustness:" + uuid4().hex)


def _audit(calibration: Any, slice_by: Any, training_ids: Any) -> dict[str, Any]:
    audit = {"slice_by": [slice_by] if isinstance(slice_by, str) else list(slice_by),
             "training_ids": _column(training_ids)}
    if isinstance(calibration, dict) and "dataset" in calibration:
        options = dict(calibration)
        data, partition = dataset(options.pop("dataset")).to_dict(), options.pop("partition", None)
        return audit | {"calibration": {"dataset": data, "partition": partition, "options": _options(**options)}}
    return audit if calibration is None else audit | {"calibrated": calibration}


def pipeline_robustness(model: NativePipeline | RunResult | str | Path, data: Any, scenarios: Any, *,
                        mode: str = "clean_frozen", partition: str | None = None, slice_by: Any = (),
                        calibration: dict[str, Any] | None = None, training: Any = None, sources: Any = None,
                        training_ids: Any = None, operands: dict[str, Any] | None = None, same_names: bool = False,
                        host: Any = None, methods_library_path: str | Path | None = None,
                        cli: str | Path | None = None) -> dict[str, Any]:
    """Errors of the model of a recipe run on a labelled dataset, as it is and after each scenario.

    A scenario is ``{"kind": ..., "severity": ..., "seed": ...}``. The kinds are ``spectral_noise``
    (``severity`` times the standard deviation of each spectrum), ``spectral_offset`` (added),
    ``spectral_slope`` (from ``-severity / 2`` to ``severity / 2``), ``spectral_scale`` (times
    ``1 + severity``) and ``spectral_shift`` (in columns, toward the last one). A scenario can name another
    augmentation instead: ``{"operator": {"class": "n4m:augmentation...", "params": {...}}}``.

    ``calibration`` is ``{"dataset": ..., "coverages": ..., "unit": ...}`` with the options of
    ``calibrate_pipeline``. In the mode ``clean_frozen`` it is made once, on unchanged spectra, and
    can also be a calibration that exists. ``matched_recalibration`` calibrates again on the
    changed spectra. ``structural_refit`` fits the recipe again on ``training`` after the change,
    then calibrates on changed spectra. ``slice_by`` names metadata columns whose values have
    their own results. ``same_names`` is the one of ``calibrate_pipeline``, for all the datasets.
    """
    request = _audit(calibration, slice_by, training_ids) | {
        "mode": mode, "scenarios": _column(list(scenarios)), "sources": sources, "operands": operands, "same_names": same_names,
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
    return _invoke(cli, "robustness-predictions", request, methods_library=_library(methods_library_path))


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
