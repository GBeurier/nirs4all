"""Errors and intervals of a model on spectra that changed."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

from ._conformal import _column, _labels, _matrix, _on_dataset, _options
from ._models import Model
from ._native_pipeline import _invoke, _library, _record, _warned
from ._results import Results


def _audit(calibration: Any, slice_by: Any, training_ids: Any) -> dict[str, Any]:
    audit = {"slice_by": [slice_by] if isinstance(slice_by, str) else list(slice_by),
             "training_ids": _column(training_ids)}
    # A finished calibration can also name the dataset of its rows.
    if isinstance(calibration, dict) and "dataset" in calibration and "calibrators" not in calibration:
        options = dict(calibration)
        selector = options.pop("selector", None)
        data = _record(options.pop("dataset"))
        return audit | {"calibration": {"dataset": data, "selector": selector, "options": _options(**options)}}
    return audit if calibration is None else audit | {"calibrated": calibration}


def pipeline_robustness(model: Model | Results | str | Path | Callable[[dict[str, Any]], dict[str, Any]], data: Any, scenarios: Any, *,
                        mode: str = "clean_frozen", selector: dict[str, Any] | None = None, slice_by: Any = (),
                        calibration: dict[str, Any] | None = None, training: Any = None, sources: Any = None,
                        training_ids: Any = None, operands: Mapping[str, Any] | None = None, random_state: int = 0,
                        host: Any = None, methods_library_path: str | Path | None = None,
                        cli: str | Path | None = None) -> dict[str, Any]:
    """Errors of the model of a recipe run on a labelled dataset, as it is and after each scenario.

    A scenario is ``{"kind": ..., "severity": ..., "random_state": ...}``. The kinds are ``spectral_noise``
    (``severity`` times the standard deviation of each spectrum), ``spectral_offset`` (added),
    ``spectral_slope`` (from ``-severity / 2`` to ``severity / 2``), ``spectral_scale`` (times
    ``1 + severity``) and ``spectral_shift`` (in columns, toward the last one). ``prediction_noise`` (``severity``
    times the standard deviation of the predictions) and ``prediction_bias`` (added) change the predictions alone.
    A scenario can name another augmentation instead: ``{"operator": {"class": "n4m:augmentation...", "params": {...}}}``.

    ``calibration`` is ``{"dataset": ..., "coverages": ..., "unit": ...}`` with the options of
    ``calibrate_pipeline``, also ``selector``. In the mode ``clean_frozen`` it is made once, on unchanged spectra, and
    can also be a calibration that exists. ``matched_recalibration`` calibrates again on the
    changed spectra. ``structural_refit`` fits the recipe again on ``training`` after the change,
    then calibrates on changed spectra. ``slice_by`` names metadata columns whose values have
    their own results.
    """
    request = _audit(calibration, slice_by, training_ids) | {
        "mode": mode, "scenarios": _column(list(scenarios)), "sources": sources, "operands": operands, "random_state": random_state,
        "training": None if training is None else _record(training)}
    return _on_dataset(model, data, selector, host, cli, methods_library_path, command="robustness", **request)


def change_spectra(datasets: Any, scenario: dict[str, Any], *, sources: Any = None,
                   methods_library_path: str | Path | None = None,
                   cli: str | Path | None = None) -> list[Any]:
    """The ``datasets`` after one scenario of ``pipeline_robustness``.

    Give the datasets of one scenario together: each row then has its own draw.
    """
    from nirs4all_io import Dataset

    request = {"datasets": [_record(data) for data in datasets], "scenario": scenario, "sources": sources}
    with TemporaryDirectory(prefix="nirs4all-spectra-") as folder:
        made = _invoke(cli, "change_spectra", request, methods_library=_library(methods_library_path), output_data=Path(folder) / "datasets")
        return [Dataset.read(Path(path).read_bytes()) for path in made["datasets"]]


def robustness_report(data: Any, reference: dict[str, Any], scenarios: Any, *, mode: str = "clean_frozen",
                      selector: dict[str, Any] | None = None, slice_by: Any = (), calibration: dict[str, Any] | None = None,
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
        "dataset": _record(data), "selector": selector, "mode": mode,
        "reference": _points(reference), "scenarios": [_points(case) for case in scenarios]}
    return _warned(_invoke(cli, "robustness_report", request, methods_library=_library(methods_library_path)))


def robustness_rows(report: Mapping[str, Any]) -> pd.DataFrame:
    """One row for each scenario, slice, target and coverage of a robustness report."""
    import pandas as pd

    return pd.DataFrame(_invoke(None, "robustness_rows", report, format="json")["rows"])


def _points(case: dict[str, Any]) -> dict[str, Any]:
    columns = {name: case.get(name) for name in ("points", "calibration")}
    return {"scenario": case.get("scenario")} | {
        name: points and {**_labels(points["values"]), **{key: _matrix(cells) if key == "values" else _column(cells) for key, cells in points.items()}}
        for name, points in columns.items()}
