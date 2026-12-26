"""Errors and prediction intervals of a model on changed spectra. Core computes the reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from nirs4all.api._model_rows import LabelledRows, comparable, core_run_of, labelled_rows, named_rows, names, predictor, training_samples, training_units
from nirs4all.api.result import PredictResult, _prediction_row_ids, load_workspace_predict_result
from nirs4all.hosts import PythonHost
from nirs4all.pipeline.dagml.training_contracts import tcv1_sha256

if TYPE_CHECKING:
    import pandas as pd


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
    workspace_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure a model on labelled rows, as they are and after each change of their spectra.

    Args:
        model: What :func:`nirs4all.predict` accepts, a fitted estimator, or the result of
            ``nirs4all_core.run_pipeline``.
        data: Rows that did not train the model: ``(X, y)``, a mapping with ``X``, ``y``,
            ``sample_ids`` and ``metadata``, or a dataset with ``selector``. A result of Core
            also accepts a public dataset record.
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
        workspace_path: The workspace of a chain that ``model`` names.

    Returns:
        The report: ``mode``, ``slice_by``, ``reference`` (unchanged spectra) and ``scenarios``, each
        with ``metrics``, ``conformal`` and ``slices``. See :func:`robustness_rows` for a table.
    """
    import nirs4all_core as core

    options = dict(calibration) if calibration is not None else None
    cohort = options.pop("data") if options is not None and "data" in options else None
    if options is not None and cohort is None and "calibrators" not in options:
        raise ValueError("calibration needs `data`, the labelled rows to calibrate with, or a calibration of nirs4all.calibrate")
    if (run := core_run_of(model)) is not None:
        rows, held_out, again = [None if part is None else named_rows(run, part, chosen) for part, chosen in ((data, selector), (cohort, None), (training, None))]
        if all(part is None or known is not None for part, known in ((data, rows), (cohort, held_out), (training, again))):
            if isinstance(held_out, LabelledRows):
                chosen_options = cast(dict[str, Any], options)
                _default_unit(chosen_options, held_out)
                chosen_options.setdefault("training_unit_ids", training_units(held_out, held_out.trained, chosen_options.get("unit")))
            given = [part.record() if isinstance(part, LabelledRows) else part for part in (rows, held_out, again)]
            return cast(dict[str, Any], core.pipeline_robustness(
                run, given[0], scenarios, host=PythonHost(), mode=mode, slice_by=slice_by, training=given[2], training_ids=training_ids,
                calibration=options if cohort is None else {**cast(dict[str, Any], options), "dataset": given[1]}))
        if mode == "structural_refit":
            raise ValueError("structural_refit compares the samples of its rows: name them, with sample_ids or dataset.set_identity_columns(sample_id=...), here and in the run")
    if training is not None or mode == "structural_refit":
        raise ValueError("structural_refit fits a recipe again: give the result of nirs4all_core.run_pipeline, not a model without its recipe")
    ask = predictor(model, workspace_path)
    cohorts = [labelled_rows(data, selector)] + ([] if cohort is None else [labelled_rows(cohort, unnamed="calibration")])
    if run is not None:  # A scenario changes the columns in the order of the model.
        for rows in cohorts:
            rows.take_bands_of(run)
    unchanged = [ask(rows, rows.X) for rows in cohorts]
    for rows, result in zip(cohorts, unchanged, strict=True):
        if result.y_proba is None and result.class_names is None:
            rows.read_numbers()
    records = [rows.record() for rows in cohorts]
    if cohort is not None:
        _default_unit(cast(dict[str, Any], options), cohorts[1])

    def changed(scenario: Mapping[str, Any]) -> dict[str, Any]:
        spectra = [_spectra(record) for record in core.change_spectra(records, dict(scenario))]
        return case(scenario, [ask(rows, X) for rows, X in zip(cohorts, spectra, strict=True)])

    def case(scenario: Mapping[str, Any] | None, results: list[PredictResult]) -> dict[str, Any]:
        points = [_points(result, record) for result, record in zip(results, records, strict=True)]
        return {"scenario": scenario, "points": points[0], "calibration": points[1] if cohort is not None else None}

    trained = model.training if isinstance(model, _WorkspaceModel) else training_samples(model, workspace_path)
    known = training_ids if training_ids is not None else comparable(trained, *cohorts)
    return cast(dict[str, Any], core.robustness_report(
        records[0], case(None, unchanged), [changed(scenario) for scenario in scenarios],
        mode=mode, slice_by=slice_by, training_ids=None if known is None else sorted(known),
        calibration=options if cohort is None else {**cast(dict[str, Any], options), "dataset": records[1]}))


def _default_unit(options: dict[str, Any], rows: LabelledRows) -> None:
    if options.get("unit") is None and rows.unit is not None:
        options["unit"] = rows.unit


def _spectra(record: Mapping[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(source["array"]["values"], dtype=float) for source in record["dataset"]["sources"]], axis=1)


def _points(result: PredictResult, record: Mapping[str, Any]) -> dict[str, Any]:
    points: dict[str, Any] = {"sample_ids": record["dataset"]["sample_ids"]}
    y_pred = np.asarray(result.y_pred)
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
    import pandas as pd

    rows = []
    for case in (report["reference"], *report["scenarios"]):
        scenario = (case.get("scenario") or {"id": "unchanged"})["id"]
        for part in (case, *case["slices"]):
            levels = (part.get("conformal") or {}).get("results") or [None]
            for index, target in enumerate(part["metrics"]):
                for level in levels:
                    if level is not None and len(level["columns"]) == 1 and len(part["metrics"]) > 1 and level["columns"] != [index]:
                        continue
                    conformal = {} if level is None else {
                        "coverage": level["coverage"], "observed_coverage": level["unit_coverage"],
                        "mean_width": (level.get("row_metrics") or {}).get("mean_width"), "guarantee": part["conformal"]["guarantee"]}
                    rows.append({"scenario": scenario, **part.get("slice", {}), "target": target["target"],
                                 "n_samples": target["n_samples"], **target["metrics"], **conformal})
    return pd.DataFrame(rows)


def robustness_from_workspace_prediction(
    workspace_path: str | Path,
    prediction_id: str,
    *,
    scenarios: Sequence[Mapping[str, Any]] = (),
    slice_by: str | Sequence[str] = (),
    calibration: Mapping[str, Any] | None = None,
    mode: str = "clean_frozen",
    trust_host_state: bool = False,
) -> dict[str, Any]:
    """The report of :func:`robustness` for a prediction of a workspace, with its own model and rows.

    The run must have kept its inputs (``retain_inputs=True``). ``trust_host_state=True`` allows this call to load
    the final model of the run, which executes Python code. The model must first give the stored
    predictions again. The model of a validation fold is not kept, so its predictions are refused.
    """
    if not isinstance(trust_host_state, bool):
        raise TypeError("trust_host_state must be a bool")
    prediction = load_workspace_predict_result(workspace_path, prediction_id)
    y_true = prediction.metadata.get("y_true")
    if y_true is None:
        raise ValueError("this prediction has no measured targets; use nirs4all.robustness with labelled rows")
    if not trust_host_state:
        raise ValueError("Loading the model of a workspace executes Python code: pass trust_host_state=True")
    metadata = prediction.metadata.get("metadata") or {}
    with ExitStack() as stack:
        model, rows = _workspace_model(stack, Path(workspace_path), prediction, np.asarray(y_true))
        rows.metadata = {name: np.asarray(cells).tolist() for name, cells in metadata.items() if name in names(slice_by)}
        data = {"X": rows.X, "y": rows.y, "sample_ids": rows.sample_ids, "metadata": rows.metadata}
        model.training = training_samples(cast(Any, prediction.metadata["native_prediction"]["chain_id"]), workspace_path)
        return robustness(model, data, scenarios=scenarios, slice_by=slice_by, calibration=calibration, mode=mode)


class _WorkspaceModel:
    """One verified model, open for the unchanged spectra and for every change."""

    def __init__(self, loaded: dict[str, Any], sample_ids: tuple[str, ...]) -> None:
        self.loaded, self.sample_ids = loaded, sample_ids
        self.training: set[str] | None = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        from nirs4all.pipeline.dagml.general_archive import predict_general_archive

        result = predict_general_archive(
            self.loaded["source_path"], {"X": X, "sample_ids": self.sample_ids},
            output=self.loaded["workspace_source"].output_binding_id,
            expected_archive_fingerprint=self.loaded["archive_fingerprint"], loaded_archive=self.loaded,
        )
        if _prediction_row_ids(result) != self.sample_ids:
            raise ValueError("The model of the workspace changed the samples or their order")
        return np.asarray(result.y_pred, dtype=float)


def _workspace_model(stack: ExitStack, path: Path, prediction: PredictResult, y_true: np.ndarray) -> tuple[_WorkspaceModel, LabelledRows]:
    from nirs4all.pipeline.dagml.host_workspace import open_host_refit
    from nirs4all.workspace._project import PROFILE

    native = prediction.metadata.get("native_prediction", {})
    refit = (prediction.robustness_evidence or {}).get("predictor_refit")
    if (native.get("profile") != PROFILE or native.get("fold_id") != "final" or not refit
            or native.get("chain_id") != refit["chain_id"] or native.get("partition") not in {"train", "test"}):
        raise ValueError("Robustness needs a measured prediction of a final model, from a run with retain_inputs=True")
    if native.get("task_type") != "regression":
        raise ValueError("Robustness from a workspace needs a regression with one target; use nirs4all.robustness with the model and labelled rows")
    ids = _prediction_row_ids(prediction) or ()
    selection = {"chain_id": refit["chain_id"], "fold_id": "final", "result_metadata": prediction.metadata["result_metadata"]}
    loaded = stack.enter_context(open_host_refit(path, refit["chain_id"], selection=selection, trust_host_state=True, for_prediction=True))
    if loaded["archive_fingerprint"] != "sha256:" + refit["sha256"]:
        raise ValueError("The final model of the workspace is not the one of this prediction")
    X = np.asarray(prediction.metadata["X"], dtype=float)
    model = _WorkspaceModel(loaded, ids)
    if not np.array_equal(model.predict(X).reshape(-1), np.asarray(prediction.y_pred, dtype=float).reshape(-1)):
        raise ValueError("The final model of the workspace does not give the stored predictions again")
    return model, LabelledRows(X, y_true.reshape(-1), list(ids))


def save_workspace_robustness_report(
    workspace_path: str | Path,
    report: Mapping[str, Any],
    *,
    name: str = "",
    robustness_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    pipeline_id: str | None = None,
    chain_id: str | None = None,
    conformal_id: str | None = None,
    prediction_id: str | None = None,
    expected_workspace_id: str | None = None,
    expected_revision: int | None = None,
) -> str:
    """Save a report, optionally requiring an existing workspace ID and revision."""
    from nirs4all.workspace._project import project_pin
    from nirs4all.workspace._results import append_result

    document = dict(report)
    return append_result(
        workspace_path, "robustness", robustness_id, {"fingerprint": tcv1_sha256(document), "report": document}, name=name, metadata=metadata,
        labels={"run_id": run_id, "pipeline_id": pipeline_id, "chain_id": chain_id, "conformal_id": conformal_id, "prediction_id": prediction_id},
        pin=project_pin(expected_workspace_id, expected_revision),
    )


def load_workspace_robustness_report(
    workspace_path: str | Path, robustness_id: str, *, expected_workspace_id: str | None = None, expected_revision: int | None = None,
) -> dict[str, Any]:
    """Read by ID or fingerprint at the requested workspace ID and revision, or the current revision."""
    from nirs4all.workspace._project import project_pin
    from nirs4all.workspace._results import read_result

    return read_result(workspace_path, "robustness", robustness_id, pin=project_pin(expected_workspace_id, expected_revision))
