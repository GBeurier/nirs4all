"""Portable calibration facades over the authenticated native archive cycle."""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from ._dataset import dataset
from ._native_pipeline import NativePipeline, _hosts
from ._run_result import RunResult
from ._workflow import Workflow, _invoke


def _library(value: str | Path | None) -> str:
    library = value or os.environ.get("N4M_LIBRARY_PATH") or os.environ.get("N4M_LIB_PATH")
    if library is None:
        raise ValueError("methods_library_path or N4M_LIBRARY_PATH is required")
    return str(Path(library).resolve())


def _uncertainty_input(x: Any, sample_ids: Any, source_id: str | None) -> dict[str, Any]:
    # A numeric DataFrame is the positional matrix interface, not an IO record.
    if hasattr(x, "to_numpy") and hasattr(x, "columns"):
        x = x.to_numpy()
    if hasattr(x, "to_dict") or isinstance(x, (dict, str, Path)):
        if sample_ids is not None:
            raise ValueError("Structured uncertainty uses the Dataset sample IDs; omit sample_ids")
        record = {"dataset": dataset(x).to_dict()}
        if source_id is not None:
            record["source_id"] = source_id
        return record
    if sample_ids is None:
        raise ValueError("Positional uncertainty requires sample_ids")
    if source_id is not None:
        raise ValueError("source_id requires a structured Dataset")
    return {"x": x.tolist() if hasattr(x, "tolist") else x, "sample_ids": list(sample_ids)}


@dataclass(frozen=True)
class CalibratedWorkflow:
    """A frozen native winner and its identity-bound split calibrator."""
    archive: Path
    calibration: dict[str, Any]

    def predict(self, x: Any, **kwargs: Any) -> dict[str, Any]:
        return predict_calibrated(self, x, **kwargs)

    def export(self, path: str | Path) -> Path:
        return export_calibrated(self, path)


def calibrate(model: Workflow | str | Path, data: Any, *, coverages: Any = (0.9,),
              small_sample_policy: str = "error", source_id: str = "spectra",
              archive: str | Path | None = None, methods_library_path: str | Path | None = None,
              cli: str | Path | None = None) -> CalibratedWorkflow:
    """Replay a held-out labelled dataset and attach native split calibration."""
    original = model.archive if isinstance(model, Workflow) else Path(model)
    target = Path(archive).resolve() if archive is not None else Path(tempfile.mkdtemp(prefix="nirs4all-calibrate-")) / "calibrated.n4a"
    record = _invoke(cli, "conformal-calibrate", dataset(data).to_dict(),
                     archive=Path(original).resolve(), destination=target, source_id=source_id,
                     methods_library=_library(methods_library_path), run_id="run:calibrate:" + uuid4().hex,
                     coverages=json.dumps(list(coverages), allow_nan=False),
                     small_sample_policy=json.dumps(small_sample_policy))
    return CalibratedWorkflow(target, record["calibration"])


def _column(values: Any) -> Any:
    values = values.tolist() if hasattr(values, "tolist") else values
    if isinstance(values, (list, tuple, set, frozenset)):
        return [_column(value) for value in values]
    # JSON has no NaN: Core names the row of a null.
    return None if isinstance(values, float) and not math.isfinite(values) else values


def _matrix(values: Any) -> list[list[Any]] | None:
    rows = _column(values)
    return rows and [row if isinstance(row, list) else [row] for row in rows]


def _rows(y_pred: Any, sample_ids: Any, y_true: Any, row_identity: Any = None, **columns: Any) -> dict[str, Any]:
    groups = {name: _column(values) for name, values in (columns.pop("groups") or {}).items()}
    columns = {name: _column(values) for name, values in columns.items()}
    return {"predictions": _matrix(y_pred), "sample_ids": _column(sample_ids),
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
    holds one probability per class. ``training_ids`` are the samples of the model, which
    invalidate the guarantee when they are calibration rows too. ``row_identity`` is as in ``apply_calibration``. With ``model``, a ``.n4a``,
    the calibration is written with it to ``archive``.
    """
    options = {"coverages": [coverages] if isinstance(coverages, (int, float)) else _column(coverages),
               "multi_target_policy": multi_target_policy, "small_sample_policy": small_sample_policy,
               "unit": unit, "group_by": [group_by] if isinstance(group_by, str) else list(group_by), "classes": _column(classes),
               "training_ids": _column(training_ids), "training_unit_ids": _column(training_unit_ids)}
    rows = _rows(y_pred, sample_ids, y_true, unit_ids=unit_ids, groups=groups,
                 origin_ids=origin_ids, augmented=augmented, row_identity=row_identity)
    calibration = _invoke(cli, "conformal-predictions", {"rows": rows, "options": options},
                          archive=model, destination=archive)
    for message in calibration["warnings"]:
        warnings.warn(message, UserWarning, stacklevel=2)
    return calibration


def apply_calibration(calibration: dict[str, Any] | str | Path, y_pred: Any, sample_ids: Any, *, y_true: Any = None,
                      unit_ids: Any = None, groups: Any = None, origin_ids: Any = None,
                      row_identity: dict[str, Any] | None = None, given_ids: Any = None, cli: str | Path | None = None) -> dict[str, Any]:
    """Intervals or class sets of new predictions, and their coverage when ``y_true`` is known.

    ``calibration`` is the one of ``calibrate_predictions``, or the ``.n4a`` that holds it. ``row_identity`` is the
    member of this name in the answer that has the predictions: it tells rows without names from the calibration rows.
    ``given_ids`` are names supplied after the prediction.
    """
    rows = _rows(y_pred, sample_ids, y_true, unit_ids=unit_ids, groups=groups, origin_ids=origin_ids, row_identity=row_identity)
    request = {"rows": rows, "given_ids": _column(given_ids)}
    if isinstance(calibration, (str, Path)):
        return _invoke(cli, "conformal-predictions", request, archive=calibration)
    return _invoke(cli, "conformal-predictions", {**request, "calibration": calibration})


def _on_dataset(model: Any, data: Any, partition: str | dict[str, Any] | None, host: Any, cli: Any, library: Any,
                archive: Any = None, command: str = "conformal-pipeline", **request: Any) -> dict[str, Any]:
    """The answer of a command that reads rows with a model, whose warnings are shown."""
    pipeline = model.pipeline if isinstance(model, RunResult) else model
    request |= {"dataset": dataset(data).to_dict(), "partition": partition}
    if isinstance(pipeline, NativePipeline):
        if archive is not None:
            raise ValueError("export the model to a .n4a file, and give this file with `archive`")
        request["model"], source = pipeline._record, None
        host, cli, library = host or pipeline._hosts, cli or pipeline._cli, library or pipeline._methods_library_path
    else:
        source = Path(pipeline).resolve()
    answer = _invoke(cli, command, request, hosts=_hosts(host), archive=source, destination=archive,
                     methods_library=_library(library), run_id=f"run:{command}:" + uuid4().hex)
    for message in answer.get("warnings") or []:
        warnings.warn(message, UserWarning, stacklevel=3)
    return answer


def _options(coverages: Any = (0.9,), unit: str | None = None, group_by: Any = (), multi_target_policy: str = "marginal",
             small_sample_policy: str = "error", training_unit_ids: Any = None, training_ids: Any = None) -> dict[str, Any]:
    return {"coverages": [coverages] if isinstance(coverages, (int, float)) else _column(coverages),
            "multi_target_policy": multi_target_policy, "small_sample_policy": small_sample_policy,
            "unit": unit, "group_by": [group_by] if isinstance(group_by, str) else list(group_by),
            "training_unit_ids": _column(training_unit_ids), "training_ids": _column(training_ids)}


def calibrate_pipeline(model: NativePipeline | RunResult | str | Path, data: Any, *, coverages: Any = (0.9,),
                       multi_target_policy: str = "marginal", small_sample_policy: str = "error",
                       unit: str | None = None, group_by: Any = (), partition: str | dict[str, Any] | None = None,
                       training_ids: Any = None, training_unit_ids: Any = None, archive: str | Path | None = None,
                       repetition: str | None = None,
                       host: Any = None, methods_library_path: str | Path | None = None,
                       cli: str | Path | None = None) -> dict[str, Any]:
    """Calibrate the model of a recipe run on a labelled dataset that it never saw.

    ``unit`` and ``group_by`` name metadata columns, with the meaning of
    ``calibrate_predictions``. ``partition`` keeps the rows of one partition, such as
    ``"test"``, or of ``{"partition": names, "samples": names}``, with the names of rows or of samples. The samples that fitted or selected the model invalidate the guarantee when
    they are calibration rows too. When ``model`` is a ``.n4a`` file, ``archive`` names the
    new file that holds the model and its calibration.

    Rows without names have numbers, which Core compares with those of the training rows when ``data``
    is the whole dataset of the run: choose its rows with ``partition``. ``training_ids`` are more
    samples that the model has seen.
    ``repetition`` is the metadata column that names the sample of repeated scans, the default ``unit``.
    """
    options = _options(coverages, unit, group_by, multi_target_policy, small_sample_policy, training_unit_ids, training_ids)
    return _on_dataset(model, data, partition, host, cli, methods_library_path, archive, options=options, repetition=repetition)


def predict_intervals(model: NativePipeline | RunResult | str | Path, data: Any, calibration: dict[str, Any] | None = None, *,
                      partition: str | None = None, host: Any = None, methods_library_path: str | Path | None = None,
                      cli: str | Path | None = None) -> dict[str, Any]:
    """Intervals or class sets of a dataset, and their coverage when it has targets.

    ``calibration`` is the one of ``calibrate_pipeline``. A ``.n4a`` file that holds its
    calibration does not need it.
    """
    request = {} if calibration is None else {"calibration": calibration}
    return _on_dataset(model, data, partition, host, cli, methods_library_path, **request)


def predict_calibrated(model: CalibratedWorkflow | str | Path, x: Any, *, sample_ids: Any = None,
                       source_id: str | None = None,
                       methods_library_path: str | Path | None = None,
                       cli: str | Path | None = None) -> dict[str, Any]:
    """Replay a schema-checked Dataset or positional matrix with explicit IDs.

    Positional inputs cannot verify undeclared axes, columns, units or groups;
    the native replay records this limit before sealing its diagnostics.
    """
    archive = model.archive if isinstance(model, CalibratedWorkflow) else Path(model)
    return _invoke(cli, "conformal-predict", _uncertainty_input(x, sample_ids, source_id),
                   archive=Path(archive).resolve(), methods_library=_library(methods_library_path),
                   run_id="run:calibrated:predict:" + uuid4().hex)


def conformal_metrics(model: CalibratedWorkflow, prediction: dict[str, Any], y: Any, *,
                      sample_ids: Any, cli: str | Path | None = None) -> dict[str, Any]:
    """Evaluate keyed truth against the native intervals and persisted policy."""
    values = y.tolist() if hasattr(y, "tolist") else list(y)
    if values and not isinstance(values[0], (list, tuple)):
        values = [[value] for value in values]
    return _invoke(cli, "conformal-metrics", {"calibration": model.calibration,
                   "intervals": prediction["interval_block"],
                   "truth": {"sample_ids": list(sample_ids), "values": values}})


def export_calibrated(model: CalibratedWorkflow, path: str | Path) -> Path:
    """Copy the complete validated archive, including native calibration state."""
    target = Path(path)
    with model.archive.open("rb") as source:
        with target.open("xb") as output:
            identity = os.fstat(output.fileno())
            try:
                shutil.copyfileobj(source, output)
            except BaseException:
                output.close()
                try:
                    current = target.lstat()
                    if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
                        target.unlink()
                except OSError:
                    pass
                raise
    return target


def load_calibrated(path: str | Path, *, cli: str | Path | None = None) -> CalibratedWorkflow:
    """Validate native archive closure and reopen its embedded calibrator."""
    archive = Path(path).resolve()
    record = _invoke(cli, "conformal-load", None, archive=archive)
    return CalibratedWorkflow(archive, record["calibration"])
