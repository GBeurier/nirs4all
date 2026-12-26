"""Predict with the models that Core fitted, explain them, and train them again.

A model of Core is the result of `nirs4all.run`, a row of this result, or its `.n4a` file.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core import FittedModel, NativePipeline, RunResult, load_model, training_columns, transfer
from nirs4all_io import MultimodalDataset

from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.inputs import read_dataset
from nirs4all.hosts import PythonHost

from .core_run import materialized, methods_library, read_cells, record_of, source_bands, take_columns
from .results import PredictResult


def core_model(source: Any) -> NativePipeline | FittedModel | None:
    """The model of Core that `source` names, or None when Core did not make it."""
    if isinstance(source, (NativePipeline, FittedModel)):
        return source
    if isinstance(source, RunResult):
        return source.pipeline
    if isinstance(source, Mapping) and {"run_id", "variant_id", "refit_context"} <= source.keys():
        return _model_of_row(source)
    if isinstance(source, (str, Path)) and Path(source).suffix == ".n4a" and Path(source).is_file():
        return load_model(source, methods_library_path=methods_library(), host=PythonHost())
    return None


def _model_of_row(row: Mapping[str, Any]) -> NativePipeline:
    run: NativePipeline | None = getattr(row, "run", None)
    if run is None:
        raise ValueError("This row does not hold its run. Pass the row as the result gives it, the result, or the `.n4a` file that `result.export` writes.")
    final = RunResult(run).final or {}
    if all(row[name] == final.get(name) for name in ("variant_id", "model_id")):
        return run
    return RunResult(run).model_of(row)


def predict(model: NativePipeline | FittedModel, data: Any, options: Mapping[str, Any]) -> PredictResult:
    """Predict new rows. `options` are those of `nirs4all.predict`; an option that Core does not have is refused."""
    _refuse(options)
    data = _read(data)
    if isinstance(data, (MultimodalDataset, SpectroDataset)) or isinstance(data, Mapping) and "schema" in data:
        # The sources go to the steps that read them, by their names, and their columns by their bands.
        record = dict(data) if isinstance(data, Mapping) else record_of(data, new_rows=True)
        names = {"sample_ids": record["dataset"]["sample_ids"]}
        if isinstance(model, FittedModel):  # It reads this partition.
            record["dataset"] = {**record["dataset"], "partitions": {"dtype": "<U7", "shape": [len(names["sample_ids"])], "values": ["predict"] * len(names["sample_ids"])}}
        answer = model.predict(dataset=record)
    else:
        rows, names = _rows(data)
        answer = model.predict(rows, **names)
    (block,) = answer["outputs"][0]["predictions"]
    if "sample_ids" in names and len(block["sample_ids"]) < len(names["sample_ids"]):  # `rep_to_sources` and `rep_to_pp` join the scans of a sample.
        names = {"sample_ids": block["sample_ids"]}
    values = np.asarray(block["values"])
    if values.shape[1] == 1 and answer.get("labels"):  # Core names the classes of one target. Those of several stay numbers, as in the rows of a result.
        values = np.asarray(answer["labels"])
    scores = (answer.get("classification_probabilities") or [None])[0]
    return PredictResult(
        y_pred=values[:, 0] if values.ndim == 2 and values.shape[1] == 1 else values,
        metadata={"target_names": block.get("target_names")},
        model_name=name_of(model) if isinstance(model, NativePipeline) else "",
        sample_ids=list(names["sample_ids"]) if "sample_ids" in names else None,
        y_proba=np.asarray(scores["values"]) if scores else None,
        class_names=answer["class_labels"] if scores else None,
    )


def _read(data: Any) -> Any:
    """The dataset that `data` names. Arrays, with or without the names of their rows, stay as they are."""
    if isinstance(data, Mapping):  # A list of matrices is one matrix for each source.
        several = isinstance(data.get("X"), list) and any(np.ndim(source) > 1 for source in data["X"])
        rows = "X" in data and data.keys() <= {"X", "y", "sample_ids", "metadata"} and not several
        return data if rows or "schema" in data else read_dataset(data)
    arrays = isinstance(data, np.ndarray) or isinstance(data, tuple) and data and isinstance(data[0], np.ndarray)
    return data if arrays or isinstance(data, MultimodalDataset) else read_dataset(data)


def _rows(data: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """The matrix of new rows, with the names and the metadata that the user gave."""
    names = {}
    if isinstance(data, Mapping):
        names = {key: data[key] for key in ("sample_ids", "metadata") if data.get(key) is not None}
        data = data["X"]
    if isinstance(data, tuple) and data and isinstance(data[0], np.ndarray):
        data = data[0]
    rows = np.asarray(data, dtype=float)
    if "metadata" in names:
        names["metadata"] = {name: read_cells(cells) for name, cells in dict(names["metadata"]).items()}
    return rows[None, :] if rows.ndim == 1 else rows, names


def name_of(model: NativePipeline) -> str:
    """The name of the final model: the one that the recipe gives, or the one of its operator."""
    nodes = model._record["training_outcome"]["effective_plan"]["graph_plan"]["graph"]["nodes"]
    models = [node for node in nodes if node["kind"] == "model"]
    return str(models[-1]["metadata"].get("dsl_name") or models[-1]["operator"].replace(":", ".").rsplit(".", 1)[-1]) if models else ""


def rows_to_explain(model: NativePipeline | FittedModel, data: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """The rows, and how `NativePipeline.explain` reads them. A dataset keeps its names, wavelengths and metadata.

    The columns are those of the training, in its order, also for the figures and for the other engines.
    """
    if isinstance(data, (str, Path, SpectroDataset, DatasetConfigs)) or isinstance(data, Mapping) and "X" not in data:
        dataset = read_dataset(data)
        record = record_of(dataset, new_rows=True)
        described = source_bands(dataset, new_rows=True)
        kept = training_columns(described, model) if isinstance(model, NativePipeline) else [np.arange(source["shape"][1]) for source in described]
        if len(described) == 1 and isinstance(model, NativePipeline):
            schema = model.to_dict()["package"]["template"]["campaign"]["metadata"].get("raw_source_schema") or {}
            if not schema.get("axis_coordinates"):  # The training has no axis: the figures show the one of these rows.
                described = source_bands(dataset)
        for source, bands, columns in zip(record["dataset"]["sources"], described, kept, strict=True):
            values = np.asarray(source["array"]["values"], dtype=float)[:, columns]
            taken = take_columns(bands, columns)
            source |= {key: taken[key] for key in ("feature_names", "axis_units", "axis_coordinates")}
            source["array"] = {**source["array"], "shape": list(values.shape), "values": values.tolist()}
        rows = np.asarray(record["dataset"]["sources"][0]["array"]["values"], dtype=float)
        headers = [str(header) for header in dataset.headers(0) or []]
        headers = [headers[column] for column in kept[0]] if len(headers) == described[0]["shape"][1] else []
        return rows, {"dataset": record, **({"feature_names": headers} if len(headers) == rows.shape[1] else {})}
    return _rows(data)


def retrain(model: NativePipeline | FittedModel, data: Any, options: Mapping[str, Any], *, mode: str, new_model: Any = None) -> RunResult | FittedModel:
    """Fit the recipe of a model on new data (`full`), or its last model only (`transfer`).

    A full training has folds and scores, and gives a `RunResult`. A transfer is one fit on all the rows, without
    scores, and gives the model.
    """
    _refuse(options)
    record = record_of(data, new_rows=mode == "transfer")  # A full training has its own bands.
    if mode not in ("full", "transfer"):
        raise ValueError(f"mode='{mode}' is not available. Use 'full', or 'transfer' to keep the fitted steps before the model.")
    if mode == "full" and new_model is not None:
        raise ValueError("`new_model` needs `mode='transfer'`: a full training fits the recipe as it is.")
    if mode == "transfer":
        return transfer(model, record, new_model, methods_library_path=methods_library(), host=PythonHost())
    if isinstance(model, FittedModel):
        return model.retrain(record)
    return RunResult(model.retrain(record))


def _refuse(options: Mapping[str, Any]) -> None:
    if asked := [name for name, value in options.items() if value not in (None, False)]:
        raise ValueError(f"A model of Core does not take the option `{asked[0]}`.")
