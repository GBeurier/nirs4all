"""The models and labelled rows of calibration and robustness."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core import _sklearn_host
from nirs4all_core._conformal import _labels
from nirs4all_core._models import Model
from nirs4all_core._predictions import Predictions
from nirs4all_io import Dataset
from nirs4all_io.rows import prediction_names

from nirs4all.data.inputs import read_dataset

from ._trained import TrainedModel, trained_operator
from .core_model import core_model
from .core_run import dataset_of


def predictor_of(model: Any) -> Any:
    """What Core calibrates: a model that it fitted, or a function that predicts the rows that it gives."""
    if isinstance(model, (str, Path)) and Path(model).suffix.lower() == ".onnx":
        fitted = core_model(model)
        return lambda rows: points(fitted, rows)
    trained = trained_operator(model) if isinstance(model, (str, Path, TrainedModel)) else None
    estimator = model if trained is None else trained
    fitted = core_model(model) if trained is None else None
    return fitted if fitted is not None else lambda rows: points(estimator, rows)


def _given_arrays(data: Any) -> Any:
    """The arrays of ``(X, y, sample_ids, metadata)`` or of their mapping by name, or a dataset."""
    if isinstance(data, tuple):
        if len(data) == 3 and isinstance(data[2], Mapping):
            return data  # The partitions of a dataset tuple.
        if len(data) > 4:
            raise ValueError(f"labelled rows are (X, y, sample_ids, metadata), not {len(data)} values")
        data = dict(zip(("X", "y", "sample_ids", "metadata"), data, strict=False))
    if not (isinstance(data, Mapping) and "X" in data):
        return data
    if data.get("y") is None:
        raise ValueError("labelled rows need their measured targets in y")
    metadata = data.get("metadata")
    if data.get("sample_ids") is not None and metadata is not None and "sample_id" in metadata:
        column = np.asarray(metadata["sample_id"], dtype=object).tolist()
        prediction_names({"rows": len(data["y"]), "sample_ids": list(map(str, data["sample_ids"])), "metadata": {"sample_id": column}})
    return data


def rows_of_a_run(data: Any, selector: Mapping[str, Any] | None = None) -> tuple[Any, dict[str, Any] | None]:
    """What Core reads beside a run: the whole dataset, and its rows to use.

    Tags and local sample ids belong to the view. Send those selections by their record names.
    """
    chosen = dict(selector or {}) or None
    if isinstance(data, Dataset) or isinstance(data, Mapping) and "schema" in data:  # It holds the names that its author gave.
        return dataset_of(data), chosen
    dataset = read_dataset(_given_arrays(data))
    if chosen:
        chosen = dataset._selector(chosen)
        if "sample" in chosen or chosen.keys() & dataset.tags:
            fields, lists = dataset._chosen(chosen)
            chosen = {"sample": dataset._ask("measured_rows", lists, selector=fields).cells("sample_ids")}
    return dataset.declared(), chosen


def points(model: Any, rows: dict[str, Any]) -> dict[str, Any]:
    """The predictions of a Python estimator in the order of the rows of Core."""
    if not hasattr(model, "predict"):
        raise ValueError("Give a fitted estimator, the result of nirs4all.run, one of its models, a session or its .n4a file")
    X = np.asarray(rows["x"], dtype=float)
    ids = rows["sample_ids"]
    answer = model.predict(X, ids) if isinstance(model, Model) else _sklearn_host.SklearnHost.call_rows(model, "predict", [X], rows)
    if isinstance(answer, Predictions):
        ids, y, classes, scores = answer.sample_ids.tolist(), answer.predicted, answer.classes, answer.probabilities
        names = {"prediction_names": [target["name"] for target in answer.targets] if len(answer.targets) > 1 else [], "counted_predictions": False}
    else:
        y, classes = np.asarray(answer), getattr(model, "classes_", None)
        scores = _sklearn_host.SklearnHost.call_rows(model, "predict_proba", [X], rows) if classes is not None and hasattr(model, "predict_proba") else None
        names = _labels(answer) if classes is None else _labels(scores)
    if classes is None:
        return {**names, "sample_ids": ids, "values": y.reshape(len(y), -1).tolist()}
    values = [[] for _ in y] if scores is None else np.asarray(scores).tolist()
    return {**names, "sample_ids": ids, "labels": y.reshape(-1).tolist(), "classes": np.asarray(classes).tolist(), "values": values}
