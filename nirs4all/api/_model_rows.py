"""The models and labelled rows of calibration and robustness."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from nirs4all_core import _fitted_model, _native_pipeline, _sklearn_host
from nirs4all_core._conformal import _labels
from nirs4all_io.rows import prediction_names

from nirs4all.data.inputs import read_dataset

from ._trained import trained_operator
from .core_model import core_model
from .core_run import record_of
from .predict import predict
from .results import PredictResult


class _OnnxFile:
    """An `.onnx` with the call of an estimator."""

    def __init__(self, path: str | Path) -> None:
        self.path = path

    def predict(self, x: np.ndarray) -> PredictResult:
        """The predictions of Core."""
        return predict(self.path, x)


def external_model(model: Any) -> Any:
    """The file of a model that another program trained, as an estimator. Another model stays as it is."""
    if not isinstance(model, (str, Path)):
        return model
    return _OnnxFile(model) if Path(model).suffix.lower() == ".onnx" else trained_operator(model) or model


@contextmanager
def model_source(model: Any, *, load: bool = False) -> Iterator[Any]:
    """A run or file of Core. A model of one fit holds the bytes of its file."""
    if not load and isinstance(model, (str, Path)):
        yield model
        return
    fitted = core_model(model)
    if isinstance(fitted, _fitted_model.FittedModel):
        with TemporaryDirectory() as directory:
            yield fitted.export(Path(directory) / "model.n4a")
    else:
        yield fitted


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


def rows_of_a_run(data: Any, selector: Mapping[str, Any] | None = None) -> tuple[Any, dict[str, Any] | None, str | None]:
    """What Core reads beside a run: the whole dataset, its rows to use, and the column of its repeated scans.

    Tags and local sample ids belong to the view. Send those selections by their record names.
    """
    chosen = dict(selector or {}) or None
    if isinstance(data, Mapping) and "schema" in data:  # A public dataset record holds the names that its author gave.
        return data, chosen, None
    dataset = read_dataset(_given_arrays(data))
    if chosen:
        chosen = dataset._selector(chosen)
        if "sample" in chosen or chosen.keys() & dataset.tags:
            rows = dataset._view.ask("measured_rows", {"selector": chosen})
            chosen = {"sample": rows["sample_ids"]}
    return record_of(dataset), chosen, dataset.repetition


def prediction_columns(result: PredictResult) -> dict[str, Any]:
    """The target names supplied by the user, excluding generated model labels."""
    if result.metadata.get("unnamed_targets"):
        return {}
    return {"prediction_names": result.metadata.get("target_names", []),
            "counted_predictions": result.metadata.get("counted_predictions", False)}


def points(model: Any, rows: dict[str, Any]) -> dict[str, Any]:
    """The predictions of a Python estimator in the order of the rows of Core."""
    if not hasattr(model, "predict"):
        raise ValueError("Give a fitted estimator, the result of nirs4all.run, one of its rows, a session or its .n4a file")
    X = np.asarray(rows["x"], dtype=float)
    ids = rows["sample_ids"]
    answer = _sklearn_host.SklearnHost.call_rows(model, "predict", [X], rows)
    if isinstance(answer, PredictResult):
        if answer.sample_ids is not None:
            ids = answer.sample_ids
        y, scores, classes = answer.y_pred, answer.y_proba, answer.class_names
        names = prediction_columns(answer)
    else:
        names = _labels(answer)
        y, classes = np.asarray(answer), getattr(model, "classes_", None)
        scores = _sklearn_host.SklearnHost.call_rows(model, "predict_proba", [X], rows) if classes is not None and hasattr(model, "predict_proba") else None
    if classes is None:
        return {**names, "sample_ids": ids, "values": y.reshape(len(y), -1).tolist()}
    values = [[] for _ in y] if scores is None else np.asarray(scores).tolist()
    return {**_labels(scores), "sample_ids": ids, "labels": y.reshape(-1).tolist(), "classes": np.asarray(classes).tolist(), "values": values}
