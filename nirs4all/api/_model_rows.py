"""The models and labelled rows of calibration and robustness."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import nirs4all_core as core
import numpy as np

from nirs4all.data import DatasetConfigs
from nirs4all.data.inputs import names_in_metadata, read_dataset

from .core_model import core_model
from .core_run import record_of, sample_names
from .results import PredictResult
from .session import Session


@contextmanager
def model_source(model: Any, *, load: bool = False) -> Iterator[core.NativePipeline | str | Path | None]:
    """A run or file of Core. A model of one fit holds the bytes of its file."""
    if not load and isinstance(model, (str, Path)):
        yield model
        return
    fitted = core_model(model._trained() if isinstance(model, Session) else model)
    if isinstance(fitted, core.FittedModel):
        with TemporaryDirectory() as directory:
            yield fitted.export(Path(directory) / "model.n4a")
    else:
        yield fitted


def _given_arrays(data: Any) -> dict[str, Any] | None:
    """The arrays of ``(X, y, sample_ids, metadata)`` or of their mapping by name, or None for a dataset."""
    if isinstance(data, tuple):
        if len(data) == 3 and isinstance(data[2], Mapping):
            return None  # The partitions of a dataset tuple.
        if len(data) > 4:
            raise ValueError(f"labelled rows are (X, y, sample_ids, metadata), not {len(data)} values")
        data = dict(zip(("X", "y", "sample_ids", "metadata"), data, strict=False))
    if not (isinstance(data, Mapping) and "X" in data):
        return None
    if unknown := sorted(set(data) - {"X", "y", "sample_ids", "groups", "metadata"}):
        raise ValueError(f"labelled rows accept X, y, sample_ids, groups and metadata, not {', '.join(map(str, unknown))}")
    if data.get("y") is None:
        raise ValueError("labelled rows need their measured targets in y")
    column = names_in_metadata(data.get("metadata"), len(data["y"]))
    if column is not None and data.get("sample_ids") is not None and column != [str(name) for name in data["sample_ids"]]:
        raise ValueError("sample_ids and the metadata column sample_id give other names to the same rows: keep the right ones")
    given = {name: part for name, part in data.items() if part is not None}
    if isinstance(given["X"], (list, tuple)) and given["X"] and np.ndim(given["X"][0]) == 1:
        given["X"] = np.asarray(given["X"])
    if isinstance(given["y"], (list, tuple)):
        given["y"] = np.asarray(given["y"])
    return given


def rows_of_a_run(data: Any, selector: Mapping[str, Any] | None = None) -> tuple[Any, dict[str, Any] | None, str | None]:
    """What Core reads beside a run: the whole dataset, its rows to use, and the column of its repeated scans.

    Core chooses the rows of a partition. It does not know the tags and the ids of a `SpectroDataset`, so their rows go by name.
    """
    chosen = dict(selector or {}) or None
    if isinstance(data, Mapping) and "schema" in data:  # A public dataset record holds the names that its author gave.
        return data, chosen, None
    if isinstance(data, DatasetConfigs) and len(data.configs) != 1:
        raise ValueError("give exactly one dataset")
    dataset = read_dataset(_given_arrays(data) or data)
    if chosen and chosen.keys() != {"partition"}:
        names = sample_names(dataset)
        rows = zip(dataset.index_column("sample", chosen), dataset.index_column("origin", chosen), strict=True)
        chosen = {"samples": [names[sample] for sample, origin in rows if sample == origin]}
    return record_of(dataset), chosen, dataset.repetition


def points(model: Any, rows: dict[str, Any]) -> dict[str, Any]:
    """The predictions of a Python estimator in the order of the rows of Core."""
    if not hasattr(model, "predict"):
        raise ValueError("Give a fitted estimator, the result of nirs4all.run, one of its rows, a session or its .n4a file")
    X = np.asarray(rows["x"], dtype=float)
    ids = rows["sample_ids"]
    answer = core.SklearnHost.call_rows(model, "predict", [X], rows)
    if isinstance(answer, PredictResult):
        if answer.sample_ids is not None and answer.sample_ids != ids:
            raise ValueError("the predictor gives other sample_ids than the rows, or another order than the rows")
        y, scores, classes = answer.y_pred, answer.y_proba, answer.class_names
    else:
        y, classes = np.asarray(answer), getattr(model, "classes_", None)
        scores = core.SklearnHost.call_rows(model, "predict_proba", [X], rows) if classes is not None and hasattr(model, "predict_proba") else None
    if classes is None:
        return {"sample_ids": ids, "values": y.reshape(len(y), -1).tolist()}
    made = {"sample_ids": ids, "labels": y.reshape(-1).tolist()}
    if scores is None:
        return made | {"values": [[] for _ in y]}
    return made | {"values": np.asarray(scores).tolist(), "classes": np.asarray(classes).tolist()}
