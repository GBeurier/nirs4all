"""Labelled rows, and the predictions of a model for them, for the calibration and the robustness report."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

import nirs4all_core as core
import numpy as np
import pandas as pd
from nirs4all_io import dataset_item, metadata_columns, row_names, target_columns

from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import Rows, SpectroDataset
from nirs4all.data.inputs import array_rows, names_in_metadata, read_dataset

from .core_model import core_model
from .core_model import predict as predict_on_core
from .core_run import in_text, origin_of, record_of, sample_names
from .results import PredictResult


@dataclass
class LabelledRows:
    """Spectra with their targets, the name of the sample of each row, and metadata columns."""

    rows: Rows
    """The matrix of each source, with the names and the unit of its columns."""
    y: np.ndarray
    sample_ids: list[str]
    metadata: dict[str, list[Any]] = field(default_factory=dict)
    unit: str | None = None
    """The column that names the physical sample of each row, when the dataset declares repeated scans."""
    groups: str | None = None
    """The metadata column of the groups."""
    task: str | None = None
    """What the targets are, once a prediction of the model showed it."""
    named: bool = True
    """Whether the user gave the names of the rows."""
    origin: Callable[[], dict[str, Any]] = dict
    """What the record says about the dataset that the rows come from."""

    @property
    def X(self) -> np.ndarray:
        """The columns of all the sources, side by side."""
        matrices = self.rows[1]
        return matrices[0] if len(matrices) == 1 else np.concatenate(matrices, axis=1)

    def with_X(self, X: np.ndarray) -> LabelledRows:
        """The same rows with other spectra."""
        declared, matrices = self.rows
        return replace(self, rows=(declared, np.split(X, np.cumsum([matrix.shape[1] for matrix in matrices])[:-1], axis=1)))

    def learn_task(self, result: PredictResult) -> None:
        """Read the targets as the predictions are: labels of classes, or numbers. A cell that is not a number has no measured value."""
        self.task = "regression" if result.y_proba is None and result.class_names is None else "classification"
        if self.task == "regression" and self.y.dtype.kind in "OUS":
            self.y = pd.to_numeric(pd.Series(self.y.ravel()), errors="coerce").to_numpy(dtype=float).reshape(self.y.shape)

    def record(self) -> dict[str, Any]:
        """The same rows as a public dataset record, which Core reads."""
        names = self.sample_ids
        if len(set(names)) < len(names):
            names = [f"row{at}" for at in range(len(names))]
        declared, matrices = self.rows
        rows = {**declared, "sample_ids": names, "targets": target_columns(self.y), "metadata": metadata_columns(self.metadata), "groups": self.groups, "task_type": self.task}
        return {**in_text(dataset_item(rows, matrices, targets_read=True)["dataset"]), "origin_ids": self.sample_ids, **self.origin()}


def labelled_rows(data: Any, selector: Mapping[str, Any] | None = None, unnamed: str = "sample") -> LabelledRows:
    """Read ``(X, y)``, a mapping with ``X``, ``y``, ``sample_ids``, ``groups`` and ``metadata``, or the selected rows of a dataset.

    Rows without names are ``unnamed`` and their number: give another word to rows of another set.
    """
    if (given := _given_arrays(data)) is not None:
        data = given
        rows, y, names = array_rows(np.asarray(data["X"], dtype=float)), np.asarray(data["y"]), data.get("sample_ids")
        metadata = {str(name): np.asarray(cells).tolist() for name, cells in dict(data.get("metadata") or {}).items()}
        names = names_in_metadata(metadata, len(rows[1][0])) if names is None else names
        ids = [f"{unnamed}{at}" for at in range(len(rows[1][0]))] if names is None else [str(name) for name in names]
        if (groups := data.get("groups")) is not None:
            metadata["groups"] = np.asarray(groups).tolist()
        return LabelledRows(rows, _column_of(y), ids, metadata, groups=None if groups is None else "groups", named=names is not None)
    data = _one_dataset(data)
    chosen = _selected(data, selector)
    # Whole numbers and text are read as they were measured, not as label numbers.
    y = np.asarray(data.y({**chosen, "y": "raw"}, include_augmented=False))
    blocks = data.x(chosen, concat_source=False, include_augmented=False)
    matrices = blocks if isinstance(blocks, list) else [blocks]
    sources = [{**source, "shape": matrix.shape} for source, matrix in zip(data.declared()[0]["sources"], matrices, strict=True)]
    own = sample_names(data)
    names = [own[sample] for sample in _samples(data, chosen)]
    frame = data.metadata(chosen, include_augmented=False)
    metadata = {name: frame[name].to_list() for name in frame.columns}
    return LabelledRows(({"name": data.name, "sources": sources}, matrices), _column_of(y), names, metadata, data.repetition, data.groups_column, named=row_names(data.declared()[0])[1], origin=cache(lambda: origin_of(data, names)))


def _given_arrays(data: Any) -> dict[str, Any] | None:
    """The arrays of ``(X, y, sample_ids, metadata)`` or of their mapping by name, or None for a dataset."""
    if isinstance(data, tuple):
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
    return {name: part for name, part in data.items() if part is not None}


def _one_dataset(data: Any) -> SpectroDataset:
    if isinstance(data, DatasetConfigs) and len(data.configs) != 1:
        raise ValueError("give exactly one dataset")
    return read_dataset(data)


def _selected(data: SpectroDataset, selector: Mapping[str, Any] | None) -> dict[str, Any]:
    """This selector, which has to choose some rows."""
    chosen = dict(selector or {})
    if not _samples(data, chosen):
        partitions = sorted(map(str, set(data.index_column("partition", {}))))
        raise ValueError(f"No sample matches the selector {chosen}. The partitions of this dataset are: {', '.join(partitions)}.")
    return chosen


def _samples(data: SpectroDataset, selector: dict[str, Any]) -> list[Any]:
    """The ids of the selected samples, without the copies of an augmentation."""
    return [sample for sample, origin in zip(data.index_column("sample", selector), data.index_column("origin", selector), strict=True) if sample == origin]


def _column_of(y: np.ndarray) -> np.ndarray:
    return y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y


def core_run_of(model: Any) -> core.NativePipeline | None:
    """The run of Core that made this model, which knows its training samples. A result, its rows and its file name it."""
    run = model if isinstance(model, core.NativePipeline) else core_model(model)
    return run if isinstance(run, core.NativePipeline) else None


def rows_of_a_run(data: Any, selector: Mapping[str, Any] | None = None) -> tuple[Any, dict[str, Any] | None, str | None]:
    """What Core reads beside a run: the whole dataset, its rows to use, and the column of its repeated scans.

    Core chooses the rows of a partition. It does not know the tags and the ids of a `SpectroDataset`, so their rows go by name.
    """
    chosen = dict(selector or {}) or None
    if isinstance(data, Mapping) and "schema" in data:  # A public dataset record holds the names that its author gave.
        return data, chosen, None
    dataset = _one_dataset(_given_arrays(data) or data)
    if chosen and chosen.keys() != {"partition"}:
        names = sample_names(dataset)
        chosen = {"samples": [names[sample] for sample in _samples(dataset, _selected(dataset, chosen))]}
    return record_of(dataset), chosen, dataset.repetition


def metadata_column(rows: LabelledRows, name: str) -> list[Any]:
    """A metadata column of the rows."""
    if name not in rows.metadata:
        raise ValueError(f"the rows have no metadata column {name!r}. Their columns are: {', '.join(rows.metadata) or 'none'}")
    return rows.metadata[name]


def predictor(model: Any) -> Callable[[LabelledRows, np.ndarray], PredictResult]:
    """Predict a matrix with a fitted estimator, or with what :func:`nirs4all.predict` accepts.

    The matrix can differ from the spectra of its rows, which give the names.
    """
    fitted = model if isinstance(model, core.NativePipeline) else core_model(model)
    if isinstance(fitted, (core.NativePipeline, core.FittedModel)):
        return lambda rows, X: predict_on_core(fitted, rows.with_X(X).record(), {})
    if not hasattr(model, "predict"):
        raise ValueError("Give a fitted estimator, the result of nirs4all.run, one of its rows, or the `.n4a` file of result.export")

    def ask(rows: LabelledRows, X: np.ndarray) -> PredictResult:
        classes = getattr(model, "classes_", None)
        given = {"sample_ids": rows.sample_ids, "numbered_rows": not rows.named, "metadata": rows.metadata, "groups": None if rows.groups is None else rows.metadata[rows.groups]}
        answer = core.SklearnHost.call_rows(model, "predict", [X], given)
        if isinstance(answer, PredictResult):
            if answer.sample_ids not in (None, rows.sample_ids):
                raise ValueError("the predictor gives other sample_ids than the rows, or another order")
            return answer
        scores = core.SklearnHost.call_rows(model, "predict_proba", [X], given) if classes is not None and hasattr(model, "predict_proba") else None
        return PredictResult(y_pred=answer, y_proba=scores, class_names=None if classes is None else list(classes))

    return ask


def names(value: str | Sequence[str]) -> list[str]:
    """One name or several names, as a list."""
    return [value] if isinstance(value, str) else list(value)
