"""Labelled rows, and the predictions of a model for them, for the calibration and the robustness report."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import nirs4all_core as core
import numpy as np
import pandas as pd
from nirs4all_io import is_row_number
from nirs4all_io.public_dataset import dataset
from sklearn.pipeline import Pipeline

from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.inputs import read_dataset

from .core_model import core_model
from .core_model import predict as predict_on_core
from .core_run import bands_of, names_in, sample_names, source_bands, take_columns, training_samples
from .results import PredictResult


@dataclass
class LabelledRows:
    """Spectra with their targets, the name of the sample of each row, and metadata columns."""

    X: np.ndarray
    y: np.ndarray
    sample_ids: list[str]
    metadata: dict[str, list[Any]] = field(default_factory=dict)
    spectro: SpectroDataset | None = None
    selector: dict[str, Any] = field(default_factory=dict)
    unit: str | None = None
    """The column that names the physical sample of each row, when the dataset declares repeated scans."""
    trained: set[str] | None = None
    """The samples of ``spectro`` that trained a run of Core, or None when some of them are not in this dataset."""
    named: bool = True
    """False when the names are only row numbers, which say nothing about the samples of another set."""
    bands: list[dict[str, Any]] | None = None
    """The sources of ``spectro`` in the columns of ``X``, without their values (see ``core_run.source_bands``)."""

    def _blocks(self, described: list[dict[str, Any]]) -> list[np.ndarray]:
        """The columns of each source."""
        return np.split(self.X, np.cumsum([source["shape"][1] for source in described])[:-1], axis=1)

    def take_bands_of(self, run: core.NativePipeline) -> None:
        """Keep the columns that hold the bands of a run of Core, in its order."""
        if self.bands is not None:
            columns = core.training_columns(self.bands, run)
            self.X = np.concatenate([block[:, kept] for block, kept in zip(self._blocks(self.bands), columns, strict=True)], axis=1)
            self.bands = [take_columns(source, kept) for source, kept in zip(self.bands, columns, strict=True)]

    def read_numbers(self) -> None:
        """For a regression: the numbers of text targets. A cell that is not a number has no measured value."""
        if self.y.dtype.kind in "OUS":
            self.y = pd.to_numeric(pd.Series(self.y.ravel()), errors="coerce").to_numpy(dtype=float).reshape(self.y.shape)

    def record(self) -> dict[str, Any]:
        """The same rows as a public dataset record, which Core reads."""
        rows = self.sample_ids
        if len(set(rows)) < len(rows):
            rows = [f"row{at}" for at in range(len(rows))]
        sources = {"spectra": self.X} if self.bands is None else {source["name"]: block for source, block in zip(self.bands, self._blocks(self.bands), strict=True)}
        made = dataset(sources, sample_ids=rows, origin_ids=self.sample_ids, y=self.y, metadata=self.metadata or None,
                       representations=dict.fromkeys(sources, "tabular_numeric"), **bands_of(self.bands or []))
        return cast(dict[str, Any], made.to_dict())


def labelled_rows(data: Any, selector: Mapping[str, Any] | None = None, unnamed: str = "sample") -> LabelledRows:
    """Read ``(X, y)``, a mapping with ``X``, ``y``, ``sample_ids`` and ``metadata``, or the selected rows of a dataset.

    Rows without names are ``unnamed`` and their number: give another word to rows of another set.
    """
    if isinstance(data, tuple):
        data = dict(zip(("X", "y", "sample_ids", "metadata"), data, strict=False))
    if isinstance(data, Mapping) and "X" in data:
        if unknown := sorted(set(data) - {"X", "y", "sample_ids", "metadata"}):
            raise ValueError(f"labelled rows accept X, y, sample_ids and metadata, not {', '.join(map(str, unknown))}")
        if data.get("y") is None:
            raise ValueError("labelled rows need their measured targets in y")
        X, y = np.asarray(data["X"], dtype=float), np.asarray(data["y"])
        names = data.get("sample_ids")
        ids = [f"{unnamed}{at}" for at in range(len(X))] if names is None else [str(name) for name in names]
        metadata = {str(name): np.asarray(cells).tolist() for name, cells in dict(data.get("metadata") or {}).items()}
        return LabelledRows(X, _column_of(y), ids, metadata, named=names is not None)
    if isinstance(data, DatasetConfigs) and len(data.configs) != 1:
        raise ValueError("give exactly one dataset")
    data, chosen = read_dataset(data), dict(selector or {})
    # Whole numbers and text are read as they were measured, not as label numbers.
    y = np.asarray(data.y({**chosen, "y": "raw"}, include_augmented=False))
    if y.shape[0] == 0:
        partitions = sorted(map(str, set(data.index_column("partition", {}))))
        raise ValueError(f"No sample matches the selector {chosen}. The partitions of this dataset are: {', '.join(partitions)}.")
    X = np.asarray(data.x(chosen, layout="2d", concat_source=True, include_augmented=False), dtype=float)
    names, named = sample_names(data)
    frame = data.metadata(chosen, include_augmented=False)
    metadata = {name: frame[name].to_list() for name in frame.columns}
    return LabelledRows(X, _column_of(y), [names[sample] for sample in _samples(data, chosen)], metadata, data, chosen, data.repetition or data.specimen_column, named=named,
                        bands=source_bands(data, new_rows=True))


def _samples(data: SpectroDataset, selector: dict[str, Any]) -> list[int]:
    """The numbers of the selected samples, without the copies of an augmentation."""
    return [sample for sample, origin in zip(data.index_column("sample", selector), data.index_column("origin", selector), strict=True) if sample == origin]


def _column_of(y: np.ndarray) -> np.ndarray:
    return y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y


def core_run_of(model: Any) -> core.NativePipeline | None:
    """The run of Core that made this model, which knows its training samples. A result, its rows and its file name it."""
    run = model if isinstance(model, core.NativePipeline) else core_model(model)
    return run if isinstance(run, core.NativePipeline) else None


def named_rows(run: core.NativePipeline, data: Any, selector: Mapping[str, Any] | None = None) -> LabelledRows | Mapping[str, Any] | None:
    """Rows under the names that a run of Core has for its samples, or None when these names cannot be compared.

    A run on rows without names numbers them. Such numbers mean something for the same dataset only.
    """
    if isinstance(data, Mapping) and "schema" in data:  # A public dataset record holds the names that its author gave.
        return data
    rows, trained = labelled_rows(data, selector), training_samples(run)
    if rows.spectro is None:
        return rows if rows.named and not all(is_row_number(name) for name in trained) else None
    known = names_in(run, rows.spectro)
    if known is None:
        return None
    if trained <= set(known.values()):
        rows.trained = trained
    rows.sample_ids = [known[sample] for sample in _samples(rows.spectro, rows.selector)]
    return rows


def training_units(rows: LabelledRows, unit: str | None) -> list[str] | None:
    """The units of the training samples that are in the dataset of these rows, or None when nobody can know them."""
    if unit is None or rows.trained is None or rows.spectro is None:
        return None
    whole = labelled_rows(rows.spectro)
    return sorted({str(value) for sample, value in zip(whole.sample_ids, metadata_column(whole, unit), strict=True) if sample in rows.trained})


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
        return lambda rows, X: predict_on_core(fitted, X if rows.bands is None else replace(rows, X=X).record(), {})
    if not hasattr(model, "predict"):
        raise ValueError("Give a fitted estimator, the result of nirs4all.run, one of its rows, or the `.n4a` file of result.export")
    last = model
    while hasattr(last, "steps"):  # A `Pipeline` gives these inputs to its last step.
        last = last.steps[-1][1]
    named = set(inspect.signature(last.predict).parameters) & {"sample_ids", "metadata"}

    def ask(rows: LabelledRows, X: np.ndarray) -> PredictResult:
        classes = getattr(model, "classes_", None)
        scores = model.predict_proba(X) if classes is not None and hasattr(model, "predict_proba") else None
        given = {"sample_ids": rows.sample_ids, "metadata": rows.metadata or None}
        return PredictResult(y_pred=model.predict(X, **{name: given[name] for name in named}), y_proba=scores, class_names=None if classes is None else list(classes))

    return ask


def names(value: str | Sequence[str]) -> list[str]:
    """One name or several names, as a list."""
    return [value] if isinstance(value, str) else list(value)
