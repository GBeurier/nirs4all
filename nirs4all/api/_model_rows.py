"""Labelled rows, and the predictions of a model for them, for the calibration and the robustness report."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from nirs4all.api.result import PredictResult, RunResult, _matching_sample_ids, _prediction_row_ids
from nirs4all.data.bands import matrix_bands
from nirs4all.data.config import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.dagml.target_capture import with_measured_targets

if TYPE_CHECKING:
    from nirs4all_core import NativePipeline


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

    def take_bands_of(self, run: NativePipeline) -> None:
        """Keep the columns that hold the bands of a run of Core, in its order."""
        from nirs4all_core import training_columns

        from nirs4all.api.core_run import take_columns

        if self.bands is not None:
            columns = training_columns(self.bands, run)
            self.X = np.concatenate([block[:, kept] for block, kept in zip(self._blocks(self.bands), columns, strict=True)], axis=1)
            self.bands = [take_columns(source, kept) for source, kept in zip(self.bands, columns, strict=True)]

    def read_numbers(self) -> None:
        """For a regression: the numbers of text targets. A cell that is not a number has no measured value."""
        if self.spectro is not None and self.y.dtype.kind in "OUS":
            self.y = _column_of(with_measured_targets(self.spectro).y(self.selector, include_augmented=False))

    def record(self) -> dict[str, Any]:
        """The same rows as a public dataset record, which Core reads."""
        from nirs4all_io.public_dataset import dataset

        from nirs4all.api.core_run import bands_of

        rows = self.sample_ids
        if len(set(rows)) < len(rows):
            rows = [f"row{at}" for at in range(len(rows))]
        sources = {"spectra": self.X} if self.bands is None else {source["name"]: block for source, block in zip(self.bands, self._blocks(self.bands), strict=True)}
        made = dataset(sources, sample_ids=rows, origin_ids=self.sample_ids, y=self.y, metadata=self.metadata or None,
                       representations=dict.fromkeys(sources, "tabular_numeric"), **bands_of(self.bands or []))
        return cast(dict[str, Any], made.to_dict())


def labelled_rows(data: Any, selector: Mapping[str, Any] | None = None, unnamed: str = "sample") -> LabelledRows:
    """Read ``(X, y)``, a mapping with ``X``, ``y``, ``sample_ids`` and ``metadata``, or the selected rows of a dataset.

    The name of a sample is the one that a run gives to it, so that the training samples of a model are found.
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
    from nirs4all.api.core_run import source_bands
    from nirs4all.pipeline.dagml.identity import mint_identity

    if not isinstance(data, SpectroDataset):
        configs = data if isinstance(data, DatasetConfigs) else DatasetConfigs(data)
        if len(configs.configs) != 1:
            raise ValueError("give exactly one dataset")
        data = configs.get_dataset_at(0)
    chosen = dict(selector or {})
    # Whole numbers and text are read as they were measured, not as label numbers.
    y = np.asarray(with_measured_targets(data).y({**chosen, "y": "raw"}, include_augmented=False))
    if y.shape[0] == 0:
        partitions = sorted(map(str, set(data.index_column("partition", {}))))
        raise ValueError(f"No sample matches the selector {chosen}. The partitions of this dataset are: {', '.join(partitions)}.")
    X = np.asarray(data.x(chosen, layout="2d", concat_source=True, include_augmented=False), dtype=float)
    pairs = zip(data.index_column("sample", chosen), data.index_column("origin", chosen), strict=True)
    names = {row.sample_int: row.sample_id for row in mint_identity(data).identities}
    frame = data.metadata(chosen, include_augmented=False)
    metadata = {name: frame[name].to_list() for name in frame.columns}
    return LabelledRows(X, _column_of(y), [names[sample] for sample, origin in pairs if sample == origin], metadata, data, chosen, data.repetition or data.specimen_column,
                        bands=source_bands(data, new_rows=True))


def _column_of(y: np.ndarray) -> np.ndarray:
    return y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y


def _is_record(data: Any) -> bool:
    """A public dataset record holds the names that its author gave."""
    return isinstance(data, Mapping) and "schema" in data


def core_run_of(model: Any) -> NativePipeline | None:
    """The run of Core that made this model, which knows its training samples. A result, its rows and its file name it."""
    from nirs4all_core import NativePipeline

    from nirs4all.api.core_model import core_model

    run = model if isinstance(model, NativePipeline) else core_model(model)
    return run if isinstance(run, NativePipeline) else None


def named_rows(run: NativePipeline, data: Any, selector: Mapping[str, Any] | None = None) -> LabelledRows | Mapping[str, Any] | None:
    """Rows under the names that a run of Core has for its samples, or None when these names cannot be compared.

    A run on rows without names numbers them. Such numbers mean something for the same dataset only.
    """
    if _is_record(data):
        return cast(Mapping[str, Any], data)
    from nirs4all_io import is_row_number

    from nirs4all.api import core_run

    rows, trained = labelled_rows(data, selector), core_run.training_samples(run)
    if rows.spectro is None:
        return rows if rows.named and not all(is_row_number(name) for name in trained) else None
    spectro = rows.spectro
    known = core_run.names_in(run, spectro)
    if known is None:
        return None

    def of_the_run(selector: dict[str, Any]) -> list[str]:
        pairs = zip(spectro.index_column("sample", selector), spectro.index_column("origin", selector), strict=True)
        return [known[sample] for sample, origin in pairs if sample == origin]

    if trained <= set(known.values()):
        rows.trained = {name for name, own in zip(labelled_rows(spectro).sample_ids, of_the_run({}), strict=True) if own in trained}
    rows.sample_ids = of_the_run(rows.selector)
    return rows


def training_units(rows: LabelledRows, trained: set[str] | None, unit: str | None) -> list[str] | None:
    """The units of the training samples that are in the dataset of these rows, or None when nobody can know them."""
    if unit is None or trained is None or rows.spectro is None:
        return None
    whole = labelled_rows(rows.spectro)
    if not trained <= set(whole.sample_ids):
        return None
    return sorted({str(value) for sample, value in zip(whole.sample_ids, metadata_column(whole, unit), strict=True) if sample in trained})


def metadata_column(rows: LabelledRows, name: str) -> list[Any]:
    """A metadata column of the rows."""
    if name not in rows.metadata:
        raise ValueError(f"the rows have no metadata column {name!r}. Their columns are: {', '.join(rows.metadata) or 'none'}")
    return rows.metadata[name]


def predictor(model: Any, workspace_path: str | Path | None = None) -> Callable[[LabelledRows, np.ndarray], PredictResult]:
    """Predict a matrix with an estimator, a run result, a ``.n4a`` file, or the chain of a workspace.

    The matrix can differ from the spectra of its rows: these give the names and the wavelengths.
    """
    import nirs4all_core as core

    if isinstance(model, core.NativePipeline):
        model = core.RunResult(model)
    if hasattr(model, "predict") and not isinstance(model, (RunResult, core.RunResult, core.FittedModel)):
        from nirs4all.pipeline.dagml.pipeline_objective import _predict_with_optional_identity

        def ask(rows: LabelledRows, X: np.ndarray) -> PredictResult:
            classes = getattr(model, "classes_", None)
            scores = model.predict_proba(X) if classes is not None and hasattr(model, "predict_proba") else None
            values = _predict_with_optional_identity(model, X, sample_ids=rows.sample_ids, metadata=rows.metadata or None)
            return PredictResult(y_pred=np.asarray(values), y_proba=scores, class_names=None if classes is None else list(classes))
        return ask

    def replay(rows: LabelledRows, X: np.ndarray) -> PredictResult:
        from nirs4all.api import core_model
        from nirs4all.api.predict import predict

        if rows.bands is not None and (fitted := core_model.core_model(model)) is not None:
            return core_model.predict(fitted, replace(rows, X=X).record(), {})
        chain = isinstance(model, str) and workspace_path is not None and not model.endswith(".n4a")
        with nullcontext() if rows.spectro is None else matrix_bands(rows.spectro):
            result = predict(**({"chain_id": model} if chain else {"model": model}), data={"X": X, "sample_ids": rows.sample_ids},
                             workspace_path=workspace_path, verbose=0)
        _matching_sample_ids(rows.sample_ids, _prediction_row_ids(result))
        return result
    return replay


_GENERATED = re.compile(r"(?:n4a\.)?[0-9a-f]{64}(?=\.s\d+$)")


def comparable(known: set[str] | None, *cohorts: LabelledRows) -> set[str] | None:
    """The training samples ``known``, or ``None`` when they cannot be compared with the names of these rows.

    A run on rows without names gives them names of its own, which are those of the same dataset only.
    """
    def sources(group: Iterable[str]) -> set[str]:
        return {found[0] if (found := _GENERATED.match(name)) else "" for name in group}

    if known is None or not all(rows.named and sources(rows.sample_ids) <= sources(known) for rows in cohorts):
        return None
    return known


def training_samples(model: Any, workspace_path: str | Path | None = None) -> set[str] | None:
    """The samples that fitted or selected the model, or ``None`` when it does not record them, like an estimator or a file."""
    from nirs4all.data.predictions import Predictions

    predictions, chain_id = None, model if isinstance(model, str) else None
    if isinstance(model, RunResult):
        predictions, model = model.predictions, model.best
    if isinstance(model, Mapping):
        chain_id, workspace_path = model.get("chain_id"), workspace_path or model.get("workspace_path")
    if not isinstance(predictions, Predictions) and workspace_path is not None and (Path(workspace_path) / "catalog.sqlite").exists():
        predictions = Predictions.from_workspace(workspace_path)
    if not chain_id or not isinstance(predictions, Predictions):
        return None
    return {
        str(sample)
        for row in predictions.filter_predictions(load_arrays=True)
        if row.get("chain_id") == chain_id and row["partition"] in {"train", "val"} and not _shows_test_rows(row)
        for sample in (row.get("metadata") or {}).get("physical_sample_id") or ()
    } or None


def _shows_test_rows(row: Mapping[str, Any]) -> bool:
    """Without a splitter, the test rows are also stored as ``val``. A model that nothing chose has not used them."""
    evaluation = (row.get("result_metadata") or {}).get("evaluation") or {}
    return row["partition"] == "val" and row.get("refit_context") == "full_train" and evaluation.get("test_only_measures") is True


def names(value: str | Sequence[str]) -> list[str]:
    """One name or several names, as a list."""
    return [value] if isinstance(value, str) else list(value)
