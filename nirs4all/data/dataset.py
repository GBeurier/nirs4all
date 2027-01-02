"""The rows of a dataset in NumPy: spectra by source, targets, metadata, partitions and folds.

A `SpectroDataset` holds what a dataset of `nirs4all_io` holds, and nothing that a run computes. A run reads it as that
dataset (see `SpectroDataset.declared`). The rules that every language needs, as the numbers of the classes or the unit
of the bands, are those of `nirs4all_io`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from functools import cached_property
from typing import Any, Literal

import nirs4all_io as nio
import numpy as np
import pandas as pd
from nirs4all_io._adapter import target_names
from nirs4all_io._adapter import target_table as given_targets
from nirs4all_io.frame import Answer, read_frame, write_message

from nirs4all.core.logging import get_logger
from nirs4all.core.task_type import IO_TASKS, TaskType
from nirs4all.data.signal_type import SignalType, SignalTypeInput, _signal, normalize_signal_type

logger = get_logger(__name__)

Selector = Mapping[str, Any]
#: What a user declared about the rows of a dataset, and the matrix of each source.
Rows = tuple[nio.DatasetView, list[np.ndarray]]


def real_array(values: Any) -> np.ndarray:
    """The values as numbers in double precision. A conversion of NumPy would drop the imaginary parts."""
    if isinstance(values, pd.DataFrame):
        nio.check_features(values)
        return values.to_numpy(dtype=float, na_value=np.nan)
    if np.iscomplexobj(values):
        raise ValueError("The samples have real numbers, and not complex ones: give np.abs(X), X.real, or both parts as columns.")
    if np.ma.isMaskedArray(values):
        return np.ma.filled(values.astype(float), np.nan)
    if isinstance(values, np.ndarray) and values.dtype == object:
        values = np.where(pd.isna(values), np.nan, values)
    return np.asarray(values, dtype=float)


def matrices_of(data: Any) -> list[np.ndarray]:
    """The matrix of each source, from one matrix or from a list with one for each source."""
    data = nio.as_matrix(data)
    blocks = [real_array(block) for block in (data if isinstance(data, (list, tuple)) else [data])]
    if not blocks or any(block.ndim != 2 for block in blocks):
        raise ValueError(f"The samples are a matrix of rows and columns for each source, and not arrays of shape {[block.shape for block in blocks]}")
    return blocks


def sources_of(tables: Sequence[Any], names: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """Pass table labels separately from the bands the user gives."""
    return [
        {"name": str(names[i]) if names else None, "columns": nio.column_names(table), "counted": nio.counted_columns(table)}
        for i, table in enumerate(tables)
    ]


def _bands(values: Any) -> Any:
    if isinstance(values, (pd.Index, np.ndarray, np.generic)):
        return values.tolist()
    return [_bands(value) for value in values] if isinstance(values, (list, tuple)) else values


class SpectroDataset:
    """Spectra with their targets and metadata, for `nirs4all.run` and for reading.

    Row i of the targets and of the metadata belongs to row i of the samples, in the order in which they were added.
    The number of a row is its place in that order, and its sample id when the user gives none.

    A selector names the rows to read: `{"partition": "train"}`, `{"sample": [0, 4]}`, or a metadata column or a tag with
    a value or a list of values, as `{"site": ["A", "B"]}`. A column of numbers also takes `"> 0.5"` and `"0.3..0.7"`, with
    both ends, `"0.3.."` or `"..0.7"`, and any column takes a function of one value. A row without a value meets no
    condition. Several entries select the rows that match all of them.

    Examples:
        >>> dataset = SpectroDataset("wheat")
        >>> dataset.add_samples(X_train, {"partition": "train"}, wavelengths=wavelengths, unit="nm")
        >>> dataset.add_targets(y_train)
        >>> X, y = dataset.x({"partition": "train"}), dataset.y({"partition": "train"})
    """

    def __init__(self, name: str = "Unknown_dataset"):
        self._view = nio.DatasetView()
        self.source_ids: list[str] = []
        self._x: list[np.ndarray] = []
        self._raw: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._metadata = pd.DataFrame()
        #: The warnings of the changes.
        self._told = ""
        self.operands: Mapping[str, Any] | None = None
        self.name = name

    def __getstate__(self) -> dict[str, Any]:
        """The dataset without what it can make again."""
        return {name: value for name, value in vars(self).items() if name not in ("_summary", "_declared")}

    @property
    def name(self) -> str:
        """The name of the dataset in the run."""
        return self._summary["name"]

    @name.setter
    def name(self, value: str) -> None:
        self._change("declare", name=value)

    @property
    def target_names(self) -> list[str]:
        """The names given to the targets, in column order."""
        return self._summary["target_names"]

    @target_names.setter
    def target_names(self, names: list[str]) -> None:
        self._change("declare", target_names=names)

    @cached_property
    def _summary(self) -> dict[str, Any]:
        answer = self._ask("summary")
        folds = [[answer.cells(f"fold.{number}.{part}") for part in ("train", "validation")] for number in range(len(answer.record["folds"]))]
        return {**answer.record, "folds": folds}

    def _ask(self, question: str, columns: Mapping[str, Any] | None = None, **options: Any) -> Answer:
        """The answer of IO to a question about the rows. The lists of the options are `columns`."""
        return read_frame(self._view.ask(question, write_message(options, columns)))

    def _change(self, operation: str, columns: Mapping[str, Any] | None = None, **options: Any) -> Answer:
        answer = read_frame(self._view.change(operation, write_message(options, columns)))
        for made in ("_summary", "_declared"):
            self.__dict__.pop(made, None)
        for key in ("warning", "earlier"):
            if text := answer.record.get(key):
                self._told += text
                if operation == "declare" and "repetition" in options:
                    logger.warning(text)
                else:
                    warnings.warn(text, UserWarning, stacklevel=3)
        if targets := [answer.columns[name] for name in target_names(answer)]:
            self._y = np.array(targets, dtype=float).T
        return answer

    def _selector(self, selector: Selector | None) -> dict[str, Any]:
        given = dict(selector or {})
        for key, value in given.items():
            if callable(value):
                column = self._ask("selector_cells", name=key)
                cells = self._metadata[key].iloc[column.columns["position"]] if "position" in column.columns else column.cells("values")
                given[key] = nio.metadata_cells([cell for cell in cells if value(cell)])
            elif isinstance(value, (list, tuple, set, np.ndarray, range)):
                given[key] = nio.metadata_cells(list(value))
            else:
                given[key] = nio.metadata_cells([value])[0]
        return given

    def _chosen(self, selector: Selector | None) -> tuple[dict[str, Any], dict[str, Any]]:
        """A selector for IO: the fields with one value, and the lists as columns."""
        given = self._selector(selector)
        lists = {f"selector.{key}": value for key, value in given.items() if isinstance(value, list)}
        return {key: value for key, value in given.items() if not isinstance(value, list)}, lists

    def _indices(self, kind: str, selector: Selector | None, include_augmented: bool) -> np.ndarray:
        fields, lists = self._chosen(selector)
        return np.frombuffer(self._view.indices(kind, write_message({"selector": fields, "include_augmented": include_augmented}, lists)), dtype=np.intp)

    def rows(self, selector: Selector | None = None, include_augmented: bool = True) -> pd.DataFrame:
        """Positions, sample ids, partitions, origins and augmentations, in the order of x."""
        fields, lists = self._chosen(selector)
        answer = self._ask("rows", lists, selector=fields, include_augmented=include_augmented)
        return pd.DataFrame({name: answer.cells(name) for name in ("position", "sample", "partition", "origin", "augmentation")})

    # Samples

    def add_samples(
        self, X: Any, indexes: Mapping[str, Any] | None = None, wavelengths: Sequence[Any] | None = None, unit: str | Sequence[str | None] | None = None,
        feature_names: Sequence[Any] | None = None,
    ) -> None:
        """Add rows after the others.

        Args:
            X: One matrix, or a list or mapping with one matrix for each source. Every matrix has the same rows.
            indexes: `partition`, one name or one for each row (default "train"), and `sample`, the ids of the rows.
            wavelengths: The positions of the columns, or a list with those of each source.
            unit: The unit of the wavelengths or of the names of the bands, "nm" or "cm-1", or one for each source. In a list, None marks a
                source whose columns have names. By default the unit that the names write, and "nm" for wavelengths.
                Names that are bare numbers have no unit.
            feature_names: The names of the columns in place of wavelengths, or a list with those of each source.
        """
        given = dict(indexes or {})
        columns = {}
        if "sample" in given:
            columns["sample"] = nio.metadata_cells(list(given.pop("sample")))
        if "partition" in given and not isinstance(given["partition"], str):
            columns["partition"] = list(map(str, given.pop("partition")))
        self._append("add_samples", X, columns, feature_names=_bands(feature_names), wavelengths=_bands(wavelengths), unit=unit, **given)

    def _append(self, operation: str, data: Any, columns: dict[str, Any], **options: Any) -> list[Any]:
        """Apply the source and column order of IO to the new matrices."""
        named = list(data) if isinstance(data, Mapping) else []
        data = list(data.values()) if named else nio.as_matrix(data)
        tables = data if isinstance(data, (list, tuple)) else [data]
        if operation == "augment_samples":
            blocks = [real_array(table) for table in tables]
            blocks = [block[:, 0] if block.ndim == 3 and block.shape[1] == 1 else block for block in blocks]
        else:
            blocks = matrices_of(data)
        sources = sources_of(tables, named)
        if named and self._x:
            options["current_names"] = [self.source_name(i) for i in range(len(self._x))]
        answer = self._change(operation, columns, shapes=[block.shape for block in blocks], sources=sources, **options)
        if not self._x:
            self._x = [block.copy() for block in blocks]
            if named:
                self.source_ids = list(map(str, named))
        else:
            for i, place in enumerate(answer.record["order"]):
                block = blocks[place["source"]]
                if place["columns"] is not None:
                    block = block[:, place["columns"]]
                self._x[i] = np.concatenate((self._x[i], block))
        return answer.cells("sample")

    def augment_samples(self, X: Any, augmentation: str, selector: Selector | None = None, count: int | Sequence[int] = 1, *, processings: str | Sequence[str] = "raw") -> list[Any]:
        """Add rows that are copies of other rows. A copy has the target and the metadata of its row, and only trains.

        Args:
            X: The spectra of the copies, for the first selected row, then for the second one, and so on. A list has one matrix for each source.
            processings: One name. A dataset has one matrix for each source, so there is no second processing.
            augmentation: The name of the augmentation.
            selector: The rows that are copied (default: all).
            count: The number of copies of each row, or one number for each row.

        Returns:
            The ids of the new rows.
        """
        if not isinstance(processings, str) and len(processings) > 1:
            raise ValueError(f"`augment_samples` takes the spectra of one processing, and not {list(processings)}")
        fields, columns = self._chosen(selector)
        options: dict[str, Any] = {"selector": fields, "augmentation": augmentation}
        if np.ndim(count):
            columns["count"] = np.asarray(count)
        else:
            options["count"] = count
        return self._append("augment_samples", X, columns, **options)

    @property
    def copied_rows(self) -> np.ndarray:
        """The place of the row that each copy copies. The copies are the last rows."""
        return self._ask("copies").columns["copies"].astype(int)

    def index_column(self, col: str, filter: Selector | None = None) -> list[Any]:
        """The `sample` id, `partition`, `origin` or `augmentation` of the rows. The origin of a copy is the id of the row that it copies."""
        fields, lists = self._chosen(filter)
        return self._ask("index_column", lists, name=col, selector=fields).cells("values")

    # Spectra

    def x(self, selector: Selector | None = None, include_augmented: bool = True, *, layout: Literal["2d"] = "2d", concat_source: bool = True) -> np.ndarray | list[np.ndarray]:
        """The spectra of the selected rows, then those of their copies.

        Args:
            selector: The rows (default: all).
            layout: "2d", one row for each sample.
            concat_source: Join the sources side by side. False gives a list when there are several.
            include_augmented: Add the copies of the selected rows.
        """
        if not isinstance(include_augmented, (bool, np.bool_)):
            raise TypeError('include_augmented must be boolean. Write x(selector, layout="2d").')
        return self._spectra(self._indices("x", selector, include_augmented), layout, concat_source)

    def x_rows(self, sample_ids: Sequence[Any], layout: Literal["2d"] = "2d", concat_source: bool = True) -> np.ndarray | list[np.ndarray]:
        """The spectra of the rows with these sample ids, in this order. A copy is a row as the others."""
        ids = [sample_ids] if isinstance(sample_ids, (str, int, np.integer)) else list(sample_ids)
        rows = np.frombuffer(self._view.indices("places", write_message({}, {"sample": nio.metadata_cells(ids)})), dtype=np.intp)
        return self._spectra(rows, layout, concat_source)

    def _spectra(self, rows: np.ndarray, layout: str, joined: bool) -> np.ndarray | list[np.ndarray]:
        if layout != "2d":
            raise ValueError(f"layout {layout!r} is not supported: a dataset has one matrix for each source. Read '2d' and reshape it.")
        if not self._x:
            raise ValueError("No features available: add samples first")
        blocks = [x[rows] for x in self._x]
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=1) if joined else blocks

    @property
    def num_samples(self) -> int:
        """The number of rows, copies included."""
        return self._summary["num_samples"]

    @property
    def n_sources(self) -> int:
        """The number of sources."""
        return self._summary["n_sources"]

    def features_sources(self) -> int:
        """The number of sources."""
        return self.n_sources

    @property
    def num_features(self) -> int | list[int]:
        """The number of columns, or those of each source."""
        return self._summary["num_features"]

    def _source(self, src: int) -> int:
        if not 0 <= src < len(self._x):
            raise IndexError(f"The dataset has {len(self._x)} sources, and no source {src}")
        return src

    def headers(self, src: int) -> list[str] | None:
        """The names of the columns of a source, or None when nobody gave them."""
        return self._ask("source", src=self._source(src)).record["headers"]

    def header_unit(self, src: int = 0) -> str | None:
        """The declared unit of the headers, "nm" or "cm-1", or None when nobody declared one."""
        return self._ask("source", src=self._source(src)).record["unit"]

    def bands(self, unit: str | None = None, src: int = 0) -> np.ndarray:
        """The band positions in nm, cm-1 or the declared unit."""
        try:
            return self._ask("bands", src=self._source(src), unit=unit).columns["bands"].copy()
        except ValueError as error:
            raise ValueError(f"Dataset {self.name!r}: {error}") from None

    def signal_type(self, src: int = 0, redetect: bool = False) -> SignalType:
        """The signal of a source: the one that the user gave, or the one that its values look like."""
        if redetect:
            return self.detect_signal_type(src, force_redetect=True)[0]
        frame = self._view.ask("signal", write_message({"src": self._source(src)}))
        info = read_frame(frame)
        if info.record["detect"]:
            signal, _, _ = _signal(self._x[src][info.columns["position"]], frame)
            self._change("declare", src=src, signal_type=str(signal), forced=False)
            return signal
        return normalize_signal_type(info.record["signal"])

    @property
    def signal_types(self) -> list[SignalType]:
        """The signal of each source."""
        return [self.signal_type(src) for src in range(len(self._x))]

    def set_signal_type(self, signal_type: SignalTypeInput, src: int = 0, forced: bool = True) -> None:
        """Declare the signal of a source, as "absorbance" or "reflectance%". A forced one is never detected again."""
        self._change("declare", src=self._source(src), signal_type=str(signal_type), forced=forced)

    def detect_signal_type(self, src: int = 0, force_redetect: bool = False) -> tuple[SignalType, float, str]:
        """The signal, a confidence from 0 to 1 and the reason. A declared signal is kept, unless `force_redetect`."""
        frame = self._view.ask("signal", write_message({"src": self._source(src), "detect": True, "redetect": force_redetect}))
        info = read_frame(frame)
        if not info.record["detect"]:
            return normalize_signal_type(info.record["signal"]), info.record["confidence"], info.record["reason"]
        return _signal(self._x[src][info.columns["position"]], frame)

    # Targets

    def add_targets(self, values: Any) -> None:
        """Add targets after the others, one row for each sample and one column for each target.

        A text names a class. None, NaN and an empty text are a missing target.
        """
        table = target_table(values)
        if not table.size:
            return
        answer = self._change("add_targets", _target_lists(table), target_names=nio.column_names(values), counted_targets=nio.counted_columns(values))
        if (order := answer.record["order"]) is not None:
            table = table[:, order]
        known = self._raw
        if known is not None:
            table = np.concatenate([known.astype(object), table.astype(object)] if object in (known.dtype, table.dtype) else [known, table])
        self._raw = table

    def refuse_missing_targets(self) -> None:
        """Refuse a text among measured targets, as the `na_policy` "abort" of a file asks, instead of reading it as a missing value."""
        self._change("declare", refuse_missing=True)

    def y(self, selector: Selector | None = None, include_augmented: bool = True) -> np.ndarray:
        """The targets of the selected rows, then those of their copies, with one column for each target.

        Classes are numbers from 0, in the order of the classes of the training. `{"y": "raw"}` in the selector gives the
        values of the user. Rows that got no target, as new samples, are left out.
        """
        rows = self._indices("y", selector, include_augmented)
        table = self._raw if dict(selector or {}).get("y") == "raw" else self._y
        return np.array([]) if table is None else table[rows]

    @property
    def task_type(self) -> TaskType | None:
        """The declared task, or the one of the targets."""
        task = self._summary["task_type"]
        if task == "classification":  # A file declares it without the number of classes.
            return TaskType.BINARY_CLASSIFICATION if self._summary["num_classes"] == 2 else TaskType.MULTICLASS_CLASSIFICATION
        return IO_TASKS.get(task)

    @property
    def task_type_declared(self) -> bool:
        """Whether the user declared the task."""
        return self._summary["task_type_declared"]

    def set_task_type(self, task_type: str | TaskType, forced: bool = True) -> None:
        """Declare what the targets are: "regression", "binary", "multiclass" or "classification". Without `forced`, new targets decide again."""
        self._change("declare", task_type=str(task_type), forced=forced)

    @property
    def is_regression(self) -> bool:
        """Whether the targets are amounts."""
        return self.task_type == TaskType.REGRESSION

    @property
    def is_classification(self) -> bool:
        """Whether the targets are classes."""
        return self.task_type is not None and self.task_type.is_classification

    @property
    def num_classes(self) -> int:
        """The number of values of the first target."""
        count = self._summary["num_classes"]
        if count is None:
            raise ValueError("Cannot compute num_classes: no target data available")
        return count

    # Metadata

    def add_metadata(self, metadata: Any, headers: Sequence[str] | None = None) -> None:
        """Add metadata rows after the others, as named columns, a DataFrame or an array with the names of its columns in `headers`. None adds nothing."""
        if metadata is None:
            return
        if isinstance(metadata, Mapping):
            metadata = pd.DataFrame(metadata)
        if isinstance(metadata, pd.DataFrame):
            table = metadata.reset_index(drop=True).rename(columns=str)
        elif isinstance(metadata, np.ndarray):
            metadata = metadata.reshape(-1, 1) if metadata.ndim == 1 else metadata
            table = pd.DataFrame(metadata, columns=[f"meta_{column}" for column in range(metadata.shape[1])] if headers is None else list(map(str, headers)))
        else:
            raise ValueError(f"Unsupported data type: {type(metadata)}. Give named columns, a pandas DataFrame or a NumPy array")
        if table.columns.has_duplicates:
            raise ValueError(f"The metadata has two columns {table.columns[table.columns.duplicated()][0]!r}")
        if len(table):
            answer = self._change("add_metadata", {f"metadata.{name}": cells for name, cells in nio.typed_metadata(table).items()})
            if len(self._metadata):
                table = pd.concat([self._metadata.astype(object), table.astype(object)], ignore_index=True)
            self._metadata = table.apply(lambda col: _column(col, answer.cells(f"metadata.{col.name}"))) if len(table.columns) else table

    def add_metadata_column(self, column: str, values: Any) -> None:
        """Add a metadata column with one value for each row that has metadata."""
        cells = pd.Series(list(values))
        read = self._change("add_metadata_column", {"values": nio.metadata_cells(cells.tolist())}, column=column)
        self._metadata[column] = _column(cells, read.cells(f"metadata.{column}"))

    def update_metadata(self, column: str, values: Any, selector: Selector | None = None, include_augmented: bool = True) -> None:
        """Change a metadata column on the selected rows. A copy has the metadata of the row that it copies."""
        values = list(values)
        fields, lists = self._chosen(selector)
        read = self._change("update_metadata", {"values": nio.metadata_cells(values), **lists}, column=column, selector=fields, include_augmented=include_augmented)
        cells = self._metadata[column].astype(object)
        cells.iloc[read.columns["position"]] = values
        self._metadata[column] = _column(cells, read.cells(f"metadata.{column}"))

    def metadata(self, selector: Selector | None = None, include_augmented: bool = True, *, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """The metadata of the selected rows, then those of their copies, as a pandas DataFrame."""
        if not isinstance(include_augmented, (bool, np.bool_)):
            raise TypeError('include_augmented must be boolean. Write metadata(selector, columns=["site"]).')
        if missing := [name for name in columns or () if name not in self._metadata]:
            raise ValueError(f"Columns not found: {missing}")
        table = self._metadata if columns is None else self._metadata[list(dict.fromkeys(columns))]
        if table.empty:
            return pd.DataFrame()
        rows = self._indices("metadata", selector, include_augmented)
        if len(rows) and rows.max() >= len(table):
            return table.reindex(rows).reset_index(drop=True).apply(lambda col: _column(col, nio.metadata_cells(col.tolist())))
        return table.iloc[rows].reset_index(drop=True)

    def metadata_column(self, column: str, selector: Selector | None = None, include_augmented: bool = True) -> np.ndarray:
        """One metadata column of the selected rows."""
        self._metadata_cells(column)
        cells = self.metadata(selector, include_augmented, columns=[column])[column]
        return (pd.to_numeric(cells) if pd.api.types.infer_dtype(cells, skipna=True) == "integer" else cells).to_numpy()

    def metadata_numeric(
        self, column: str, selector: Selector | None = None, method: Literal["label", "onehot"] = "label", include_augmented: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """A metadata column as numbers, and how to read them.

        "label" gives the values of a column of numbers, or the place of each value in the sorted ones. "onehot" gives
        one column for each value. The values are those of the whole column, whatever the selected rows.
        """
        fields, lists = self._chosen(selector)
        answer = self._ask("metadata_numeric", lists, column=column, selector=fields, method=method, include_augmented=include_augmented)
        how = answer.record["how"]
        if how["method"] == "numeric":
            how["dtype"] = str(self.metadata_column(column, include_augmented=False).dtype)
        else:
            how["classes"] = answer.cells("classes")
        if method == "label":
            return answer.columns["values"].astype(float), how
        return np.column_stack([answer.columns[f"values.{number}"] for number in range(len(how["classes"]))]).astype(float), how

    def _metadata_cells(self, column: str) -> pd.Series:
        if self._metadata.empty:
            raise ValueError("No metadata available")
        if column not in self._metadata:
            raise ValueError(f"Column {column!r} not found. Available: {self.metadata_columns}")
        return self._metadata[column]

    @property
    def metadata_columns(self) -> list[str]:
        """The names of the metadata columns."""
        return list(self._metadata.columns)

    # Tags: marks that the user puts on rows. A run does not read them.

    @property
    def tags(self) -> list[str]:
        """The names of the tags."""
        return self._summary["tags"]

    def set_tag(self, name: str, sample_ids: Sequence[Any], values: Any) -> None:
        """Mark the rows with these sample ids, with one value or one for each row. The other rows of a new tag have None."""
        names = {"sample": nio.metadata_cells(list(sample_ids))}
        if np.ndim(values):
            self._change("set_tag", {**names, "values": nio.metadata_cells(list(values))}, name=name)
        else:
            self._change("set_tag", names, name=name, values=nio.metadata_cells([values])[0])

    def remove_tag(self, name: str) -> None:
        """Remove a tag from every row."""
        self._change("remove_tag", name=name)

    def get_tag(self, name: str, selector: Selector | None = None) -> np.ndarray:
        """The values of a tag on the selected rows."""
        fields, lists = self._chosen(selector)
        return np.array(self._ask("get_tag", lists, name=name, selector=fields).cells("values"))

    # What the rows share

    def set_folds(self, folds: Iterable[tuple[Any, Any] | Mapping[str, Any]]) -> None:
        """Give the folds of the cross-validation, as pairs of sample ids: those of the training, then those of the validation.

        A fold can also have a name and the number of its cross-validation, from 0, when a row is held out in several ones:
        `{"fold_id": "b1", "train_sample_ids": [...], "validation_sample_ids": [...], "metadata": {"repetition": 1}}`.
        """
        names, lists = _folds(folds)
        self._change("set_folds", lists, **names)

    @property
    def identity_columns(self) -> dict[str, str]:
        """The metadata columns with an identity: `sample_id`, `observation_id`, `group_id` and `repetition_id`."""
        return {role: column for role, column in self._summary["identity"].items() if column is not None}

    def set_identity_columns(self, *, sample_id: str | None = None, observation_id: str | None = None, group_id: str | None = None, repetition_id: str | None = None) -> None:
        """Say which metadata columns name the specimen, the row, the group and the scan of each row."""
        self._change("declare", identity={"sample_id": sample_id, "observation_id": observation_id, "group_id": group_id, "repetition_id": repetition_id})

    @property
    def groups_column(self) -> str | None:
        """The metadata column of the groups that every fold keeps whole: the `groups` given with arrays, or the `group_id`."""
        return self._summary["groups_column"]

    def set_independent_unit_ids(self, column: str | None) -> None:
        """Name the metadata column whose rows count once in the scores, as in `nirs4all_io.MultimodalDataset`. `set_repetition` only keeps rows together."""
        self._change("declare", independent_unit_ids=column)

    @property
    def repetition(self) -> str | None:
        """The metadata column that names the sample of each scan: the declared one, a `sample_id` with several scans, or the column
        of `aggregate`. The folds keep the scans of a sample together."""
        return self._summary["repetition"]

    def set_repetition(self, column: str | Literal[False] | None) -> None:
        """Name the metadata column whose equal values are scans of one sample. False refuses the one that `aggregate` gives."""
        self._change("declare", repetition=column)

    @property
    def repetition_groups(self) -> dict[Any, list[int]]:
        """The row numbers of each sample of the repetition column."""
        answer = self._ask("repetitions")
        rows: list[list[int]] = [[] for _ in answer.cells("key")]
        for row, group in enumerate(answer.cells("group")):
            rows[group].append(row)
        return dict(zip(answer.cells("key"), rows, strict=True))

    @property
    def repetition_stats(self) -> dict[str, Any]:
        """The number of samples of the repetition column, and how many scans they have."""
        return self._ask("repetitions").record["stats"]

    def set_aggregate(self, value: str | Literal[False] | None) -> None:
        """Join the predictions of the rows with the same value in a metadata column. False refuses the column that the repetition gives."""
        self._change("declare", aggregate_fields={"column": value})

    def set_aggregate_method(self, value: str | None) -> None:
        """Join the predictions with "mean", "median" or "vote"."""
        self._change("declare", aggregate_fields={"method": value})

    def set_aggregate_exclude_outliers(self, value: bool, threshold: float = 0.95) -> None:
        """Leave outliers out before the predictions are joined. The scores know the threshold 0.95 only."""
        self._change("declare", aggregate_fields={"exclude_outliers": value, "threshold": threshold})

    @property
    def folds(self) -> list[tuple[list[Any], list[Any]]]:
        """Training and validation sample ids."""
        return [(train, validation) for train, validation in self._summary["folds"]]

    def set_header_unit(self, unit: str, src: int = 0) -> None:
        """Declare the unit of a source's headers."""
        self._change("declare", src=self._source(src), header_unit=unit)

    def set_groups(self, column: str | None) -> None:
        """Name the column that folds keep together."""
        self._change("declare", groups=column)

    @property
    def independent_unit_ids(self) -> str | None:
        """The column of units that count once in the scores."""
        return self._summary["independent_unit_ids"]

    @property
    def aggregate(self) -> str | Literal[False] | None:
        """The declared column for joined predictions."""
        how = self.settings["aggregate"]
        return how.get("column") or None if how else how

    @property
    def aggregate_method(self) -> str | None:
        """How predictions are joined."""
        return (self.settings["aggregate"] or {}).get("method")

    @property
    def aggregate_exclude_outliers(self) -> bool:
        """Whether to leave outliers out."""
        return (self.settings["aggregate"] or {}).get("exclude_outliers", False)

    # What a run reads

    def source_name(self, index: int) -> str | None:
        """The name of a source, from `source_ids`. New rows find their source by it. A subclass can give the names itself."""
        return self._ask("source_name", src=index, current_names=self.source_ids).record["name"] if self.source_ids else None

    @property
    def settings(self) -> dict[str, Any]:
        """The declared `task_type`, `repetition` and `aggregate`. IO completes the last two by each other."""
        return self._summary["settings"]

    def declared(self) -> nio.Dataset:
        """The dataset that a run reads, with the matrices of this one, until the next change. The targets are those of `y`, which a subclass can redefine."""
        names = [self.source_name(index) for index in range(len(self._x))]
        known: tuple[list[str | None], nio.Dataset] | None = self.__dict__.get("_declared")
        if known is not None and known[0] == names:
            return known[1]
        self.check_row_counts()
        own = None
        if self._raw is not None and type(self).y is not SpectroDataset.y:
            own = write_message({}, _target_lists(self.y({"y": "raw"}, include_augmented=False)))
        made = nio.Dataset.of_rows(self._view, self._x, names, own, self._told)
        if own is None:
            self.__dict__["_declared"] = names, made
        return made

    # Rows that go together

    def check_row_counts(self) -> None:
        """Refuse targets or metadata that cannot be paired with the samples. A partition can have none at all."""
        self._ask("check_row_counts")

    def __str__(self) -> str:
        info = self._summary
        lines = [f"[Dataset] {self.name}" + (f" ({self.task_type})" if self.task_type else "")]
        parts = ", ".join(f"{part}: {count}" for part, count in info["partitions"].items())
        lines.append(f"Samples: {self.num_samples} ({parts}; {info['copies']} copies)")
        for source, x in enumerate(self._x):
            unit = f" in {self.header_unit(source)}" if self.header_unit(source) in ("nm", "cm-1") else ""
            lines.append(f"Source {source}: {x.shape[1]} columns{unit}, {self.signal_type(source).value}, {_values(x)}")
        lines.append(f"Targets: {info['num_targets']}")
        for number, values in enumerate([] if self._y is None else self._y.T):
            name = self.target_names[number] if self.target_names else number
            lines.append(f"Target {name}: " + (_classes(values) if self.is_classification else _values(values)))
        lines.append(f"Metadata: {', '.join(self.metadata_columns) or 'none'}")
        return "\n".join([*lines, *([f"Folds: {[(len(train), len(rows)) for train, rows in self.folds]}"] if self.folds else [])])

    def dataset_summary(self) -> dict[str, Any]:
        """The declarations and counts of this dataset. `fold_repetitions` gives the cross-validation of each of the `folds`."""
        return self._summary.copy()

    def declare(self, settings: Mapping[str, Any]) -> None:
        """Set the declarations that the sources and rows share."""
        given = dict(settings)
        names, lists = _folds(given.pop("folds", None) or []) if "folds" in given else ({}, {})
        if isinstance(given.get("groups"), (list, tuple)):
            lists["groups"] = given.pop("groups")
        self._change("declare", lists, **given, **names)

    def print_summary(self) -> None:
        """Write what the dataset holds."""
        for line in str(self).splitlines():
            logger.info(line)


def _values(cells: np.ndarray) -> str:
    """The range, the mean and the standard deviation of the finite cells, and how many others there are."""
    finite = cells[np.isfinite(cells)]
    text = f"from {finite.min():.5g} to {finite.max():.5g}, mean {finite.mean():.5g}, standard deviation {finite.std():.5g}" if finite.size else "no value"
    missing = np.isnan(cells).sum()
    infinite = cells.size - finite.size - missing
    return f"{text}, missing cells: {missing}" + (f", infinite cells: {infinite}" if infinite else "")


def _classes(cells: np.ndarray) -> str:
    missing = np.isnan(cells)
    return f"{len(np.unique(cells[~missing]))} classes, missing cells: {missing.sum()}"


def _target_lists(values: Any) -> dict[str, np.ndarray]:
    """The columns of some targets, as IO reads them."""
    return {f"target.{number}": cells for number, cells in enumerate(nio.target_columns(values))}


def _folds(folds: Iterable[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Folds for IO: their names with the number of their cross-validation, and the lists of their rows."""
    parts = ("train_sample_ids", "validation_sample_ids")
    listed = [fold if isinstance(fold, Mapping) else dict(zip(parts, fold, strict=True)) for fold in folds]
    rows = {f"fold.{number}.{part.split('_')[0]}": nio.metadata_cells(list(fold[part])) for number, fold in enumerate(listed) for part in parts}
    names: dict[str, Any] = {"folds": [fold.get("fold_id") for fold in listed]}
    repetitions = [(fold.get("metadata") or {}).get("repetition", 0) for fold in listed]
    return (names | {"fold_repetitions": repetitions} if any(repetitions) else names), rows


def view(rows: nio.DatasetView, matrices: Sequence[np.ndarray]) -> SpectroDataset:
    """These rows of IO as a `SpectroDataset`. A matrix that its owner can still change is copied."""
    written = read_frame(rows.write())
    about = written.record
    dataset = SpectroDataset()
    dataset._view = deepcopy(rows)
    dataset.source_ids = [source["name"] for source in about["sources"] if source["name"] is not None]
    dataset._x = [matrix.copy() if matrix.flags.writeable else matrix for matrix in matrices]
    if about["targets"]:
        table = given_targets(written)
        dataset._raw = table.astype(np.float32) if about["target_dtype"] == "float32" else table
    if about["metadata"]:
        cells = {name: written.cells(f"metadata.{name}") for name in about["metadata"]}
        dataset._metadata = pd.DataFrame({name: _column(pd.Series(column, dtype=float if name == "__sample_weight__" else object), column) for name, column in cells.items()})
    dataset._change("declare", refuse_missing=about["refuse_missing"])  # Its answer has the targets as numbers, and their warnings.
    return dataset


def _column(cells: pd.Series, values: list[Any]) -> pd.Series:
    """Keep the pandas type when the column already consists of numbers or dates."""
    if cells.notna().all() or pd.api.types.infer_dtype(cells) in ("datetime", "datetime64"):
        cells = cells.infer_objects()
    if cells.dtype.kind in "biufMm":
        return cells
    return pd.Series(values, index=cells.index, dtype=float if any(isinstance(cell, float) for cell in values) else object)


def target_table(values: Any) -> np.ndarray:
    """Preserve numbers beside labels and turn pandas missing cells into None."""
    if isinstance(values, (pd.Series, pd.DataFrame)):
        array = values.to_numpy()
        values = values.to_numpy(na_value=None) if array.dtype.kind == "O" else array
    if isinstance(values, (list, tuple)) and np.asarray(values).dtype.kind in "US":
        values = np.asarray(values, dtype=object)
    return nio.target_cells(values)


def dataset(
    X: Any, y: Any = None, *, sample_ids: Any = None, metadata: Any = None, groups: Any = None,
    repetition: str | None = None, partition: Any = None, wavelengths: Any = None, unit: str | Sequence[str] | None = None,
    task_type: str | None = None, folds: Any = None, aggregate: Any = None, operands: Mapping[str, Any] | None = None, target: str | None = None,
    name: str | None = None, independent_unit_ids: str | None = None, feature_names: Any = None, target_names: Any = None,
) -> SpectroDataset:
    """Read files or build a dataset from arrays. DataFrame columns name the bands. The index never names samples.

    `unit` is the one of `wavelengths` or of the names of the bands, `nm` or `cm-1`. By default it is the unit that the names write, and `nm` for `wavelengths`.
    Names that are bare numbers, as in the header of a file, have no unit until you declare it.
    Give one partition name or one per row. Supply metadata as named columns or a table, and transfer inputs in `operands`.
    """
    from .inputs import read_dataset

    rows = {
        "sample_ids": None if sample_ids is None else nio.metadata_cells(list(sample_ids)),
        "metadata": None if metadata is None else nio.metadata_columns(metadata),
        "groups": nio.metadata_cells(list(groups)) if isinstance(groups, (np.ndarray, pd.Series, pd.Index, pd.Categorical)) else groups,
        "partitions": [partition] if isinstance(partition, str) else partition,
        "repetition": repetition, "task_type": task_type, "folds": folds, "aggregate": aggregate,
        "independent_unit_ids": independent_unit_ids, "target_names": nio.column_names(y) if target_names is None else target_names,
    }
    rows = {key: value for key, value in rows.items() if value is not None}
    if y is not None:
        cells = target_table(y)
        rows.update(targets=nio.target_columns(cells), target_dtype=cells.dtype.name, counted_targets=nio.counted_columns(y))
    X = nio.as_matrix(X)
    if wavelengths is not None or feature_names is not None:
        rows.update(wavelengths=_bands(wavelengths), feature_names=_bands(feature_names))
    if unit is not None:
        rows["unit"] = unit
    if isinstance(X, (np.ndarray, pd.DataFrame)) or isinstance(X, list) and X and isinstance(X[0], (np.ndarray, pd.DataFrame)):
        rows["sources"] = sources_of(X if isinstance(X, list) else [X])
        data = view(*nio.load_rows(name=name or "dataset", matrices=matrices_of(X), rows=rows, target=target))
    elif isinstance(X, SpectroDataset):
        data = deepcopy(X)
        if name is not None:
            rows["name"] = name
        if target is not None:
            rows["target"] = target
        data.declare(rows)
    elif not rows and target is None and name is None:
        data = read_dataset(X)
    else:
        data = view(*nio.load_rows(X, name=name, target=target, rows=rows))
    if operands is not None:
        data.operands = operands
    return data
