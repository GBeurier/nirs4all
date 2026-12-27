"""The rows of a dataset in NumPy: spectra by source, targets, metadata, partitions and folds.

A `SpectroDataset` holds what a dataset record of `nirs4all_io` holds, and nothing that a run computes. A run gives it
to Core as that record (see `SpectroDataset.declared`). The rules that every language needs, as the numbers of
the classes or the unit of the bands, are those of `nirs4all_io`.
"""

from __future__ import annotations

import operator
import re
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import Any, Literal

import nirs4all_io as nio
import numpy as np
import pandas as pd

from nirs4all.core.logging import get_logger
from nirs4all.core.task_type import TASK_NAMES, TaskType
from nirs4all.data.signal_type import SignalType, SignalTypeInput, detect_signal_type, normalize_signal_type

logger = get_logger(__name__)

Selector = Mapping[str, Any]
#: What a user declared about the rows of a dataset, as `nirs4all_io.dataset_item` reads it, and the matrix of each source.
Rows = tuple[dict[str, Any], list[np.ndarray]]
_TASKS = {"regression": TaskType.REGRESSION, "binary": TaskType.BINARY_CLASSIFICATION, "multiclass": TaskType.MULTICLASS_CLASSIFICATION}


def real_array(values: Any) -> np.ndarray:
    """The values as numbers in double precision. A conversion of NumPy would drop the imaginary parts."""
    if np.iscomplexobj(values):
        raise ValueError("The samples have real numbers, and not complex ones: give np.abs(X), X.real, or both parts as columns.")
    return np.asarray(values, dtype=float)


_COMPARISONS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "==": operator.eq, "=": operator.eq, "!=": operator.ne, "<>": operator.ne}
_NUMBER = r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*"


def _compared(compare: Callable[[Any, Any], Any], number: float, cell: Any) -> bool:
    return bool(compare(cell, number))


def _condition(wanted: Any) -> Callable[[Any], bool] | None:
    """What a condition as `"> 0.5"`, `"0.3..0.7"`, `"0.3.."` or a function says of one value, or None for a value."""
    if callable(wanted):
        return lambda cell: bool(wanted(cell))
    if not isinstance(wanted, str):
        return None
    if match := re.fullmatch(rf"\s*([<>=!]=?|<>){_NUMBER}", wanted):
        sign, number = match.groups()
        return partial(_compared, _COMPARISONS[sign], float(number)) if sign in _COMPARISONS else None
    if (match := re.fullmatch(rf"(?:{_NUMBER})?\.\.(?:{_NUMBER})?", wanted)) and any(match.groups()):
        low, high = match.groups()
        return lambda cell: (low is None or cell >= float(low)) and (high is None or cell <= float(high))
    return None


def matrices_of(data: Any) -> list[np.ndarray]:
    """The matrix of each source, from one matrix or from a list with one for each source."""
    blocks = [real_array(block) for block in (data if isinstance(data, (list, tuple)) else [data])]
    if not blocks or any(block.ndim != 2 for block in blocks):
        raise ValueError(f"The samples are a matrix of rows and columns for each source, and not arrays of shape {[block.shape for block in blocks]}")
    return blocks


def task_of(task_type: str | TaskType) -> str:
    """The name of a declared task for IO: "regression", "binary", "multiclass", or "classification" when the targets say how many classes."""
    name = TASK_NAMES.get(str(getattr(task_type, "value", task_type)).lower())
    if name is None:
        raise ValueError(f"Unknown task_type {task_type!r}. Valid values: {', '.join(sorted(TASK_NAMES))}")
    return next((short for short, task in _TASKS.items() if name == task), "classification")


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
        >>> dataset.add_samples(X_train, {"partition": "train"}, headers=wavelengths, header_unit="nm")
        >>> dataset.add_targets(y_train)
        >>> X, y = dataset.x({"partition": "train"}), dataset.y({"partition": "train"})
    """

    def __init__(self, name: str = "Unknown_dataset"):
        self.name = name
        self.source_ids: list[str] = []
        self.target_names: list[str] = []
        self._refuse_missing = False
        self._x: list[np.ndarray] = []
        self._headers: list[list[str] | None] = []
        self._units: list[str | None] = []
        self._signals: list[tuple[SignalType, bool]] = []
        # One entry for each row: its id, its partition, the place of the row that it copies or its own, and the name of the augmentation.
        self._rows = pd.DataFrame({"sample": [], "partition": [], "origin": np.array([], dtype=int), "augmentation": []})
        self._raw: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._detected: TaskType | None = None
        self._task: TaskType | None = None
        self._metadata = pd.DataFrame()
        self._tags: dict[str, list[Any]] = {}
        self.folds: list[tuple[list[Any], list[Any]]] = []  # The sample ids of the training and of the validation of each fold.
        self._identity: dict[str, str] = {}
        self._groups_column: str | None = None
        self.independent_unit_ids: str | None = None  # The metadata column whose rows count once in the scores.
        self._repetition: str | Literal[False] | None = None
        self.aggregate: str | Literal[False] | None = None  # The metadata column whose rows get one prediction. By default the one of the repetition.
        self.aggregate_method: str | None = None
        self.aggregate_exclude_outliers = False

    # Samples

    def add_samples(
        self, data: Any, indexes: Mapping[str, Any] | None = None, headers: Sequence[Any] | None = None, header_unit: str | Sequence[str | None] | None = None,
    ) -> None:
        """Add rows after the others.

        Args:
            data: One matrix, or a list with one matrix for each source. Every matrix has the same rows.
            indexes: `partition`, one name or one for each row (default "train"), and `sample`, the ids of the rows.
            headers: The names or the positions of the columns, or a list with those of each source.
            header_unit: The unit of the headers, "nm" or "cm-1", or one for each source. Without it, the unit is unknown.
        """
        blocks = matrices_of(data)
        count = len(blocks[0])
        if any(len(block) != count for block in blocks):
            raise ValueError(f"All feature sources must have the same sample count, got {[len(block) for block in blocks]}")
        if self._x and len(blocks) != len(self._x):
            raise ValueError(f"Expected {len(self._x)} sources, got {len(blocks)}")
        if self._x and (widths := [block.shape[1] for block in blocks]) != [x.shape[1] for x in self._x]:
            raise ValueError(f"Feature dimension mismatch while adding samples: the dataset has {[x.shape[1] for x in self._x]} columns, and the new rows have {widths}")
        if self._copies().any():
            raise ValueError("Add all the samples before `augment_samples`: the targets and the metadata follow the rows in their order.")
        described = self._read_headers(blocks, headers, header_unit)
        rows = self._read_indexes(dict(indexes or {}), count)
        if not self._x:
            self._signals = [(SignalType.AUTO, False)] * len(blocks)
        self._x = [np.concatenate(pair) for pair in zip(self._x, blocks, strict=True)] if self._x else [block.copy() for block in blocks]
        self._headers, self._units = described
        self._append_rows(rows)

    def _read_indexes(self, indexes: dict[str, Any], count: int) -> pd.DataFrame:
        if unknown := sorted(set(indexes) - {"partition", "sample"}):
            raise ValueError(f"`add_samples` reads the indexes 'partition' and 'sample', and not {unknown[0]!r}. Give other columns with `add_metadata`.")
        start = len(self._rows)
        partition, ids = indexes.get("partition", "train"), indexes.get("sample", range(start, start + count))
        partitions = [partition] * count if isinstance(partition, str) else [str(name) for name in partition]
        ids = [name.item() if isinstance(name, np.generic) else name for name in ids]
        if len(partitions) != count or len(ids) != count:
            raise ValueError(f"{count} samples need one partition and one sample id each, got {len(partitions)} and {len(ids)}")
        if len(set(ids) | set(self._rows["sample"])) != start + count:
            raise ValueError("A sample id stands on several rows. Give each row its own id, and name the repetitions with `set_repetition`.")
        return pd.DataFrame({"sample": pd.Series(ids, dtype=object), "partition": partitions, "origin": np.arange(start, start + count), "augmentation": None})

    def _append_rows(self, rows: pd.DataFrame) -> None:
        self._rows = pd.concat([self._rows.astype({"sample": object}), rows], ignore_index=True) if len(self._rows) else rows
        for cells in self._tags.values():
            cells.extend([None] * len(rows))

    def _read_headers(self, blocks: list[np.ndarray], headers: Any, unit: Any) -> tuple[list[list[str] | None], list[str | None]]:
        """The headers and the unit of each source. Rows without headers keep those of the first ones."""
        names = list(self._headers) or [None] * len(blocks)
        units = list(self._units) or [None] * len(blocks)
        given = [None] * len(blocks) if headers is None else list(headers) if len(headers) and isinstance(headers[0], (list, tuple, np.ndarray, type(None))) else [headers] * len(blocks)
        declared = [unit] * len(blocks) if unit is None or isinstance(unit, str) else list(unit)
        if len(given) != len(blocks) or len(declared) != len(blocks):
            raise ValueError(f"{len(blocks)} sources need one list of headers and one header unit each")
        for source, (block, new, name) in enumerate(zip(blocks, given, declared, strict=True)):
            if new is None:
                if name is not None and names[source] is None:
                    raise ValueError(f"The header unit {name!r} of source {source} needs headers")
            elif len(new) != block.shape[1]:
                raise ValueError(f"Source {source} has {block.shape[1]} columns and {len(new)} feature headers")
            elif names[source] not in (None, texts := [str(header) for header in new]):
                raise ValueError(f"The new rows of source {source} have other headers than the first ones. Put their columns in the same order.")
            else:
                names[source] = texts
            if name is not None:
                units[source] = nio.header_unit(str(name))
        return names, units

    def augment_samples(self, data: Any, processings: str | Sequence[str], augmentation_id: str, selector: Selector | None = None, count: int | Sequence[int] = 1) -> list[Any]:
        """Add rows that are copies of other rows. A copy has the target and the metadata of its row, and only trains.

        Args:
            data: The spectra of the copies, for the first selected row, then for the second one, and so on. A list has one matrix for each source.
            processings: One name. A dataset has one matrix for each source, so there is no second processing.
            augmentation_id: The name of the augmentation.
            selector: The rows that are copied (default: all).
            count: The number of copies of each row, or one number for each row.

        Returns:
            The ids of the new rows.
        """
        if not isinstance(processings, str) and len(processings) > 1:
            raise ValueError(f"`augment_samples` takes the spectra of one processing, and not {list(processings)}")
        copied = self._select(selector, include_augmented=False)
        counts = [count] * len(copied) if isinstance(count, (int, np.integer)) else list(count)
        if len(counts) != len(copied):
            raise ValueError(f"count must be a number or a list with one number for each of the {len(copied)} selected rows")
        origins = np.repeat(copied, counts)
        blocks = [real_array(block) for block in (data if isinstance(data, (list, tuple)) else [data])]
        blocks = [block[:, 0] if block.ndim == 3 and block.shape[1] == 1 else block for block in blocks]
        if (shapes := [block.shape for block in blocks]) != (expected := [(len(origins), x.shape[1]) for x in self._x]):
            raise ValueError(f"The copies of {len(copied)} rows have the shapes {expected}, and not {shapes}")
        start = len(self._rows)
        ids = list(range(start, start + len(origins)))
        if set(ids) & set(self._rows["sample"]):  # The rows have ids of the user.
            ids = [f"{self._rows['sample'][origin]}:copy{number}" for number, origin in enumerate(origins)]
        self._x = [np.concatenate(pair) for pair in zip(self._x, blocks, strict=True)]
        self._append_rows(pd.DataFrame({"sample": pd.Series(ids, dtype=object), "partition": self._rows["partition"].to_numpy()[origins], "origin": origins, "augmentation": augmentation_id}))
        return ids

    def _copies(self) -> np.ndarray:
        return np.asarray(self._rows["origin"].to_numpy() != np.arange(len(self._rows)))

    @property
    def copied_rows(self) -> np.ndarray:
        """The place of the row that each copy copies. The copies are the last rows."""
        return np.asarray(self._rows["origin"].to_numpy()[self._copies()])

    def _places(self, ids: Any) -> np.ndarray:
        """The rows with these ids, in the given order."""
        ids = [ids] if isinstance(ids, (str, int, np.integer)) else list(ids)
        places = {name: place for place, name in enumerate(self._rows["sample"])}
        if missing := [name for name in ids if name not in places]:
            raise ValueError(f"The dataset has no sample {missing[0]!r}")
        return np.array([places[name] for name in ids], dtype=int)

    def _matches(self, selector: Selector | None) -> np.ndarray:
        """Whether each row has the values of `selector`. A copy has those of the row that it copies, except its sample id."""
        kept = np.ones(len(self._rows), dtype=bool)
        origins = self._rows["origin"].to_numpy()
        for key, wanted in dict(selector or {}).items():
            if key == "y" or key == "partition" and wanted == "all":
                continue
            if key == "sample":
                kept &= np.isin(np.arange(len(kept)), self._places(wanted))
                continue
            if key == "partition":
                cells = self._rows["partition"]
            elif key in self._tags:
                cells = pd.Series(self._tags[key], dtype=object)
            elif key in self._metadata.columns:
                cells = self._metadata[key].reindex(origins)
            else:
                raise ValueError(f"Unknown selector {key!r}. Rows are selected by 'partition', 'sample', a tag or a metadata column: {self.metadata_columns + self.tags}")
            present = cells.notna().to_numpy()
            if (meets := _condition(wanted)) and (callable(wanted) or all(isinstance(cell, (int, float, np.number)) for cell in cells[present])):
                kept &= np.array([bool(there) and meets(cell) for cell, there in zip(cells, present, strict=True)], dtype=bool)
                continue
            values = list(wanted) if isinstance(wanted, (list, tuple, set, np.ndarray)) else [wanted]
            missing = cells.isna().to_numpy() if any(value is None for value in values) else False
            kept &= cells.isin([value for value in values if value is not None]).to_numpy() | missing
        return kept

    def _select(self, selector: Selector | None, include_augmented: bool = True) -> np.ndarray:
        """The rows of `selector` in their order, then the copies of these rows."""
        kept, copies = self._matches(selector), self._copies()
        rows = np.flatnonzero(kept & ~copies)
        return np.concatenate([rows, np.flatnonzero(copies & np.isin(self._rows["origin"], rows))]) if include_augmented else rows

    def index_column(self, col: str, filter: Selector | None = None) -> list[Any]:
        """The `sample` id, `partition`, `origin` or `augmentation` of the rows. The origin of a copy is the id of the row that it copies."""
        if col not in self._rows:
            raise ValueError(f"Unknown index column {col!r}: read one of {list(self._rows)}, or a metadata column with `metadata_column`")
        cells = self._rows["sample"][self._rows["origin"]] if col == "origin" else self._rows[col]
        return list(cells.to_numpy(dtype=object)[self._matches(filter)])

    # Spectra

    def x(self, selector: Selector | None = None, layout: Literal["2d"] = "2d", concat_source: bool = True, include_augmented: bool = True) -> np.ndarray | list[np.ndarray]:
        """The spectra of the selected rows, then those of their copies.

        Args:
            selector: The rows (default: all).
            layout: "2d", one row for each sample.
            concat_source: Join the sources side by side. False gives a list when there are several.
            include_augmented: Add the copies of the selected rows.
        """
        return self._spectra(self._select(selector, include_augmented), layout, concat_source)

    def x_rows(self, sample_ints: Sequence[Any], layout: Literal["2d"] = "2d", concat_source: bool = True) -> np.ndarray | list[np.ndarray]:
        """The spectra of the rows with these sample ids, in this order. A copy is a row as the others."""
        return self._spectra(self._places(sample_ints), layout, concat_source)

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
        return len(self._rows)

    @property
    def n_sources(self) -> int:
        """The number of sources."""
        return len(self._x)

    def features_sources(self) -> int:
        """The number of sources."""
        return len(self._x)

    @property
    def num_features(self) -> int | list[int]:
        """The number of columns, or those of each source."""
        widths = [x.shape[1] for x in self._x]
        return widths[0] if len(widths) == 1 else widths

    def _source(self, src: int) -> int:
        if not 0 <= src < len(self._x):
            raise IndexError(f"The dataset has {len(self._x)} sources, and no source {src}")
        return src

    def headers(self, src: int) -> list[str] | None:
        """The names of the columns of a source, or None when nobody gave them."""
        names = self._headers[self._source(src)]
        return None if names is None else list(names)

    def header_unit(self, src: int = 0) -> str | None:
        """The declared unit of the headers, "nm" or "cm-1", or None when nobody declared one."""
        return self._units[self._source(src)]

    def float_headers(self, src: int = 0) -> np.ndarray:
        """The headers as numbers, in their own unit."""
        bands = nio.band_positions(self._named_headers(src))
        if bands is None:
            raise ValueError(f"The headers of source {src} are not numbers")
        return np.array(bands)

    def wavelengths_nm(self, src: int = 0) -> np.ndarray:
        """The bands in nm. It needs headers with a declared unit."""
        return self._bands(src, "nm")

    def wavelengths_cm1(self, src: int = 0) -> np.ndarray:
        """The bands in cm-1. It needs headers with a declared unit."""
        return self._bands(src, "cm-1")

    def _bands(self, src: int, wanted: str) -> np.ndarray:
        try:
            return np.array(nio.bands_in(self._named_headers(src), self._units[src] or "", wanted))
        except ValueError as error:
            raise ValueError(f"Source {src} of dataset {self.name!r}: {error}") from None

    def _named_headers(self, src: int) -> list[str]:
        names = self.headers(src)
        if names is None:
            raise ValueError(f"The columns of source {src} have no headers: give `headers` and `header_unit` with the samples")
        return names

    def signal_type(self, src: int = 0) -> SignalType:
        """The signal of a source: the one that the user gave, or the one that its values look like."""
        signal, forced = self._signals[self._source(src)]
        if signal == SignalType.AUTO and not forced:
            signal, confidence, _ = self.detect_signal_type(src)
            signal = signal if confidence >= 0.5 else SignalType.UNKNOWN
            self._signals[src] = (signal, False)
        return signal

    @property
    def signal_types(self) -> list[SignalType]:
        """The signal of each source."""
        return [self.signal_type(src) for src in range(len(self._x))]

    def set_signal_type(self, signal_type: SignalTypeInput, src: int = 0, forced: bool = True) -> None:
        """Declare the signal of a source, as "absorbance" or "reflectance%". A forced one is never detected again."""
        self._signals[self._source(src)] = (normalize_signal_type(signal_type), forced)

    def detect_signal_type(self, src: int = 0, force_redetect: bool = False) -> tuple[SignalType, float, str]:
        """The signal, a confidence from 0 to 1 and the reason. A declared signal is kept, unless `force_redetect`."""
        signal, forced = self._signals[self._source(src)]
        if forced and not force_redetect:
            return signal, 1.0, "User-specified"
        unit = self._units[src]
        bands = nio.band_positions(self._headers[src] or [])
        spectra = self._x[src][self._select({"partition": "train"})]
        return detect_signal_type(spectra, np.array(bands), unit) if bands and unit in ("nm", "cm-1") else detect_signal_type(spectra)

    # Targets

    def add_targets(self, y: Any) -> None:
        """Add targets after the others, one row for each sample and one column for each target.

        A text names a class. None, NaN and an empty text are a missing target.
        """
        table = nio.target_cells(y)
        if not table.size:
            return
        before, known = 0 if self._raw is None else len(self._raw), self._raw
        if known is not None:
            if known.shape[1] != table.shape[1]:
                raise ValueError(f"The new targets have {table.shape[1]} columns, and the first ones have {known.shape[1]}")
            table = np.concatenate([known.astype(object), table.astype(object)] if object in (known.dtype, table.dtype) else [known, table])
        self._read_targets(table, self._task)
        self._warn_about_earlier_samples("targets", before, len(table))

    def _read_targets(self, table: np.ndarray, task: TaskType | None) -> None:
        trained = np.flatnonzero((self._rows["partition"] == "train").to_numpy() & ~self._copies())
        values, found, warning = nio.read_targets(table, trained=trained[trained < len(table)], task=task and task_of(task), refuse_missing=self._refuse_missing)
        if warning:
            warnings.warn(warning, UserWarning, stacklevel=4)
        self._raw, self._y, self._detected = table, values, _TASKS[found]

    def refuse_missing_targets(self) -> None:
        """Refuse a text among measured targets, as the `na_policy` "abort" of a file asks, instead of reading it as a missing value."""
        self._refuse_missing = True
        if self._raw is not None:
            self._read_targets(self._raw, self._task)

    def y(self, selector: Selector | None = None, include_augmented: bool = True) -> np.ndarray:
        """The targets of the selected rows, then those of their copies, with one column for each target.

        Classes are numbers from 0, in the order of the classes of the training. `{"y": "raw"}` in the selector gives the
        values of the user. Rows that got no target, as new samples, are left out.
        """
        wanted = dict(selector or {}).get("y", "numeric")
        if wanted not in ("numeric", "raw"):
            raise ValueError(f"Unknown targets {wanted!r}: the selector takes {{'y': 'numeric'}} or {{'y': 'raw'}}. A run keeps the targets that it transforms.")
        rows = self._rows["origin"].to_numpy()[self._select(selector, include_augmented)]
        table = self._raw if wanted == "raw" else self._y
        return np.array([]) if table is None else table[rows[rows < len(table)]]

    @property
    def task_type(self) -> TaskType | None:
        """The declared task, or the one of the targets."""
        return self._task or self._detected

    @property
    def task_type_declared(self) -> bool:
        """Whether the user declared the task."""
        return self._task is not None

    def set_task_type(self, task_type: str | TaskType, forced: bool = True) -> None:
        """Declare what the targets are: "regression", "binary", "multiclass" or "classification". Without `forced`, new targets decide again."""
        any_classes = self._detected if self._detected is not None and self._detected.is_classification else TaskType.MULTICLASS_CLASSIFICATION
        task = _TASKS.get(task_of(task_type), any_classes)
        if self._raw is not None:
            self._read_targets(self._raw, task)
        self._detected, self._task = task, task if forced else None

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
        if self._y is None:
            raise ValueError("Cannot compute num_classes: no target data available")
        return len(np.unique(self._y[~np.isnan(self._y[:, 0]), 0]))

    # Metadata

    def add_metadata(self, data: Any, headers: Sequence[str] | None = None) -> None:
        """Add metadata rows after the others, as a DataFrame, or as an array with the names of its columns in `headers`. None adds nothing."""
        if data is None:
            return
        if isinstance(data, pd.DataFrame):
            table = data.reset_index(drop=True).rename(columns=str)
        elif isinstance(data, np.ndarray):
            data = data.reshape(-1, 1) if data.ndim == 1 else data
            table = pd.DataFrame(data, columns=[f"meta_{column}" for column in range(data.shape[1])] if headers is None else list(map(str, headers)))
        else:
            raise ValueError(f"Unsupported data type: {type(data)}. Give a pandas DataFrame or a NumPy array")
        if table.columns.has_duplicates:
            raise ValueError(f"The metadata has two columns {table.columns[table.columns.duplicated()][0]!r}")
        before = len(self._metadata)
        if len(table):
            # An absent column of some rows has missing cells there.
            table = pd.concat([self._metadata.astype(object), table.astype(object)], ignore_index=True) if before else table
            self._metadata = table.apply(_column) if len(table.columns) else table
            self._warn_about_earlier_samples("metadata", before, len(table))

    def add_metadata_column(self, column: str, values: Any) -> None:
        """Add a metadata column with one value for each row that has metadata."""
        if self._metadata.empty:
            raise ValueError("No metadata available. Add metadata first.")
        if column in self._metadata:
            raise ValueError(f"Column {column!r} already exists")
        if len(values) != len(self._metadata):
            raise ValueError(f"Values length {len(values)} != metadata rows {len(self._metadata)}")
        self._metadata[column] = _column(pd.Series(list(values)))

    def update_metadata(self, column: str, values: Any, selector: Selector | None = None, include_augmented: bool = True) -> None:
        """Change a metadata column on the selected rows. A copy has the metadata of the row that it copies."""
        rows = self._rows["origin"].to_numpy()[self._select(selector, include_augmented)]
        cells = self._metadata_cells(column).astype(object)
        if len(rows) != len(values):
            raise ValueError(f"Length mismatch: {len(rows)} rows and {len(values)} values")
        cells.iloc[rows] = list(values)
        self._metadata[column] = _column(cells)

    def metadata(self, selector: Selector | None = None, columns: Sequence[str] | None = None, include_augmented: bool = True) -> pd.DataFrame:
        """The metadata of the selected rows, then those of their copies, as a pandas DataFrame."""
        if missing := [name for name in columns or () if name not in self._metadata]:
            raise ValueError(f"Columns not found: {missing}")
        table = self._metadata if columns is None else self._metadata[list(dict.fromkeys(columns))]
        if table.empty:
            return pd.DataFrame()
        rows = self._rows["origin"].to_numpy()[self._select(selector, include_augmented)]
        short = len(rows) and rows.max() >= len(table)  # A partition can have no metadata.
        return table.reindex(rows).reset_index(drop=True).apply(_column) if short else table.iloc[rows].reset_index(drop=True)

    def metadata_column(self, column: str, selector: Selector | None = None, include_augmented: bool = True) -> np.ndarray:
        """One metadata column of the selected rows."""
        self._metadata_cells(column)
        cells = self.metadata(selector, [column], include_augmented)[column]
        return (pd.to_numeric(cells) if pd.api.types.infer_dtype(cells, skipna=True) == "integer" else cells).to_numpy()

    def metadata_numeric(
        self, column: str, selector: Selector | None = None, method: Literal["label", "onehot"] = "label", include_augmented: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """A metadata column as numbers, and how to read them.

        "label" gives the values of a column of numbers, or the place of each value in the sorted ones. "onehot" gives
        one column for each value. The values are those of the whole column, whatever the selected rows.
        """
        if method not in ("label", "onehot"):
            raise ValueError(f"Unknown method: {method}. Use 'label' or 'onehot'")
        whole = self.metadata_column(column, include_augmented=False)
        cells = self.metadata_column(column, selector, include_augmented)
        if method == "label" and whole.dtype.kind in "iuf":
            return cells.astype(float), {"method": "numeric", "dtype": str(whole.dtype)}
        classes = np.unique(whole)
        places = np.searchsorted(classes, cells)
        return places.astype(float) if method == "label" else np.eye(len(classes))[places], {"method": method, "classes": classes.tolist()}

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
        return list(self._tags)

    def set_tag(self, name: str, indices: Sequence[Any], values: Any) -> None:
        """Mark the rows with these sample ids, with one value or one for each row. The other rows of a new tag have None."""
        if name in self._metadata or name in self._rows:
            raise ValueError(f"The dataset already has a column {name!r}")
        rows = self._places(indices)
        given = [values] * len(rows) if isinstance(values, (str, bytes)) or np.ndim(values) == 0 else list(values)
        if len(given) != len(rows):
            raise ValueError(f"{len(rows)} rows and {len(given)} values of the tag {name!r}")
        cells = self._tags.setdefault(name, [None] * len(self._rows))
        for row, value in zip(rows, given, strict=True):
            cells[row] = value

    def get_tag(self, name: str, selector: Selector | None = None) -> np.ndarray:
        """The values of a tag on the selected rows."""
        if name not in self._tags:
            raise ValueError(f"Unknown tag {name!r}. Available: {self.tags}")
        return np.array([value for value, kept in zip(self._tags[name], self._matches(selector), strict=True) if kept])

    # What the rows share

    def set_folds(self, folds_iterable: Iterable[tuple[Any, Any]]) -> None:
        """Give the folds of the cross-validation, as pairs of sample ids: those of the training, then those of the validation."""
        self.folds = list(folds_iterable)

    @property
    def identity_columns(self) -> dict[str, str]:
        """The metadata columns with an identity: `sample_id`, `observation_id`, `group_id` and `repetition_id`."""
        return dict(self._identity)

    def set_identity_columns(self, *, sample_id: str | None = None, observation_id: str | None = None, group_id: str | None = None, repetition_id: str | None = None) -> None:
        """Say which metadata columns name the specimen, the row, the group and the scan of each row."""
        roles = {"sample_id": sample_id, "observation_id": observation_id, "group_id": group_id, "repetition_id": repetition_id}
        for role, column in roles.items():
            if column is not None and column not in self._metadata:
                raise ValueError(f"Unknown metadata column {column!r} for identity role {role}")
        self._identity = {role: column for role, column in roles.items() if column is not None}

    @property
    def groups_column(self) -> str | None:
        """The metadata column of the groups that every fold keeps whole: the `groups` given with arrays, or the `group_id`."""
        return self._groups_column or self._identity.get("group_id")

    def set_independent_unit_ids(self, column: str | None) -> None:
        """Name the metadata column whose rows count once in the scores, as in `nirs4all_io.MultimodalDataset`. `set_repetition` only keeps rows together."""
        if column is not None and column not in self._metadata:
            raise ValueError(f"Unknown metadata column {column!r} for the independent units. Available: {self.metadata_columns}")
        self.independent_unit_ids = column

    @property
    def repetition(self) -> str | None:
        """The metadata column that names the sample of each scan: the declared one, a `sample_id` with several scans, or the column
        of `aggregate`. The folds keep the scans of a sample together."""
        column = self._identity.get("sample_id")
        cells = nio.metadata_columns({} if column is None else {column: self._metadata[column]})
        named: str | None = nio.sample_column({"identity": self._identity, "partitions": self._rows["partition"].tolist(), "metadata": cells, **self.settings})
        return named

    def set_repetition(self, column: str | Literal[False] | None) -> None:
        """Name the metadata column whose equal values are scans of one sample. False refuses the one that `aggregate` gives."""
        if column and len(self._metadata) and column not in self._metadata:
            logger.warning(f"Repetition column '{column}' not found in metadata. Available columns: {self.metadata_columns}")
        self._repetition = column

    @property
    def repetition_groups(self) -> dict[Any, list[int]]:
        """The row numbers of each sample of the repetition column."""
        if not self._repetition:
            return {}
        groups: dict[Any, list[int]] = {}
        for row, name in enumerate(self.metadata_column(self._repetition, include_augmented=False).tolist()):
            groups.setdefault(name, []).append(row)
        return groups

    @property
    def repetition_stats(self) -> dict[str, Any]:
        """The number of samples of the repetition column, and how many scans they have."""
        counts = [len(rows) for rows in self.repetition_groups.values()]
        known = counts or [0]
        return {"n_groups": len(counts), "min": min(known), "max": max(known), "mean": float(np.mean(known)), "std": float(np.std(known)), "is_variable": len(set(counts)) > 1}

    def set_aggregate(self, value: str | Literal[False] | None) -> None:
        """Join the predictions of the rows with the same value in a metadata column. False refuses the column that the repetition gives."""
        self.aggregate = value

    def set_aggregate_method(self, value: str | None) -> None:
        """Join the predictions with "mean", "median" or "vote"."""
        if value not in (None, "mean", "median", "vote"):
            raise ValueError(f"Invalid aggregation method: {value}. Must be one of ('mean', 'median', 'vote')")
        self.aggregate_method = value

    def set_aggregate_exclude_outliers(self, value: bool, threshold: float = 0.95) -> None:
        """Leave outliers out before the predictions are joined. The scores know the threshold 0.95 only."""
        if value and threshold != 0.95:
            raise ValueError(f"The threshold {threshold} is not supported: the scores per sample always use 0.95")
        self.aggregate_exclude_outliers = value

    # What a run reads

    def source_name(self, index: int) -> str | None:
        """The name of a source, from `source_ids`. New rows find their source by it. A subclass can give the names itself."""
        return self.source_ids[index] if len(self.source_ids) == len(self._x) else None

    @property
    def settings(self) -> dict[str, Any]:
        """The declared `task_type`, `repetition` and `aggregate`. IO completes the last two by each other."""
        how = {"column": self.aggregate, "method": self.aggregate_method, "exclude_outliers": bool(self.aggregate_exclude_outliers)}
        aggregate = False if self.aggregate is False else how if any(how.values()) else None
        return {"task_type": self._task and task_of(self._task), "repetition": self._repetition, "aggregate": aggregate}

    def declared(self) -> Rows:
        """What the user declared about the rows, as `nirs4all_io.dataset_item` reads it, and the matrix of each source. The targets are those of `y`, which a subclass can redefine."""
        names = [self.source_name(index) for index in range(len(self._x))]
        return {
            "name": self.name,
            "sources": [nio.source_rows(x, name=name, headers=headers, unit=unit) for x, name, headers, unit in zip(self._x, names, self._headers, self._units, strict=True)],
            "partitions": self._rows["partition"].tolist(), "sample_ids": nio.metadata_cells(self._rows["sample"].tolist()), "copies": self.copied_rows.tolist(),
            "targets": [] if self._raw is None else nio.target_columns(self.y({"y": "raw"}, include_augmented=False)),
            "target_dtype": None if self._raw is None else self._raw.dtype.name,
            "target_names": self.target_names if self._raw is not None and len(self.target_names) == self._raw.shape[1] else [], "metadata": nio.metadata_columns(self._metadata),
            "folds": [[nio.metadata_cells(list(part)) for part in fold] for fold in self.folds],
            "refuse_missing": self._refuse_missing, "identity": self._identity, "groups": self.groups_column, "independent_unit_ids": self.independent_unit_ids, **self.settings,
        }, self._x

    # Rows that go together

    def _parts(self) -> dict[str, np.ndarray]:
        """The rows of each partition, without the copies."""
        rows = self._rows[~self._copies()]
        return {str(name): part.index.to_numpy() for name, part in rows.groupby("partition", sort=False)}

    def _warn_about_earlier_samples(self, name: str, before: int, rows: int) -> None:
        """Say where rows go when samples of an earlier partition had none left to them."""
        partitions = self._parts()
        paired = next((part for part, ids in partitions.items() if before and before in ids), None)
        last = max(partitions, key=lambda part: partitions[part].max()) if paired else None
        if last is not None and paired != last and rows <= partitions[last].min():
            warnings.warn(f"The {rows - before} rows of {name} belong to the partition {paired!r}, which had samples without {name}, and not to {last!r}, the last samples added. Add the rows of each partition in the order of the samples.", stacklevel=3)

    def check_row_counts(self) -> None:
        """Refuse targets or metadata that cannot be paired with the samples. A partition can have none at all."""
        partitions = self._rows["partition"][~self._copies()].map(str).tolist()
        nio.check_paired(0 if self._raw is None else len(self._raw), "targets", partitions)
        nio.check_paired(len(self._metadata), "metadata", partitions)

    def __str__(self) -> str:
        lines = [f"[Dataset] {self.name}" + (f" ({self.task_type})" if self.task_type else "")]
        lines.append(f"Samples: {self.num_samples} ({', '.join(f'{part}: {len(rows)}' for part, rows in self._parts().items())}; {int(self._copies().sum())} copies)")
        for source, x in enumerate(self._x):
            unit = f" in {self._units[source]}" if self._units[source] in ("nm", "cm-1") else ""
            lines.append(f"Source {source}: {x.shape[1]} columns{unit}, {self.signal_type(source).value}")
        lines.append(f"Targets: {0 if self._raw is None else self._raw.shape[1]}")
        lines.append(f"Metadata: {', '.join(self.metadata_columns) or 'none'}")
        return "\n".join([*lines, *([f"Folds: {[(len(train), len(rows)) for train, rows in self.folds]}"] if self.folds else [])])

    def print_summary(self) -> None:
        """Write what the dataset holds."""
        for line in str(self).splitlines():
            logger.info(line)


def view(rows: dict[str, Any], matrices: list[np.ndarray]) -> SpectroDataset:
    """These rows of IO as a `SpectroDataset`, partition by partition."""
    rows, order = nio.place_rows(rows)
    dataset: SpectroDataset = nio.fill(SpectroDataset(rows["name"]), rows, matrices if order is None else [matrix[order] for matrix in matrices])
    dataset._groups_column = rows["groups"]
    return dataset


def _column(cells: pd.Series) -> pd.Series:
    """The column as a record holds it, by the rule of IO. A column of numbers, truth values or dates of pandas stays as it is."""
    if cells.notna().all() or pd.api.types.infer_dtype(cells) in ("datetime", "datetime64"):
        cells = cells.infer_objects()
    if cells.dtype.kind in "biufMm":
        return cells
    read = nio.metadata_column(nio.metadata_cells(cells.tolist()))
    return pd.Series(read, index=cells.index, dtype=float if any(isinstance(cell, float) for cell in read) else object)
