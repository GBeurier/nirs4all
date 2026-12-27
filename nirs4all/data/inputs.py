"""Read what a user gives as a dataset: files, a configuration, arrays or a dataset of nirs4all.

This module only says what the user gave: the rows of `nirs4all_io.dataset_item`, and one matrix for each source.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import nirs4all_io as nio
import numpy as np
import pandas as pd

from .config import DatasetConfigs
from .dataset import Rows, SpectroDataset, matrices_of, view


@runtime_checkable
class CatalogDataset(Protocol):
    """A dataset of another package that gives its specification for IO, as those of nirs4all-datasets."""

    def to_io_spec(self) -> Any: ...


def rows_of(data: Any) -> Rows:
    """What a user declared about the rows of one dataset, and the matrix of each source.

    Args:
        data: A `SpectroDataset`, a `DatasetConfigs`, a folder or a configuration file, a configuration, a dataset of nirs4all-datasets, or arrays: `X`, `(X, y)`,
            `(X, y, {"train": rows, "test": rows, "groups": labels})`, or `{"X": X, "y": y, "groups": labels, "sample_ids": names, "metadata": columns}`.
    """
    if isinstance(data, SpectroDataset):
        return data.declared()
    if isinstance(data, (np.ndarray, tuple)):
        return _of_arrays(data)
    return _configs(data).rows_at(0)


def read_dataset(data: Any) -> SpectroDataset:
    """The dataset that `data` names, as in `rows_of`, for reading its rows."""
    if isinstance(data, (np.ndarray, tuple)):
        dataset: SpectroDataset = view(*rows_of(data))
    else:
        dataset = data if isinstance(data, SpectroDataset) else _configs(data).get_dataset_at(0)
    dataset.check_row_counts()
    return dataset


def _configs(data: Any) -> DatasetConfigs:
    if isinstance(data, CatalogDataset):
        data = nio.to_spec(data)
    return data if isinstance(data, DatasetConfigs) else DatasetConfigs(str(data) if isinstance(data, Path) else data)


def array_rows(
    x: Any, y: Any = None, partitions: Mapping[str, Any] | None = None, *, groups: Any = None, metadata: Mapping[Any, Any] | None = None, sample_ids: Any = None,
    name: str | None = None,
) -> Rows:
    """Rows from arrays. `x` can be a list with one matrix for each source. Without partitions, all the rows train."""
    matrices = matrices_of(x)
    count = len(matrices[0])
    columns = {} if metadata is None else nio.metadata_columns(metadata)
    if groups is not None:
        if np.shape(groups) != (count,):
            raise ValueError(f"'groups' must hold one label for each of the {count} rows of X, got shape {np.shape(groups)}")
        columns |= nio.metadata_columns({"groups": groups})
    targets = None if y is None else nio.target_cells(y)
    declared: Rows = nio.load_rows(name=name, matrices=matrices, rows={
        "partitions": {part: _positions(part, rows, count) for part, rows in (partitions or {}).items()}, "targets": [] if targets is None else nio.target_columns(targets),
        "target_dtype": None if targets is None else targets.dtype.name,
        "metadata": columns, "groups": None if groups is None else "groups", "sample_ids": None if sample_ids is None else [str(one) for one in sample_ids],
    })
    return declared


def names_in_metadata(metadata: Mapping[Any, Any] | pd.DataFrame | None, count: int) -> list[str] | None:
    """The names of the rows in the metadata column `sample_id`, as a run reads them: None unless each row has another one."""
    cells = None if metadata is None else metadata.get("sample_id")
    if cells is None:
        return None
    names: list[str] | None = nio.name_samples({"sample_id": np.asarray(cells, dtype=object).tolist()}, ["sample_id"], count)[0]
    return names


def _positions(name: str, rows: Any, count: int) -> int | list[int]:
    """The rows of a partition: a number of first rows, or the positions that a slice, a mask or a list gives."""
    if isinstance(rows, (int, np.integer)) and not isinstance(rows, bool):
        return int(rows)
    if not isinstance(rows, (slice, list, np.ndarray)):
        raise ValueError(f"Invalid partition spec for '{name}': {rows}")
    chosen = np.arange(count)[rows]
    if chosen.ndim != 1:
        raise ValueError(f"Expected a one-dimensional selector for partition '{name}'")
    return list(chosen.tolist())


def _of_arrays(data: np.ndarray | tuple[Any, ...]) -> Rows:
    """An array gives test rows. A tuple gives training rows, unless its third element names the rows of each partition.

    In a tuple, `X` can be a list with one array for each source. The key `groups` of the third element holds one label for each row, which
    becomes the metadata column `groups`.
    """
    if isinstance(data, np.ndarray):
        return array_rows(data, partitions={"test": slice(None)})
    x, y, parts = (*data, None, None)[:3]
    sources = x if isinstance(x, list) else [x]
    if not sources or not all(isinstance(source, np.ndarray) and source.ndim for source in sources):
        raise TypeError("X must be an array, or a list with one array per source")
    if len(data) > 3 or not isinstance(parts, (dict, type(None))):
        raise TypeError("A dataset tuple is (X, y), (X, y, {'groups': labels}) or (X, y, {'train': rows, 'test': rows}); use {'train_x', 'train_y', 'test_x', 'test_y'} for separate arrays")
    parts = dict(parts or {})
    return array_rows(x, y, groups=parts.pop("groups", None), partitions=parts)
