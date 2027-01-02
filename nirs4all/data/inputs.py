"""Read what a user gives as a dataset: files, a configuration, arrays or a dataset of nirs4all.

This module only says what the user gave: what is declared about the rows, and one matrix for each source.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import nirs4all_io as nio
import numpy as np
import pandas as pd

from .config import DatasetConfigs
from .dataset import Rows, SpectroDataset, matrices_of, sources_of, target_table, view


@runtime_checkable
class CatalogDataset(Protocol):
    """A dataset of another package that gives its specification for IO, as those of nirs4all-datasets."""

    def to_io_spec(self) -> Any: ...


def declared_dataset(data: Any) -> nio.Dataset:
    """One dataset of the user, as a run reads it. A `SpectroDataset` and a `DatasetConfigs` keep it for the next call.

    Args:
        data: A `SpectroDataset`, a `DatasetConfigs`, a folder or a configuration file, a configuration, a dataset of nirs4all-datasets, or arrays: `X`, `(X, y)`,
            `(X, y, {"train": rows, "test": rows, "groups": labels})`, or `{"X": X, "y": y, "groups": labels, "sample_ids": names, "metadata": columns}`.
    """
    if isinstance(data, SpectroDataset):
        return data.declared()
    data = nio.as_matrix(data)
    if isinstance(data, (np.ndarray, pd.DataFrame, tuple)):
        return nio.Dataset.of_rows(*_of_arrays(data))
    return _configs(data).declared_at(0)


def read_dataset(data: Any) -> SpectroDataset:
    """The dataset that `data` names, as in `declared_dataset`, for reading its rows."""
    data = nio.as_matrix(data)
    if isinstance(data, (np.ndarray, pd.DataFrame, tuple)):
        dataset: SpectroDataset = view(*_of_arrays(data))
    else:
        dataset = data if isinstance(data, SpectroDataset) else _configs(data).get_dataset_at(0)
    dataset.check_row_counts()
    return dataset


def _configs(data: Any) -> DatasetConfigs:
    if isinstance(data, CatalogDataset):
        data = nio.to_spec(data)
    configs = data if isinstance(data, DatasetConfigs) else DatasetConfigs(str(data) if isinstance(data, Path) else data)
    if len(configs.configs) != 1:
        raise ValueError("give exactly one dataset")
    return configs


def array_rows(
    x: Any, y: Any = None, partitions: Mapping[str, Any] | None = None, *, groups: Any = None, metadata: Mapping[Any, Any] | None = None, sample_ids: Any = None,
    name: str | None = None, target_names: Any = None,
) -> Rows:
    """Rows from arrays. `x` can be a list with one matrix for each source. Without partitions, all the rows train."""
    x = nio.as_matrix(x)
    matrices = matrices_of(x)
    count = len(matrices[0])
    columns = {} if metadata is None else nio.metadata_columns(metadata)
    if groups is not None and not isinstance(groups, str):
        columns.update(nio.metadata_columns({"groups": groups}))
        groups = "groups"
    targets = None if y is None else target_table(y)
    declared: Rows = nio.load_rows(name=name, matrices=matrices, rows={
        "sources": sources_of(x if isinstance(x, (list, tuple)) else [x]),
        "partitions": {part: _positions(part, rows, count) for part, rows in (partitions or {}).items()}, "targets": [] if targets is None else nio.target_columns(targets),
        "counted_targets": nio.counted_columns(y),
        "target_dtype": None if targets is None else targets.dtype.name,
        "target_names": (nio.column_names(y) or []) if target_names is None else list(map(str, target_names)),
        "metadata": columns, "groups": groups, "sample_ids": None if sample_ids is None else nio.metadata_cells(list(sample_ids)),
    })
    return declared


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


def _of_arrays(data: np.ndarray | pd.DataFrame | tuple[Any, ...]) -> Rows:
    """An array gives test rows. A tuple gives training rows, unless its third element names the rows of each partition.

    In a tuple, `X` can be a list with one array for each source. The key `groups` of the third element holds one label for each row, which
    becomes the metadata column `groups`.
    """
    if isinstance(data, (np.ndarray, pd.DataFrame)):
        return array_rows(data, partitions={"test": slice(None)})
    x, y, parts = (*data, None, None)[:3]
    if not isinstance(x, (np.ndarray, pd.DataFrame, list)):
        raise TypeError("X must be an array, or a list with one array per source")
    if len(data) > 3 or not isinstance(parts, (dict, type(None))):
        raise TypeError("A dataset tuple is (X, y), (X, y, {'groups': labels}) or (X, y, {'train': rows, 'test': rows}); use {'train_x', 'train_y', 'test_x', 'test_y'} for separate arrays")
    parts = dict(parts or {})
    return array_rows(x, y, groups=parts.pop("groups", None), partitions=parts)
