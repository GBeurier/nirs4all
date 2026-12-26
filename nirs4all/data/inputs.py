"""Read what a user gives as a dataset: files, a configuration, arrays or a dataset of nirs4all."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import nirs4all_io as nio
import numpy as np
import pandas as pd

from .config import DatasetConfigs
from .dataset import SpectroDataset


def read_dataset(data: Any) -> SpectroDataset:
    """Read one dataset.

    Args:
        data: A `SpectroDataset`, a `DatasetConfigs`, a folder or a configuration file, a configuration, or arrays: `X`, `(X, y)`,
            `(X, y, {"train": rows, "test": rows, "groups": labels})`, or `{"X": X, "y": y, "groups": labels, "sample_ids": names, "metadata": columns}`.
    """
    if isinstance(data, DatasetConfigs):
        data = data.get_dataset_at(0)
    if isinstance(data, SpectroDataset):
        data.check_row_counts()
        return data
    if isinstance(data, (np.ndarray, tuple)):
        return _of_arrays(data)
    if isinstance(data, Mapping) and "X" in data:
        return _of_mapping(data)
    return DatasetConfigs(str(data) if isinstance(data, Path) else data).get_dataset_at(0)


def _of_mapping(data: Mapping[str, Any]) -> SpectroDataset:
    """Arrays by name. The other keys are those of a dataset configuration, whose loader keeps the columns aligned with `X` when it removes rows."""
    config = {name: value for name, value in data.items() if name not in ("X", "y", "groups")}
    if "train_x" in config or ("y" in data and "train_y" in config):
        raise ValueError("dataset must not mix X/y and train_x/train_y declarations")
    config["train_x"] = data["X"]
    if "y" in data:
        config["train_y"] = data["y"]
    columns: dict[str, np.ndarray] = {}
    if isinstance(data.get("metadata"), (Mapping, pd.DataFrame)):
        columns = {str(name): np.asarray(values).reshape(-1) for name, values in config.pop("metadata").items()}
    if (groups := data.get("groups")) is not None:
        groups = np.asarray(groups).reshape(-1)
        if "groups" in columns and columns["groups"].tolist() != groups.tolist():
            raise ValueError("dataset declares two different 'groups': the key 'groups' and the metadata column 'groups'")
        columns["groups"] = groups
    if (names := config.pop("sample_ids", None)) is not None:
        columns["sample_ids"] = np.asarray(names).reshape(-1)
    if columns:
        if "train_group" in config:
            raise ValueError("dataset must not mix groups/metadata and train_group declarations")
        if len({len(values) for values in columns.values()}) > 1:
            raise ValueError("dataset metadata columns and groups must match X row count")
        config["train_group"] = pd.DataFrame(columns)
    # IO reads tables under these names. Here they are columns of the arrays.
    if unused := [key for key, name in nio.canonical_keys(config).items() if config[key] is not None and name in (None, "targets", "metadata")]:
        warnings.warn(
            f"The dataset key(s) {', '.join(map(repr, unused))} are not used. Next to 'X' and 'y', a run reads 'groups', 'sample_ids' and 'metadata' "
            "(one value per row) and the settings of a dataset configuration, for example 'repetition' and 'task_type'.",
            UserWarning, stacklevel=2,
        )
    dataset = DatasetConfigs({key: value for key, value in config.items() if key not in unused}).get_dataset_at(0)
    dataset._groups_column = None if groups is None else "groups"
    if names is not None:
        dataset.set_identity_columns(sample_id="sample_ids")
    return dataset


def _of_arrays(data: np.ndarray | tuple[Any, ...]) -> SpectroDataset:
    """An array gives test rows. A tuple gives training rows, unless its third element names the rows of each partition.

    In a tuple, `X` can be a list with one array for each source. The key `groups` of the third element holds one label for each row, which
    becomes the metadata column `groups`.
    """
    dataset = SpectroDataset(name="array_dataset")
    if isinstance(data, np.ndarray):
        dataset.add_samples(data, indexes={"partition": "test"})
        return dataset
    x, y, parts = (*data, None, None)[:3]
    sources = x if isinstance(x, list) else [x]
    if not sources or not all(isinstance(source, np.ndarray) and source.ndim for source in sources):
        raise TypeError("X must be an array, or a list with one array per source")
    count = len(sources[0])
    if any(len(source) != count for source in sources):
        raise ValueError(f"All sources of X must have the same number of rows, got {[len(source) for source in sources]}")
    if y is not None:
        y = np.asarray(y)  # X and y are paired by position. A pandas object would be selected by its index.
        if not y.ndim or len(y) != count:
            raise ValueError("X and y must have the same number of rows")
    if len(data) > 3 or not isinstance(parts, (dict, type(None))):
        raise TypeError("A dataset tuple is (X, y), (X, y, {'groups': labels}) or (X, y, {'train': rows, 'test': rows}); use {'train_x', 'train_y', 'test_x', 'test_y'} for separate arrays")
    parts = dict(parts or {})
    groups = parts.pop("groups", None)
    if groups is not None and np.shape(groups) != (count,):
        raise ValueError(f"'groups' must hold one label for each of the {count} rows of X, got shape {np.shape(groups)}")
    chosen = _partitions(parts, count, y is not None) if parts else {"train": np.arange(count)}
    for part, rows in chosen.items():
        if len(rows):
            dataset.add_samples([source[rows] for source in sources], indexes={"partition": part})
            if y is not None:
                dataset.add_targets(y[rows])
    if groups is not None:
        dataset.add_metadata(pd.DataFrame({"groups": np.asarray(groups)[np.concatenate(list(chosen.values()))]}))
        dataset._groups_column = "groups"
    return dataset


def _partitions(given: Mapping[str, Any], count: int, targets: bool) -> dict[str, np.ndarray]:
    """The rows of each partition, from a number of first rows, a slice, a mask or positions.

    A `train` alone leaves the rows after its last one for `test`.
    """
    rows, chosen = np.arange(count), {}
    for name, given_rows in given.items():
        if isinstance(given_rows, (int, np.integer)) and not isinstance(given_rows, bool):
            if not 0 <= given_rows <= count:
                raise ValueError(f"Invalid partition size for '{name}': {given_rows}")
            given_rows = slice(int(given_rows))
        if not isinstance(given_rows, (slice, list, np.ndarray)):
            raise ValueError(f"Invalid partition spec for '{name}': {given_rows}")
        chosen[name] = rows[given_rows]
        if chosen[name].ndim != 1:
            raise ValueError(f"Expected a one-dimensional selector for partition '{name}'")
    if "val" in chosen:
        if not len(chosen.get("train", ())) or not len(chosen["val"]) or not targets:
            raise ValueError("A declared validation partition requires nonempty training and validation rows with targets")
    elif "train" in chosen and "test" not in chosen:
        chosen["test"] = rows[int(chosen["train"].max(initial=-1)) + 1:]
    if np.any(np.bincount(np.concatenate(list(chosen.values()))) > 1):
        raise ValueError("A source row occurs more than once in the partition selectors. "
                         "Use unique, disjoint rows for train and test, and for any declared validation partition.")
    return chosen
