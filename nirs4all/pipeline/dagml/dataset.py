"""Host-dataset materialization for the dag-ml backend.

Accept ANY input ``nirs4all.run()`` takes (path / config / DatasetConfigs / live SpectroDataset /
array / tuple), build the host ``SpectroDataset``, and resolve how the subprocess adapter
re-materializes the byte-identical dataset (reloadable path vs. pickle).
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Mapping
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from nirs4all.data.config import DatasetConfigs

from .identity import mint_identity

_DATASET_TRANSPORT_PREPARED: ContextVar[bool] = ContextVar("dagml_dataset_transport_prepared", default=True)


def _require_prepared_dataset_transport() -> None:
    """Refuse a late CLI dispatch when this run only prepared live native data."""
    if not _DATASET_TRANSPORT_PREPARED.get():
        raise RuntimeError("DAG-ML execution changed to CLI after native dataset preparation; start a new run with N4A_DAGML_INPROCESS=0")


def _materialize_dataset(dataset: Any) -> Any:
    """Materialize one host dataset for a DAG run.

    The public batch dispatcher expands dataset lists before this call.
    Paths and configuration files go through ``DatasetConfigs``. In-memory
    arrays, tuples and live datasets use their own adapters to preserve
    observations, targets and partition membership.
    """
    # IO owns alignment and typed raw buffers; the host adapter supplies only
    # the target/index interfaces used by the existing DAG execution path.
    import nirs4all_io

    from nirs4all.data.dataset import SpectroDataset

    multimodal_type = getattr(nirs4all_io, "MultimodalDataset", None)
    if multimodal_type is not None and isinstance(dataset, multimodal_type):
        from nirs4all.data.multimodal import MultimodalSpectroDataset

        return MultimodalSpectroDataset(dataset)
    if isinstance(dataset, DatasetConfigs):
        loaded = dataset.get_dataset_at(0)
        loaded.check_row_counts()
        return loaded
    if isinstance(dataset, SpectroDataset):
        dataset.check_row_counts()
        # Augmentation, holdout lowering and chart setup mutate this working copy.
        return copy.deepcopy(dataset)
    if isinstance(dataset, list):
        raise NotImplementedError("engine='dag-ml' runs a single dataset; pass one dataset, not a list of datasets")
    if isinstance(dataset, (np.ndarray, tuple)):
        return _wrap_in_memory_arrays(dataset)
    if isinstance(dataset, dict) and "X" in dataset:
        supplied_metadata = dataset.get("metadata")
        if isinstance(supplied_metadata, dict) and set(dataset) <= {"X", "y", "metadata"}:
            features = dataset["X"]
            if not (isinstance(features, list) and features and all(isinstance(source, np.ndarray) and source.ndim > 1 for source in features)):
                features = np.asarray(features)
            wrapped = _wrap_in_memory_arrays((features, np.asarray(dataset["y"])) if "y" in dataset else features)
            if supplied_metadata:
                names = [str(key) for key in supplied_metadata]
                values = [np.asarray(value).reshape(-1) for value in supplied_metadata.values()]
                if any(len(value) != wrapped.num_samples for value in values):
                    raise ValueError("dataset metadata columns must match X row count")
                # pandas writes an empty cell of a text column as NaN.
                values = [np.where(pd.isna(value), np.asarray(None), value) if value.dtype == object else value for value in values]
                wrapped.add_metadata(pl.DataFrame(dict(zip(names, values, strict=True))))
            return wrapped
        # The public array mapping uses X/y; the file/config loader uses
        # partition-prefixed keys. In particular an unnormalized lowercase y
        # was ignored by that loader, producing an all-NaN target matrix.
        normalized = dict(dataset)
        if "train_x" in normalized or ("y" in normalized and "train_y" in normalized):
            raise ValueError("dataset must not mix X/y and train_x/train_y declarations")
        normalized["train_x"] = normalized.pop("X")
        if "y" in normalized:
            normalized["train_y"] = normalized.pop("y")
        groups = normalized.pop("groups", None)
        columns = _take_metadata_columns(normalized)
        if groups is not None:
            groups = np.asarray(groups).reshape(-1)
            if "groups" in columns and columns["groups"].tolist() != groups.tolist():
                raise ValueError("dataset declares two different 'groups': the key 'groups' and the metadata column 'groups'")
            columns["groups"] = groups
        if columns:
            if "train_group" in normalized:
                raise ValueError("dataset must not mix groups/metadata and train_group declarations")
            # The loader keeps these columns aligned with X when it removes rows.
            rows = {len(values) for values in columns.values()}
            if len(rows) > 1:
                raise ValueError("dataset metadata columns and groups must match X row count")
            normalized["train_group"] = pd.DataFrame(columns)
        _warn_about_unused_keys(normalized)
        spectro = DatasetConfigs(normalized).get_dataset_at(0)
        spectro._groups_column = "groups" if groups is not None else None
        return spectro
    return DatasetConfigs(dataset).get_dataset_at(0)


def _take_metadata_columns(normalized: dict[str, Any]) -> dict[str, np.ndarray]:
    """Remove the ``metadata`` mapping or DataFrame of an array dataset and return its columns."""
    metadata = normalized.get("metadata")
    if not isinstance(metadata, (Mapping, pd.DataFrame)):
        return {}
    del normalized["metadata"]
    return {str(name): np.asarray(values).reshape(-1) for name, values in metadata.items()}


def _warn_about_unused_keys(config: dict[str, Any]) -> None:
    """Warn about the keys next to ``X`` and ``y`` that no loader reads."""
    from nirs4all.data.loaders.loader import _LOADING_PARAM_KEYS, _TABLE_OPTIONS
    from nirs4all.data.parsers.normalizer import ConfigNormalizer

    aliases = ConfigNormalizer._key_alias_map()
    read = {*aliases.values(), *_LOADING_PARAM_KEYS, "target_column", "partition", "partitions"} - {"targets", "metadata"}
    if isinstance(config["train_x"], (str, Path)):
        read.update(_TABLE_OPTIONS)
    unused = [key for key, value in config.items() if value is not None and aliases.get(ConfigNormalizer._normalize_key(key), key) not in read]
    if unused:
        warnings.warn(
            f"The dataset key(s) {', '.join(map(repr, unused))} are not used. Next to 'X' and 'y', a run reads 'groups' and 'metadata' "
            "(one value per row) and the settings of a dataset configuration, for example 'repetition' and 'task_type'.",
            UserWarning, stacklevel=2,
        )
    for key in unused:
        del config[key]


def _wrap_in_memory_arrays(dataset: np.ndarray | tuple) -> Any:
    """Build a ``SpectroDataset`` from a feature array or an ``(X, y[, info])`` tuple.

    A bare array supplies test rows for prediction. A tuple supplies training
    rows unless its third element declares explicit partitions. The key
    ``groups`` of that element holds one label per row of ``X`` and becomes
    the metadata column ``groups``. In a tuple, a list of arrays as ``X``
    holds one array per source.
    """
    from nirs4all.data.dataset import SpectroDataset

    spectro = SpectroDataset(name="array_dataset")
    if isinstance(dataset, np.ndarray):
        spectro.add_samples(dataset, indexes={"partition": "test"})
        return spectro

    x = dataset[0]
    y = dataset[1] if len(dataset) > 1 else None
    sources = x if isinstance(x, list) else [x]
    if not sources or not all(isinstance(source, np.ndarray) and source.ndim for source in sources):
        raise TypeError("X must be an array, or a list with one array per source")
    if len({len(source) for source in sources}) != 1:
        raise ValueError(f"All sources of X must have the same number of rows, got {[len(source) for source in sources]}")
    if y is not None:
        y = np.asarray(y)  # X and y are paired by position. A pandas object would be selected by its index.
        if not y.ndim or len(sources[0]) != len(y):
            raise ValueError("X and y must have the same number of rows")
    partition_info = dataset[2] if len(dataset) > 2 else None
    if len(dataset) > 3 or not isinstance(partition_info, (dict, type(None))):
        raise TypeError("A dataset tuple is (X, y), (X, y, {'groups': labels}) or (X, y, {'train': rows, 'test': rows}); use {'train_x', 'train_y', 'test_x', 'test_y'} for separate arrays")
    groups = None
    if partition_info is not None and partition_info.get("groups") is not None:
        partition_info = {name: rows for name, rows in partition_info.items() if name != "groups"} or None
        groups = np.asarray(dataset[2]["groups"])
        if groups.shape != (len(sources[0]),):
            raise ValueError(f"'groups' must hold one label for each of the {len(sources[0])} rows of X, got shape {groups.shape}")
    rows = np.arange(len(sources[0]))
    if partition_info is None:
        spectro.add_samples(x, indexes={"partition": "train"})
        if y is not None:
            spectro.add_targets(y)
    else:
        rows = _split_and_add_in_memory(spectro, sources, y, partition_info)
    if groups is not None:
        spectro.add_metadata(pd.DataFrame({"groups": groups[rows]}))
        spectro._groups_column = "groups"
    return spectro


def _split_and_add_in_memory(spectro: Any, sources: list[np.ndarray], y: np.ndarray | None, partition_info: dict[str, Any]) -> np.ndarray:
    """Add features and targets using the same row selection for each partition.

    Integers select prefixes. Resolve masks, slices and negative indices in
    the original row space before assigning any new observation IDs. A lone
    train selector retains the suffix following its last selected source row.
    Return the source rows in the order in which they were added.
    """
    source_rows = np.arange(len(sources[0]))
    partition_indices: dict[str, np.ndarray] = {}
    for name, spec in partition_info.items():
        if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
            if not 0 <= spec <= len(source_rows):
                raise ValueError(f"Invalid partition size for '{name}': {spec}")
            spec = slice(int(spec))
        if not isinstance(spec, (slice, list, np.ndarray)):
            raise ValueError(f"Invalid partition spec for '{name}': {spec}")
        indices = source_rows[spec]
        if indices.ndim != 1:
            raise ValueError(f"Expected a one-dimensional selector for partition '{name}'")
        partition_indices[name] = indices

    if "val" in partition_indices:
        if not len(partition_indices.get("train", ())) or not len(partition_indices["val"]) or y is None:
            raise ValueError("A declared validation partition requires nonempty training and validation rows with targets")
    elif "train" in partition_indices and "test" not in partition_indices:
        train_end = int(partition_indices["train"].max(initial=-1)) + 1
        partition_indices["test"] = source_rows[train_end:]

    if partition_indices and np.any(np.bincount(np.concatenate(list(partition_indices.values()))) > 1):
        raise ValueError("A source row occurs more than once in the partition selectors. "
                         "Use unique, disjoint rows for train and test, and for any declared validation partition.")

    for partition_name, indices_spec in partition_indices.items():
        y_partition = y[indices_spec] if y is not None else None
        if len(indices_spec) > 0:
            spectro.add_samples([source[indices_spec] for source in sources], indexes={"partition": partition_name})
            if y_partition is not None:
                spectro.add_targets(y_partition)
    return np.concatenate(list(partition_indices.values()))


def _dataset_inputs(dataset: Any, spectro: Any, base_dir: Path) -> tuple[str, str | None]:
    """Resolve how the adapter materializes ``spectro``: ``(dataset_path, dataset_pickle)``.

    The adapter (in a subprocess) must materialize the EXACT dataset the host built the
    envelope/identity from — the wire ids are ``f"{content_hash()}.s{sample_int}"``, so any drift in
    the re-loaded dataset's content hash or sample order makes the run wrong (host-audit H-P1-1).

    Prefer the cheap path re-load when it is provably faithful: for a file-path / config input that
    exposes a reloadable path, re-load ``DatasetConfigs(path).get_dataset_at(0)`` IN-PROCESS and keep
    the path ONLY if its identity fingerprint matches the host's. If the input is in-memory (a
    ``SpectroDataset`` / array / tuple, with no reloadable path) OR the path re-load diverges, PICKLE
    the host ``spectro`` and ship it via the existing ``N4A_DAGML_DATASET_PICKLE`` channel — the
    adapter then loads the byte-identical dataset (the same mechanism augmentation/rep-fusion use).
    """
    path = _reloadable_path(dataset)
    if path is not None:
        try:
            reloaded = DatasetConfigs(path).get_dataset_at(0)
            if mint_identity(reloaded).fingerprint == mint_identity(spectro).fingerprint:
                return path, None
        except (IndexError, ValueError, OSError):
            pass  # path not faithfully reloadable — fall through to pickle

    base_dir.mkdir(parents=True, exist_ok=True)
    pickle_path = base_dir / "host_dataset.pkl"
    import pickle

    pickle_path.write_bytes(pickle.dumps(spectro))
    return (path or str(pickle_path)), str(pickle_path)


def _reloadable_path(dataset: Any) -> str | None:
    """A filesystem path the adapter can reload via ``DatasetConfigs(path)``, or ``None``.

    A raw path string / ``Path`` is reloadable as-is; an already-built :class:`DatasetConfigs` (e.g.
    ``DatasetConfigs(folder, repetition="col")``) exposes its source files in ``configs[0]`` — the
    folder-style dataset reloads from the common parent directory of the ``train_x`` file. In-memory
    inputs (``SpectroDataset`` / array / tuple) have no reloadable path and return ``None``.
    """
    if isinstance(dataset, (str, Path)):
        return str(dataset)
    if isinstance(dataset, DatasetConfigs):
        config_dict = dataset.configs[0][0]
        train_x = config_dict.get("train_x")
        if isinstance(train_x, str) and train_x:
            return str(Path(train_x).parent)
    return None
