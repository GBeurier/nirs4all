"""
DatasetConfigs - the datasets of a run and their settings.

IO describes and reads each dataset, with the settings that the arguments of the class replace. The class
keeps the loaded datasets, so that a file is read once.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

import nirs4all_io as nio

from nirs4all.data.dataset import Rows, SpectroDataset, view
from nirs4all.data.signal_type import SignalType, SignalTypeInput, normalize_signal_type


def _declared(
    task_type: Any = "auto", signal_type: SignalTypeInput | None = None, repetition: str | Literal[False] | None = None, aggregate: str | Literal[False] | None = None,
    aggregate_method: str | None = None, aggregate_exclude_outliers: bool | None = None,
) -> dict[str, Any]:
    """The settings of one dataset as arguments of `nirs4all_io.load_rows`. None and "auto" declare nothing."""
    joined = {"column": aggregate, "method": aggregate_method, "exclude_outliers": aggregate_exclude_outliers}
    joined = {name: value for name, value in joined.items() if value is not None}
    rows = {"task_type": None if task_type in (None, "auto") else str(task_type), "repetition": repetition, "aggregate": False if aggregate is False else joined or None}
    signal = SignalType.AUTO if signal_type is None else normalize_signal_type(signal_type)
    return {"signal_type": None if signal == SignalType.AUTO else signal.value, "rows": {name: value for name, value in rows.items() if value is not None}}


def _describe(config: Any, given: dict[str, Any]) -> dict[str, Any]:
    """Describe one item of the configurations of a run, with its settings."""
    if isinstance(config, SpectroDataset):
        return {"input": {"_preloaded_dataset": config}, "rows": {"name": config.name}}
    if not isinstance(config, (str, Path, Mapping)):
        raise ValueError(f"Invalid dataset configuration type: {type(config).__name__}")
    described: dict[str, Any] = nio.describe_rows(config if isinstance(config, (str, Path, dict)) else dict(config), **given)
    return described


def _repetition(settings: Mapping[str, Any]) -> str | None:
    """The column that names the samples with these settings."""
    dataset = SpectroDataset()
    dataset.declare({name: settings.get(name) for name in ("repetition", "aggregate")})
    return dataset.repetition


class DatasetConfigs:
    """Datasets described by files, by a configuration or by arrays. Each one is read when a run needs it."""

    def __init__(
        self,
        configurations: Any,
        task_type: str | list[str] = "auto",
        signal_type: SignalTypeInput | list[SignalTypeInput] | None = None,
        repetition: str | Literal[False] | list[str | Literal[False] | None] | None = None,
        aggregate: str | Literal[False] | list[str | Literal[False] | None] | None = None,
        aggregate_method: str | list[str] | None = None,
        aggregate_exclude_outliers: bool | list[bool] | None = None,
    ):
        """Describe one dataset, or several in a list.

        Every argument replaces the setting of the same name in the configuration. A list gives one value for each dataset.

        Args:
            configurations: A path, a configuration (see "Loading data" in the user guide), a `SpectroDataset`, or a list of them.
            task_type: "regression", "binary_classification" or "multiclass_classification". "auto" lets the targets decide.
            signal_type: The signal of every source, as "absorbance" or "reflectance%".
            repetition: The metadata column whose equal values are scans of one sample. The folds keep them together. By default the
                column of `aggregate`, and False for none. Rows with the same `sample_ids` are scans of one sample in any case.
            aggregate: The metadata column whose rows get one prediction. By default the column of `repetition`, and False for none.
            aggregate_method: "mean", "median" or "vote". By default, the mean of amounts and the vote of classes.
            aggregate_exclude_outliers: Leave out a prediction with a modified z-score above 3.5, in samples with more than two scans.

        Examples:
            >>> DatasetConfigs({"train_x": "data.csv", "train_x_params": {"header_unit": "nm", "delimiter": ";"}, "repetition": "sample_id"})
            >>> DatasetConfigs("path/to/folder", task_type="regression", signal_type="absorbance")
        """
        configurations = nio.as_matrix(configurations)
        items = configurations if isinstance(configurations, list) else [configurations]
        settings: dict[str, Any] = {
            "task_type": task_type, "signal_type": signal_type, "repetition": repetition, "aggregate": aggregate, "aggregate_method": aggregate_method,
            "aggregate_exclude_outliers": aggregate_exclude_outliers,
        }
        for name, value in settings.items():
            if isinstance(value, (list, tuple)) and len(value) != len(items):
                raise ValueError(f"{name} list length ({len(value)}) must match number of datasets ({len(items)})")
        self._given = [_declared(**{name: value[index] if isinstance(value, (list, tuple)) else value for name, value in settings.items()}) for index in range(len(items))]
        self._described = [_describe(item, given) for item, given in zip(items, self._given, strict=True)]
        self.configs: list[tuple[dict[str, Any], str]] = [(one["input"], one["rows"]["name"]) for one in self._described]
        self.max_cache_bytes: int = 2 * 1024 ** 3
        self.cache: dict[int, Rows] = {}
        self._made: dict[int, nio.Dataset] = {}

    @classmethod
    def from_io(cls, inp: Any, *, conventions: list[str] | None = None, base_dir: str | None = None, name: str | None = None, **settings: Any) -> DatasetConfigs:
        """Load any input that `nirs4all_io.load` accepts as one dataset.

        `DatasetConfigs(...)` reads a list as several datasets. Here a list of files is one dataset. The data is read at once.

        Args:
            inp: A folder, a list of files, a configuration, a plan of `nirs4all_io.infer`, or arrays.
            conventions: The names of the conventions of `nirs4all_io`, as `["nirs4all-classic"]`.
            base_dir: The folder of relative paths.
            name: The name of the dataset.
            **settings: The settings of the constructor, from `task_type` to `aggregate_exclude_outliers`.
        """
        return cls(view(*nio.load_rows(inp, conventions=conventions, base_dir=base_dir, name=name, limits="unlimited", **_declared(**settings))))

    def iter_datasets(self) -> Iterator[SpectroDataset]:
        """Read the datasets one after the other."""
        return (self.get_dataset_at(index) for index in range(len(self.configs)))

    def get_datasets(self) -> list[SpectroDataset]:
        """Read all the datasets."""
        return list(self.iter_datasets())

    def get_dataset(self, config: Any, name: str) -> SpectroDataset:
        """Read the dataset of an entry of `configs`."""
        for index, (own, own_name) in enumerate(self.configs):
            if own is config and own_name == name:
                return self.get_dataset_at(index)
        raise ValueError(f"`configs` has no entry {name!r} with this configuration. Its names are {[own for _, own in self.configs]}. Read another configuration with DatasetConfigs(config).get_dataset_at(0)")

    def get_dataset_at(self, index: int) -> SpectroDataset:
        """Read one dataset, with its settings. The caller can change it."""
        given = self._config(index).get("_preloaded_dataset")
        dataset = view(*self._read(index)) if given is None else copy.deepcopy(given)
        if given is not None:
            nio.declare_settings(dataset, self._given[index]["rows"])
        if signal := self._given[index]["signal_type"]:
            for source in range(dataset.n_sources):
                dataset.set_signal_type(signal, src=source)
        return dataset

    def declared_at(self, index: int) -> nio.Dataset:
        """One dataset as a run reads it, with its settings."""
        if (given := self._config(index).get("_preloaded_dataset")) is not None:
            return given.declared() if not any(self._given[index].values()) else self.get_dataset_at(index).declared()
        if index not in self._made:
            made = nio.Dataset.of_rows(*self._read(index))
            if index not in self.cache:
                return made
            self._made[index] = made
        return self._made[index]

    def _config(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self.configs):
            raise IndexError(f"Dataset index {index} out of range. Available datasets: 0 to {len(self.configs) - 1}.")
        return self.configs[index][0]

    def _read(self, index: int) -> Rows:
        """Read files or arrays once. Nobody changes the answer."""
        if index in self.cache:
            return self.cache[index]
        rows, matrices = nio.load_rows(**self._described[index], limits="unlimited")
        if sum(x.nbytes for one in [*self.cache.values(), (rows, matrices)] for x in one[1]) <= self.max_cache_bytes:
            self.cache[index] = rows, matrices
        return rows, matrices

    @property
    def repetitions(self) -> list[str | None]:
        """The repetition column that the settings of each dataset name."""
        return [self.get_dataset_at(index).repetition if "_preloaded_dataset" in one["input"] else _repetition(one["rows"]) for index, one in enumerate(self._described)]
