"""
DatasetConfigs - the datasets of a run and their settings.

The class holds one IO specification for each dataset, applies the settings that its arguments
override, and keeps the loaded datasets, so that a file is read once.
"""

from __future__ import annotations

import copy
import warnings
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.reading import DatasetDescription, describe, is_array_input, read
from nirs4all.data.signal_type import SignalType, SignalTypeInput, normalize_signal_type


def _describe(config: Any) -> DatasetDescription:
    """Describe one item of the configurations of a run."""
    if isinstance(config, SpectroDataset):
        return DatasetDescription({"_preloaded_dataset": config}, config.name, {})
    if not isinstance(config, (str, Path, Mapping)):
        raise ValueError(f"Invalid dataset configuration type: {type(config).__name__}")
    if isinstance(config, Mapping) and is_array_input(config):
        return DatasetDescription(dict(config), "array_dataset", {})
    return describe(config)


class DatasetConfigs:
    """Datasets described by files, by a configuration or by arrays. Each one is read when a run needs it."""

    def __init__(
        self,
        configurations: Any,
        task_type: str | list[str] = "auto",
        signal_type: SignalTypeInput | list[SignalTypeInput] | None = None,
        repetition: str | list[str | None] | None = None,
        aggregate: str | bool | list[str | bool | None] | None = None,
        aggregate_method: str | list[str] | None = None,
        aggregate_exclude_outliers: bool | list[bool] | None = None,
    ):
        """Describe one dataset, or several in a list.

        Every argument replaces the setting of the same name in the configuration. A list gives one value for each dataset.

        Args:
            configurations: A path, a configuration (see "Loading data" in the user guide), a `SpectroDataset`, or a list of them.
            task_type: "regression", "binary_classification" or "multiclass_classification". "auto" lets the targets decide.
            signal_type: The signal of every source, as "absorbance" or "reflectance%".
            repetition: The metadata column whose equal values are scans of one sample. The folds keep them together, and
                `aggregate` takes the same column.
            aggregate: The metadata column whose rows get one prediction, or True for the rows with the same target.
            aggregate_method: "mean", "median" or "vote". By default, the mean of amounts and the vote of classes.
            aggregate_exclude_outliers: Leave out a prediction with a modified z-score above 3.5, in samples with more than two scans.

        Examples:
            >>> DatasetConfigs({"train_x": "data.csv", "train_x_params": {"header_unit": "nm", "delimiter": ";"}, "repetition": "sample_id"})
            >>> DatasetConfigs("path/to/folder", task_type="regression", signal_type="absorbance")
        """
        items = configurations if isinstance(configurations, list) else [configurations]
        datasets = [_describe(item) for item in items]
        self.configs = [(dataset.spec, dataset.name) for dataset in datasets]
        self.max_cache_bytes: int = 2 * 1024 ** 3
        self.cache: dict[int, SpectroDataset] = {}

        def chosen(name: str, value: Any, unset: Any = None) -> list[Any]:
            if isinstance(value, (list, tuple)) and len(value) != len(datasets):
                raise ValueError(f"{name} list length ({len(value)}) must match number of datasets ({len(datasets)})")
            values = value if isinstance(value, (list, tuple)) else [value] * len(datasets)
            return [dataset.settings.get(name) if one == unset else one for one, dataset in zip(values, datasets, strict=True)]

        settings = {
            "task_type": chosen("task_type", task_type, "auto"), "signal_type": [value and normalize_signal_type(value) for value in chosen("signal_type", signal_type)],
            "repetition": chosen("repetition", repetition), "aggregate": chosen("aggregate", aggregate), "aggregate_method": chosen("aggregate_method", aggregate_method),
            "aggregate_exclude_outliers": chosen("aggregate_exclude_outliers", aggregate_exclude_outliers),
        }
        self._settings: list[dict[str, Any]] = [dict(zip(settings, values, strict=True)) for values in zip(*settings.values(), strict=True)]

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
        described = DatasetDescription(inp, name or "array_dataset", {}) if is_array_input(inp) else describe(inp, name=name, conventions=conventions, base_dir=base_dir)
        configs = cls(read(described.spec, described.name), **settings)
        configs._settings = [{key: described.settings.get(key) if value in (None, "auto") else value for key, value in configs._settings[0].items()}]
        return configs

    def iter_datasets(self) -> Iterator[SpectroDataset]:
        """Read the datasets one after the other."""
        return (self.get_dataset_at(index) for index in range(len(self.configs)))

    def get_datasets(self) -> list[SpectroDataset]:
        """Read all the datasets."""
        return list(self.iter_datasets())

    def get_dataset(self, config: Any, name: str) -> SpectroDataset:
        """Read the dataset of an entry of `configs`."""
        return self.get_dataset_at(next(index for index, (own, own_name) in enumerate(self.configs) if own is config and own_name == name))

    def get_dataset_at(self, index: int) -> SpectroDataset:
        """Read one dataset, with its settings."""
        if index < 0 or index >= len(self.configs):
            raise IndexError(f"Dataset index {index} out of range. Available datasets: 0 to {len(self.configs) - 1}.")
        (config, name), settings = self.configs[index], self._settings[index]
        dataset = self._load(config, name)
        if settings["task_type"] not in (None, "auto"):
            dataset.set_task_type(settings["task_type"])
        if settings["signal_type"] not in (None, SignalType.AUTO):
            for source in range(dataset.n_sources):
                dataset.set_signal_type(settings["signal_type"], src=source)
        repetition, aggregate = settings["repetition"], settings["aggregate"]
        if repetition is not None:
            dataset.set_repetition(repetition)
            aggregate = repetition if aggregate is None else aggregate
        if aggregate is not None:
            dataset.set_aggregate(aggregate)
            if isinstance(aggregate, str) and aggregate != "y" and dataset.repetition is None:
                dataset.set_repetition(aggregate)
        if settings["aggregate_method"] is not None:
            dataset.set_aggregate_method(settings["aggregate_method"])
        if settings["aggregate_exclude_outliers"]:
            dataset.set_aggregate_exclude_outliers(True)
        if isinstance(aggregate, str) and aggregate != "y" and dataset.n_sources > 1 and "_preloaded_dataset" not in config:
            warnings.warn(
                f"{aggregate!r} describes the rows of all {dataset.n_sources} sources of dataset {name!r}. The sources are paired by position: "
                "row i must be the same scan of the same sample in each source. The loader cannot check this.",
                UserWarning, stacklevel=2,
            )
        return dataset

    def _load(self, config: Any, name: str) -> SpectroDataset:
        """Read a dataset once. The caller gets a copy, which it can change."""
        dataset = config.get("_preloaded_dataset")
        if dataset is None and (dataset := self.cache.get(id(config))) is None:
            dataset = read(config, name)
            if sum(x.nbytes for one in [*self.cache.values(), dataset] for x in one._x) <= self.max_cache_bytes:
                self.cache[id(config)] = dataset
        loaded: SpectroDataset = copy.deepcopy(dataset)
        return loaded

    @property
    def repetitions(self) -> list[str | None]:
        """The repetition column of each dataset."""
        return [settings["repetition"] for settings in self._settings]
