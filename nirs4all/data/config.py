"""
DatasetConfigs - the datasets of a run and their settings.

The class holds one IO specification for each dataset, applies the settings that its arguments
override, and keeps the loaded datasets, so that a file is read once.
"""

import copy
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import nirs4all_io as nio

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

    def __init__(
        self,
        configurations: Any,
        task_type: str | list[str] = "auto",
        signal_type: SignalTypeInput | list[SignalTypeInput] | None = None,
        repetition: str | list[str | None] | None = None,
        aggregate: str | bool | list[str | bool | None] | None = None,
        aggregate_method: str | list[str] | None = None,
        aggregate_exclude_outliers: bool | list[bool] | None = None
    ):
        '''Initialize dataset configurations.

        Args:
            configurations: Dataset configuration(s) as path(s), dict(s), or list of either.
                Configuration dicts can include:
                - 'task_type': "regression", "binary_classification", "multiclass_classification", "auto"
                - 'aggregate': Sample aggregation column name, True for y-based, or None
                - 'train_x_params' or 'global_params' with:
                    - header_unit: "cm-1", "nm", "none", "text", "index"
                    - signal_type: "absorbance", "reflectance", "reflectance%", "transmittance", etc.
                    - delimiter, decimal_separator, has_header, na_policy, etc.

            task_type: Force task type. Can be:
                - A single string applied to all datasets
                - A list of strings (one per dataset)
                Valid values per dataset:
                - 'auto': Use config value or automatic detection (default)
                - 'regression': Force regression task
                - 'binary_classification': Force binary classification task
                - 'multiclass_classification': Force multiclass classification task
                Note: Constructor parameter overrides config dict value (except 'auto').

            signal_type: Override signal type for spectral data (applied after config loading).
                - A single value applied to all datasets/sources
                - A list of values (one per dataset)
                - None: Use config value or auto-detect (default)
                This parameter overrides any signal_type specified in the config.
                Valid values: 'absorbance', 'reflectance', 'reflectance%',
                'transmittance', 'transmittance%', 'auto', etc.

            repetition: Column name identifying sample repetitions (multiple spectral
                measurements of the same physical sample).
                - None (default): No repetition grouping
                - str: Metadata column name (e.g., 'Sample_ID', 'ID')
                - list: Per-dataset settings (must match number of datasets)
                When set, splits will automatically group by this column to prevent
                data leakage, and prediction aggregation is automatically enabled
                using the same column. This is the preferred way to handle repeated
                measurements.

            aggregate: Aggregation column for prediction reporting. Normally set
                automatically from ``repetition``. Use this parameter only when
                the aggregation column differs from the repetition column.
                - None (default): Inherit from ``repetition`` if set, otherwise no aggregation
                - True: Aggregate by target values (y_true)
                - str: Aggregate by specified metadata column
                - list: Per-dataset settings (must match number of datasets)

            aggregate_method: Aggregation method for combining predictions.
                - None (default): Use 'mean' for regression, 'vote' for classification
                - 'mean': Average predictions within each group
                - 'median': Median prediction within each group
                - 'vote': Majority voting (for classification)
                - list: Per-dataset methods (must match number of datasets)

            aggregate_exclude_outliers: Whether to exclude outliers before aggregation.
                In each sample with more than two scans, leaves out the predictions
                with a modified z-score (median and MAD) above 3.5. Not for classes.
                - None/False (default): No outlier exclusion
                - True: Exclude outliers
                - list: Per-dataset settings (must match number of datasets)

        Example:
            # Via config dict (preferred for per-source control):
            config = {
                "train_x": "/path/to/data.csv",
                "task_type": "regression",
                "repetition": "sample_id",
                "train_x_params": {
                    "header_unit": "nm",
                    "signal_type": "reflectance",
                    "delimiter": ";"
                }
            }
            configs = DatasetConfigs(config)

            # Or via constructor parameter (overrides config):
            configs = DatasetConfigs("/path/to/folder", task_type="regression")
            configs = DatasetConfigs("/path/to/folder", signal_type="absorbance")
            configs = DatasetConfigs("/path/to/folder", repetition="sample_id")
        '''
        items = configurations if isinstance(configurations, list) else [configurations]
        self._fill([_describe(item) for item in items], task_type, signal_type, repetition, aggregate, aggregate_method, aggregate_exclude_outliers)

    def _fill(
        self, datasets: list[DatasetDescription], task_type: Any, signal_type: Any, repetition: Any, aggregate: Any, aggregate_method: Any, aggregate_exclude_outliers: Any,
    ) -> None:
        """Set the datasets and their settings. A given argument wins over the setting of the configuration."""
        self.configs = [(dataset.spec, dataset.name) for dataset in datasets]
        self.max_cache_bytes: int = 2 * 1024 ** 3
        self.cache: dict[int, SpectroDataset] = {}

        def chosen(name: str, value: Any, unset: Any = None) -> list[Any]:
            if isinstance(value, (list, tuple)) and len(value) != len(datasets):
                raise ValueError(f"{name} list length ({len(value)}) must match number of datasets ({len(datasets)})")
            values = value if isinstance(value, (list, tuple)) else [value] * len(datasets)
            return [dataset.settings.get(name) if one == unset else one for one, dataset in zip(values, datasets, strict=True)]

        self._task_types: list[str] = [value or "auto" for value in chosen("task_type", task_type, "auto")]
        self._signal_type_overrides: list[SignalType | None] = [None if value is None else normalize_signal_type(value) for value in chosen("signal_type", signal_type)]
        self._aggregates: list[str | bool | None] = chosen("aggregate", aggregate)
        self._aggregate_methods: list[str | None] = chosen("aggregate_method", aggregate_method)
        self._aggregate_exclude_outliers: list[bool] = [bool(value) for value in chosen("aggregate_exclude_outliers", aggregate_exclude_outliers)]
        self._repetitions: list[str | None] = chosen("repetition", repetition)

    @classmethod
    def from_spectrodataset(cls, dataset: "SpectroDataset") -> "DatasetConfigs":
        """Create a DatasetConfigs wrapping a single pre-loaded SpectroDataset."""
        return cls.from_spectrodatasets([dataset])

    @classmethod
    def from_spectrodatasets(cls, datasets: list["SpectroDataset"]) -> "DatasetConfigs":
        """Create a DatasetConfigs wrapping a list of pre-loaded SpectroDatasets."""
        return cls(list(datasets))

    @classmethod
    def from_io(
        cls,
        inp: Any,
        *,
        conventions: list[str] | None = None,
        base_dir: str | None = None,
        name: str | None = None,
        task_type: str = "auto",
        signal_type: SignalTypeInput | None = None,
        repetition: str | None = None,
        aggregate: str | bool | None = None,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool | None = None,
    ) -> "DatasetConfigs":
        """Load any input that ``nirs4all_io.load`` accepts as one dataset.

        ``DatasetConfigs(...)`` reads a list as several datasets. Here a list of files is one dataset.
        The data is read at once.

        Args:
            inp: Any input ``nio.load`` accepts — a directory, file list/glob,
                config dict/JSON/YAML, ``DatasetSpec``/``DatasetPlan``, or
                in-memory arrays.
            conventions: Optional convention-profile names forwarded to
                ``nio.load`` (e.g. ``["nirs4all-classic"]``).
            base_dir: Optional base directory for relative inputs.
            name: Optional dataset name override.
            task_type: Force task type, overriding io-side inference. ``"auto"``
                (default) keeps the inferred type. Same vocabulary as the
                constructor (``"regression"`` / ``"binary_classification"`` /
                ``"multiclass_classification"``).
            signal_type: Override spectral signal type on every source.
            repetition: Column name identifying sample repetitions.
            aggregate: Prediction-aggregation column (or ``True`` for y-based).
            aggregate_method: Aggregation method (``"mean"`` / ``"median"`` /
                ``"vote"``).
            aggregate_exclude_outliers: Exclude outliers (modified z-score) before
                aggregation. ``None`` (default) inherits any config-level value;
                an explicit ``True``/``False`` overrides it (so ``False`` can
                cancel a config-level ``True``), matching the constructor.

        Returns:
            A ``DatasetConfigs`` wrapping the io-materialized ``SpectroDataset``.
        """
        described = DatasetDescription(inp, name or "array_dataset", {}) if is_array_input(inp) else describe(inp, name=name, conventions=conventions, base_dir=base_dir)
        dataset = read(described.spec, described.name)
        configs = cls.__new__(cls)
        configs._fill([described._replace(spec={"_preloaded_dataset": dataset})], task_type, signal_type, repetition, aggregate, aggregate_method, aggregate_exclude_outliers)
        return configs

    @classmethod
    def from_io_infer(
        cls,
        inp: Any,
        *,
        conventions: list[str] | None = None,
        hints: dict | None = None,
        task_type: str = "auto",
        signal_type: SignalTypeInput | None = None,
        repetition: str | None = None,
        aggregate: str | bool | None = None,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool | None = None,
    ) -> "tuple[DatasetConfigs, Any]":
        """Inspect ``inp`` with ``nirs4all-io``'s inference, then load it.

        ``nio.infer`` is a **planning** API, not a loader: it inspects any input
        and proposes a confidence-scored ``DatasetPlan`` (structure / task type /
        signal type / column roles / sample-id / coverage audit), each decision
        carrying an evidence trace. The plan's scores are uncalibrated rankings,
        not probabilities, so there is **no default-loader oracle** to parity-check
        against — this method surfaces the plan so a caller can review the
        recommendations/warnings before materializing.

        The materialization reuses the plan's ``resolved_spec`` (the spec the
        inference resolved, which ``nio.load`` can execute) through the same
        :meth:`from_io` wrapping path, so every constructor-level override behaves
        identically to :meth:`from_io`.

        Args:
            inp: Any input ``nio.infer`` accepts (a directory, file list/glob,
                or a single tabular file).
            conventions: Optional convention-profile names forwarded to
                ``nio.infer`` (e.g. ``["nirs4all-classic"]`` or ``["bare"]``).
            hints: Optional inference hints forwarded to ``nio.infer``.
            task_type: Force task type, overriding io-side inference (as in
                :meth:`from_io`). ``"auto"`` keeps the inferred type.
            signal_type: Override spectral signal type on every source.
            repetition: Column name identifying sample repetitions.
            aggregate: Prediction-aggregation column (or ``True`` for y-based).
            aggregate_method: Aggregation method.
            aggregate_exclude_outliers: Exclude outliers before aggregation.

        Returns:
            A ``(DatasetConfigs, DatasetPlan)`` pair: the configs wrapping the
            materialized ``SpectroDataset`` and the scored plan that produced it.

        Raises:
            ValueError: If the plan resolved no spec to materialize.
        """
        plan = nio.infer(inp, conventions=conventions, hints=hints)
        if plan.resolved_spec is None:
            raise ValueError(
                f"nirs4all-io could not resolve a loadable spec for the input "
                f"(structure={plan.structure.value if plan.structure else 'unknown'}); "
                f"warnings: {plan.warnings}"
            )

        # The plan names the files that it leaves out, such as an ambiguous test set.
        for message in plan.warnings:
            warnings.warn(message, UserWarning, stacklevel=2)

        # The plan's resolved_spec carries absolute input paths, so from_io needs
        # no base_dir to re-load it. Reuse the from_io override-threading path so
        # io-side inference can still be overridden identically.
        configs = cls.from_io(
            plan.resolved_spec,
            task_type=task_type,
            signal_type=signal_type,
            repetition=repetition,
            aggregate=aggregate,
            aggregate_method=aggregate_method,
            aggregate_exclude_outliers=aggregate_exclude_outliers,
        )
        return configs, plan

    def iter_datasets(self):
        for idx, (config, name) in enumerate(self.configs):
            dataset = self._get_dataset_with_types(
                config, name, self._task_types[idx], self._signal_type_overrides[idx],
                self._aggregates[idx], self._aggregate_methods[idx],
                self._aggregate_exclude_outliers[idx], self._repetitions[idx]
            )
            yield dataset

    def _get_dataset_with_types(
        self,
        config,
        name,
        task_type: str,
        signal_type_override: SignalType | None,
        aggregate: str | bool | None = None,
        aggregate_method: str | None = None,
        aggregate_exclude_outliers: bool = False,
        repetition: str | None = None
    ) -> SpectroDataset:
        """Internal method to get dataset with specific task and signal types.

        Args:
            config: Dataset configuration dict
            name: Dataset name
            task_type: Task type to force ('auto' for no override)
            signal_type_override: Signal type override from constructor (None for no override)
            aggregate: Aggregation setting (None, True, or column name)
            aggregate_method: Aggregation method ('mean', 'median', 'vote')
            aggregate_exclude_outliers: Whether to exclude outliers by the modified z-score before aggregation
            repetition: Column name identifying sample repetitions
        """
        dataset = self._load_dataset(config, name)

        # Apply forced task type if specified (not 'auto')
        if task_type != "auto":
            dataset.set_task_type(task_type, forced=True)

        # Apply constructor-level signal type override if specified
        # This overrides any signal_type from config params
        if signal_type_override is not None and signal_type_override != SignalType.AUTO:
            for src in range(dataset.n_sources):
                dataset.set_signal_type(signal_type_override, src=src, forced=True)

        # Apply repetition setting if specified
        if repetition is not None:
            dataset.set_repetition(repetition)
            # Auto-enable aggregation with same column if not explicitly set
            if aggregate is None:
                dataset.set_aggregate(repetition)

        # Apply aggregation settings if specified
        if aggregate is not None:
            dataset.set_aggregate(aggregate)
            # Auto-enable repetition grouping with same column if neither the user nor the data declare it
            if repetition is None and isinstance(aggregate, str) and aggregate != "y" and dataset.repetition is None:
                dataset.set_repetition(aggregate)
        if aggregate_method is not None:
            dataset.set_aggregate_method(aggregate_method)
        if aggregate_exclude_outliers:
            dataset.set_aggregate_exclude_outliers(True)

        column = next((value for value in (repetition, aggregate) if isinstance(value, str) and value != "y"), None)
        if column is not None and dataset.n_sources > 1 and "_preloaded_dataset" not in config:
            warnings.warn(
                f"{column!r} describes the rows of all {dataset.n_sources} sources of dataset {name!r}. The sources are paired by position: "
                "row i must be the same scan of the same sample in each source. The loader cannot check this.",
                UserWarning, stacklevel=2,
            )

        return dataset

    def _load_dataset(self, config, name) -> SpectroDataset:
        """Return a copy of a dataset, so that the steps of a pipeline never change the loaded one."""
        dataset = config.get("_preloaded_dataset")
        if dataset is None and (dataset := self.cache.get(id(config))) is None:
            dataset = read(config, name)
            known = any(config is own for own, _ in self.configs)
            if known and sum(map(_bytes, [*self.cache.values(), dataset])) <= self.max_cache_bytes:
                self.cache[id(config)] = dataset
        loaded: SpectroDataset = copy.deepcopy(dataset)
        return loaded

    def get_dataset(self, config, name) -> SpectroDataset:
        """Get dataset by config and name.

        Note: When called directly, uses the first task_type (or 'auto' if single dataset).
        For proper per-dataset task_type handling, use iter_datasets() or get_dataset_at().
        """
        # Find the index of this config to get the right task_type, signal_type, and aggregate
        for idx, (cfg, cfg_name) in enumerate(self.configs):
            if cfg is config and cfg_name == name:
                return self._get_dataset_with_types(
                    config, name, self._task_types[idx], self._signal_type_overrides[idx],
                    self._aggregates[idx], self._aggregate_methods[idx],
                    self._aggregate_exclude_outliers[idx], self._repetitions[idx]
                )
        # Fallback: load without forced types
        return self._load_dataset(config, name)

    def get_dataset_at(self, index) -> SpectroDataset:
        if index < 0 or index >= len(self.configs):
            raise IndexError(f"Dataset index {index} out of range. Available datasets: 0 to {len(self.configs)-1}.")
        config, name = self.configs[index]
        return self._get_dataset_with_types(
            config, name, self._task_types[index], self._signal_type_overrides[index],
            self._aggregates[index], self._aggregate_methods[index],
            self._aggregate_exclude_outliers[index], self._repetitions[index]
        )

    @property
    def repetition(self) -> str | None:
        """Get the repetition column name for the first dataset.

        For multi-dataset configurations, use repetitions property instead.

        Returns:
            Column name identifying sample repetitions, or None.
        """
        return self._repetitions[0] if self._repetitions else None

    @property
    def repetitions(self) -> list[str | None]:
        """Get repetition column names for all datasets.

        Returns:
            List of column names (or None) for each dataset.
        """
        return self._repetitions

    def get_datasets(self) -> list[SpectroDataset]:
        return list(self.iter_datasets())


def _bytes(dataset: SpectroDataset) -> int:
    """The memory of the arrays of a dataset."""
    return sum(source._storage.nbytes for source in dataset._features.sources) + sum(targets.nbytes for targets in dataset._targets._data.values())
