"""
DatasetConfigs - Configuration and caching for dataset loading.

This module provides DatasetConfigs class that handles dataset configuration,
name resolution, loader calls, and caching to avoid reloading the same dataset.
"""

import copy
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any, Optional, Union

import pandas as pd

from nirs4all.core.logging import get_logger
from nirs4all.data.dataset import SpectroDataset

logger = get_logger(__name__)
from nirs4all.data.bands import SourceBands, project
from nirs4all.data.config_parser import _load_config_from_file, _normalizer, parse_config
from nirs4all.data.loaders.base import one_header_message
from nirs4all.data.loaders.loader import _reject_unloadable_relation_config, _reject_unsupported_positional_options, handle_data, refuses_missing_targets
from nirs4all.data.signal_type import SignalType, SignalTypeInput, normalize_signal_type


def _is_holdout(config: dict[str, Any]) -> bool:
    """Whether the configuration declares validation rows beside training rows."""
    val_targets = config.get("val_y") is not None or config.get("val_y_filter") is not None
    # Without training rows, ``val_x`` holds rows to predict and needs no target.
    holdout = config.get("val_x") is not None and config.get("train_x") is not None
    if holdout and not val_targets or val_targets and config.get("val_x") is None:
        raise ValueError("A declared validation partition requires both val_x and val_y (or val_y_filter for embedded targets)")
    return holdout


def load_with_io(config: Any, *, base_dir: Any = None, conventions: list[str] | None = None, **options: Any) -> SpectroDataset:
    """Load through nirs4all-io, with ``val_x`` as the validation partition.

    IO reads the flat key ``val_x`` as another name of ``test_x``, but its sources carry
    a validation partition. IO translates the validation keys as those of a test
    partition, and the resulting sources then take their own partition.
    """
    import nirs4all_io as nio

    parsed: Any = config
    if isinstance(config, (str, Path)) and Path(config).suffix.lower() in {".json", ".yaml", ".yml"}:
        parsed = _load_config_from_file(str(config))[0]
    keys = _normalizer._apply_key_aliases(parsed) if isinstance(parsed, dict) else {}
    validation = {key: value for key, value in keys.items() if key.startswith("val_") and value is not None}
    if not validation.keys() & {"val_x", "val_y"}:
        dataset: SpectroDataset = nio.load(config, target="spectrodataset", conventions=conventions, base_dir=base_dir, **options)
        return dataset
    _is_holdout(keys)
    if parsed is not config and base_dir is None:
        base_dir = Path(config).resolve().parent
    shared = {key: value for key, value in keys.items() if not key.startswith(("train_", "val_", "test_")) and key != "folds"}
    held_out = nio.to_spec({**shared, **{f"test_{key[4:]}": value for key, value in validation.items()}}, conventions)["sources"]
    for source in held_out:
        source.update(id=f"val_{source['id'][5:]}", partition="val")
        if source.get("join"):
            source["join"].update({side: f"val_{source['join'][side][5:]}" for side in ("left", "right")})
    spec = nio.to_spec({key: value for key, value in keys.items() if key not in validation}, conventions)
    spec["sources"] = [*spec.get("sources", []), *held_out]
    dataset = nio.load(dict(spec), target="spectrodataset", conventions=conventions, base_dir=base_dir, **options)
    dataset._validation_measures = keys.get("test_x") is None
    return dataset


class DatasetConfigs:

    def __init__(
        self,
        configurations: dict[str, Any] | list[dict[str, Any]] | str | list[str],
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
        user_configs = configurations if isinstance(configurations, list) else [configurations]
        self.configs = []
        self._config_task_types: list[str | None] = []  # task_type from config dicts
        self._config_aggregates: list[str | bool | None] = []  # aggregate from config dicts
        self._config_aggregate_methods: list[str | None] = []  # aggregate_method from config dicts
        self._config_aggregate_exclude_outliers: list[bool | None] = []  # aggregate_exclude_outliers from config dicts
        self._config_repetitions: list[str | None] = []  # repetition from config dicts
        for config in user_configs:
            parsed_config, dataset_name = parse_config(config)
            if parsed_config is not None:
                self.configs.append((parsed_config, dataset_name))
                # Extract task_type from config dict if present
                config_task_type = None
                config_aggregate = None
                config_aggregate_method = None
                config_aggregate_exclude_outliers = None
                config_repetition = None
                if isinstance(parsed_config, dict):
                    config_task_type = parsed_config.get("task_type")
                    config_aggregate = parsed_config.get("aggregate")
                    config_aggregate_method = parsed_config.get("aggregate_method")
                    config_aggregate_exclude_outliers = parsed_config.get("aggregate_exclude_outliers")
                    config_repetition = parsed_config.get("repetition")
                    # If repetition not in config but aggregate is a string, use it as repetition
                    if config_repetition is None and isinstance(config_aggregate, str) and config_aggregate != "y":
                        config_repetition = config_aggregate
                self._config_task_types.append(config_task_type)
                self._config_aggregates.append(config_aggregate)
                self._config_aggregate_methods.append(config_aggregate_method)
                self._config_aggregate_exclude_outliers.append(config_aggregate_exclude_outliers)
                self._config_repetitions.append(config_repetition)
            else:
                raise ValueError(f"Invalid dataset configuration type: {type(config).__name__}")

        self.max_cache_bytes: int = 2 * 1024 ** 3  # 2 GB default
        self.cache: dict[str, Any] = {}
        self._cache_sizes: dict[str, int] = {}  # byte size per cache key
        self._cache_total_bytes: int = 0

        # Normalize task_type to a list matching configs length
        # Priority: constructor parameter > config dict > "auto"
        if isinstance(task_type, str):
            if task_type == "auto":
                # Use config-level task_type if available, otherwise "auto"
                self._task_types = [
                    cfg_tt if cfg_tt is not None else "auto"
                    for cfg_tt in self._config_task_types
                ]
            else:
                # Constructor parameter overrides config
                self._task_types = [task_type] * len(self.configs)
        else:
            if len(task_type) != len(self.configs):
                raise ValueError(
                    f"task_type list length ({len(task_type)}) must match "
                    f"number of datasets ({len(self.configs)})"
                )
            # Per-dataset constructor parameters override config
            self._task_types = [
                tt if tt != "auto" else (self._config_task_types[i] or "auto")
                for i, tt in enumerate(task_type)
            ]

        # Normalize signal_type override to a list matching configs length
        # Note: This is an override; config-level signal_type is handled during loading
        if signal_type is None:
            self._signal_type_overrides: list[SignalType | None] = [None] * len(self.configs)
        elif isinstance(signal_type, (str, SignalType)):
            normalized = normalize_signal_type(signal_type)
            self._signal_type_overrides = [normalized] * len(self.configs)
        else:
            if len(signal_type) != len(self.configs):
                raise ValueError(
                    f"signal_type list length ({len(signal_type)}) must match "
                    f"number of datasets ({len(self.configs)})"
                )
            self._signal_type_overrides = [
                normalize_signal_type(st) if st is not None else None
                for st in signal_type
            ]

        # Normalize aggregate to a list matching configs length
        # Priority: constructor parameter > config dict > None
        if aggregate is None:
            self._aggregates: list[str | bool | None] = list(self._config_aggregates)
        elif isinstance(aggregate, (str, bool)):
            self._aggregates = [aggregate] * len(self.configs)
        else:
            if len(aggregate) != len(self.configs):
                raise ValueError(
                    f"aggregate list length ({len(aggregate)}) must match "
                    f"number of datasets ({len(self.configs)})"
                )
            self._aggregates = [
                agg if agg is not None else self._config_aggregates[i]
                for i, agg in enumerate(aggregate)
            ]

        # Normalize aggregate_method to a list matching configs length
        if aggregate_method is None:
            self._aggregate_methods: list[str | None] = list(self._config_aggregate_methods)
        elif isinstance(aggregate_method, str):
            self._aggregate_methods = [aggregate_method] * len(self.configs)
        else:
            if len(aggregate_method) != len(self.configs):
                raise ValueError(
                    f"aggregate_method list length ({len(aggregate_method)}) must match "
                    f"number of datasets ({len(self.configs)})"
                )
            self._aggregate_methods = [
                meth if meth is not None else self._config_aggregate_methods[i]
                for i, meth in enumerate(aggregate_method)
            ]

        # Normalize aggregate_exclude_outliers to a list matching configs length
        if aggregate_exclude_outliers is None:
            self._aggregate_exclude_outliers: list[bool] = [
                val if val is not None else False
                for val in self._config_aggregate_exclude_outliers
            ]
        elif isinstance(aggregate_exclude_outliers, bool):
            self._aggregate_exclude_outliers = [aggregate_exclude_outliers] * len(self.configs)
        else:
            if len(aggregate_exclude_outliers) != len(self.configs):
                raise ValueError(
                    f"aggregate_exclude_outliers list length ({len(aggregate_exclude_outliers)}) must match "
                    f"number of datasets ({len(self.configs)})"
                )
            self._aggregate_exclude_outliers = [
                val if val is not None else (self._config_aggregate_exclude_outliers[i] if self._config_aggregate_exclude_outliers[i] is not None else False)
                for i, val in enumerate(aggregate_exclude_outliers)
            ]

        # Normalize repetition to a list matching configs length
        # Priority: constructor parameter > config dict > None
        if repetition is None:
            # Use config-level repetition if available
            self._repetitions: list[str | None] = list(self._config_repetitions)
        elif isinstance(repetition, str):
            # Constructor parameter overrides config for all datasets
            self._repetitions = [repetition] * len(self.configs)
        else:
            # List of per-dataset repetition settings
            if len(repetition) != len(self.configs):
                raise ValueError(
                    f"repetition list length ({len(repetition)}) must match "
                    f"number of datasets ({len(self.configs)})"
                )
            # Per-dataset: constructor parameter overrides config when not None
            self._repetitions = [
                rep if rep is not None else self._config_repetitions[i]
                for i, rep in enumerate(repetition)
            ]

    @classmethod
    def from_spectrodataset(cls, dataset: "SpectroDataset") -> "DatasetConfigs":
        """Create a DatasetConfigs wrapping a single pre-loaded SpectroDataset."""
        return cls.from_spectrodatasets([dataset])

    @classmethod
    def from_spectrodatasets(cls, datasets: list["SpectroDataset"]) -> "DatasetConfigs":
        """Create a DatasetConfigs wrapping a list of pre-loaded SpectroDatasets."""
        n = len(datasets)
        configs = cls.__new__(cls)
        configs.configs = [({"_preloaded_dataset": ds}, ds.name) for ds in datasets]
        configs.cache = {}
        configs.max_cache_bytes = 2 * 1024 ** 3
        configs._cache_sizes = {}
        configs._cache_total_bytes = 0
        configs._task_types = ["auto"] * n
        configs._signal_type_overrides = [None] * n
        configs._aggregates = [None] * n
        configs._aggregate_methods = [None] * n
        configs._aggregate_exclude_outliers = [False] * n
        configs._config_task_types = [None] * n
        configs._config_aggregates = [None] * n
        configs._config_aggregate_methods = [None] * n
        configs._config_aggregate_exclude_outliers = [None] * n
        configs._config_repetitions = [None] * n
        configs._repetitions = [None] * n
        return configs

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
        """Opt-in: assemble the input via ``nirs4all-io`` (ADR-17 D-io).

        This is an **additive, opt-in** alternative to the default ``__init__``
        loader path. It hands dataset assembly to the ``nirs4all-io`` bridge
        (``nio.load``), which resolves/infers/configures/materializes the input
        into a ``SpectroDataset`` — the same type the default loader produces.
        nirs4all does not re-implement IO/parsing here; assembly is owned by
        ``nirs4all-io`` (which delegates vendor reads to ``nirs4all-formats``).

        The materialized ``SpectroDataset`` is wrapped through the existing
        preloaded path (``from_spectrodatasets``), so it drops into the rest of
        the pipeline unchanged. The constructor-level overrides are applied
        post-materialization through the same ``_get_dataset_with_types``
        machinery the default ``__init__`` uses, so a caller can override
        io-side inference (e.g. force ``task_type="regression"``) and get the
        same result the default loader produces for the same override.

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

        Raises:
            ImportError: If ``nirs4all-io`` is not installed.
        """
        try:
            import nirs4all_io  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "DatasetConfigs.from_io requires the optional 'nirs4all-io' package; "
                "install it from the sibling repository (pip install -e ../nirs4all-io)."
            ) from e

        dataset = load_with_io(inp, conventions=conventions, base_dir=base_dir, name=name)

        # nio bakes config-level aggregation/repetition state directly into the
        # materialized SpectroDataset, whereas __init__'s _load_dataset leaves it
        # at the dataset defaults and re-derives it through _get_dataset_with_types.
        # Reset that baked state to the same clean baseline so the threading lists
        # below are the single source of aggregation state — matching the default
        # loader exactly (and letting an explicit override, e.g.
        # aggregate_exclude_outliers=False, cancel a config-level True).
        io_aggregate = dataset.aggregate, dataset.aggregate_method, dataset.aggregate_exclude_outliers
        threshold = dataset.aggregate_outlier_threshold
        dataset.set_aggregate(None)
        dataset.set_aggregate_method(None)
        dataset.set_aggregate_exclude_outliers(False)
        dataset.set_repetition(None)

        configs = cls.from_spectrodatasets([dataset])

        # Faithfully reproduce __init__'s override PRECEDENCE for the single
        # materialized dataset: config-level value (from the input config), then
        # the constructor override, then the _get_dataset_with_types auto-
        # inheritance. The input may carry config-level repetition/aggregate/
        # task_type keys exactly the way __init__ reads them — extract them via
        # the same parse_config + key-extraction path __init__ uses (config dict
        # or JSON/YAML config file); directories / file lists / arrays carry
        # none, so the config-level values default to None there.
        cfg_tt, cfg_agg, cfg_meth, cfg_excl, cfg_rep = cls._io_config_level_settings(inp)
        if isinstance(cfg_agg, dict):  # The aggregate block of an IO specification: take what IO has read.
            cfg_agg, cfg_meth, cfg_excl = io_aggregate
            if cfg_excl and aggregate_exclude_outliers is not False and threshold != 0.95:
                raise ValueError(f"aggregate.outlier_threshold: {threshold} is not supported; the scores per sample always use 0.95")

        # task_type (mirror lines for the constructor str branch): constructor
        # value wins unless it is the "auto" sentinel, in which case fall back to
        # the config-level value (or "auto").
        if task_type == "auto":
            configs._task_types = [cfg_tt if cfg_tt is not None else "auto"]
        else:
            configs._task_types = [task_type]

        configs._signal_type_overrides = [
            normalize_signal_type(signal_type) if signal_type is not None else None
        ]

        # repetition: constructor value wins; else config-level (mirror 250-255).
        configs._repetitions = [repetition if repetition is not None else cfg_rep]

        # aggregate: constructor value wins; else config-level (mirror 198-201).
        configs._aggregates = [aggregate if aggregate is not None else cfg_agg]

        # aggregate_method: constructor value wins; else config-level (213-217).
        configs._aggregate_methods = [
            aggregate_method if aggregate_method is not None else cfg_meth
        ]

        # aggregate_exclude_outliers: an explicit bool (incl. False) overrides;
        # None inherits the config-level value (or False). Mirrors 230-236, and
        # is why an explicit False can cancel a config-level True.
        if aggregate_exclude_outliers is None:
            configs._aggregate_exclude_outliers = [cfg_excl if cfg_excl is not None else False]
        else:
            configs._aggregate_exclude_outliers = [aggregate_exclude_outliers]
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
        """Opt-in: inspect ``inp`` with ``nirs4all-io``'s inference, then load it.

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
            ImportError: If ``nirs4all-io`` is not installed.
            ValueError: If the plan resolved no spec to materialize.
        """
        try:
            import nirs4all_io as nio
        except ImportError as e:
            raise ImportError(
                "DatasetConfigs.from_io_infer requires the optional 'nirs4all-io' package; "
                "install it from the sibling repository (pip install -e ../nirs4all-io)."
            ) from e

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

    @staticmethod
    def _io_config_level_settings(
        inp: Any,
    ) -> tuple[str | None, str | bool | None, str | None, bool | None, str | None]:
        """Extract config-level (task_type, aggregate, aggregate_method,
        aggregate_exclude_outliers, repetition) from a ``from_io`` input.

        Mirrors the config-level extraction the default ``__init__`` performs
        (including the "config aggregate string seeds config repetition" rule),
        but only for inputs that actually carry such keys — a config dict or a
        JSON/YAML config file. Directories, file lists and in-memory arrays carry
        none, so every value is ``None`` (matching ``__init__`` for those forms).
        """
        # IO has already validated/materialized its own schema. Read only the
        # root settings; positional schema validation does not apply to IO joins,
        # conventions, or inference plans.
        parsed: dict[str, Any] | None
        if isinstance(inp, dict):
            parsed = inp
        elif isinstance(inp, (str, Path)) and Path(inp).suffix.lower() in {".json", ".yaml", ".yml"}:
            parsed = _load_config_from_file(str(inp))[0]
        elif hasattr(inp, "model_dump"):
            parsed = inp.model_dump(exclude_none=True)
        else:
            parsed = None
        if not isinstance(parsed, dict):
            return None, None, None, None, None
        # An IO plan holds the specification that IO loads. IO also reads other names of the keys, such as ``repeat_by``.
        parsed = _normalizer._apply_key_aliases(parsed.get("resolved_spec") or parsed)
        cfg_tt = parsed.get("task_type")
        cfg_agg = parsed.get("aggregate")
        cfg_meth = parsed.get("aggregate_method")
        cfg_excl = parsed.get("aggregate_exclude_outliers")
        cfg_rep = parsed.get("repetition")
        # If repetition not in config but aggregate is a string, seed repetition
        # from it (same rule as __init__).
        if cfg_rep is None and isinstance(cfg_agg, str) and cfg_agg != "y":
            cfg_rep = cfg_agg
        return cfg_tt, cfg_agg, cfg_meth, cfg_excl, cfg_rep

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

    @staticmethod
    def _make_cache_key(name: str, config: Any) -> str:
        """Create a cache key from dataset name and config parameters.

        Includes config parameters in the key to prevent collisions when the
        same dataset name is loaded with different configuration parameters.

        Args:
            name: Dataset name.
            config: Dataset configuration dict or path string.

        Returns:
            MD5-based cache key string.
        """
        key_parts = [name]
        if isinstance(config, dict):
            # Exclude non-serializable runtime objects from the key
            serializable = {
                k: str(v) for k, v in sorted(config.items())
                if k != "_preloaded_dataset"
            }
            key_parts.append(json.dumps(serializable, sort_keys=True, default=str))
        elif isinstance(config, str):
            key_parts.append(config)
        key_data = "|".join(key_parts)
        return hashlib.md5(key_data.encode()).hexdigest()

    def _cache_set(self, key: str, entry: Any) -> None:
        """Insert into cache with FIFO eviction when byte budget is exceeded."""
        from nirs4all.utils.memory import estimate_cache_entry_bytes

        entry_size = estimate_cache_entry_bytes(entry)

        # Skip caching if single entry exceeds budget
        if entry_size > self.max_cache_bytes:
            return

        # FIFO eviction: remove oldest entries until we have space
        while self._cache_total_bytes + entry_size > self.max_cache_bytes and self.cache:
            oldest_key = next(iter(self.cache))
            self._cache_remove(oldest_key)

        self.cache[key] = entry
        self._cache_sizes[key] = entry_size
        self._cache_total_bytes += entry_size

    def _cache_remove(self, key: str) -> None:
        """Remove an entry from cache and update bookkeeping."""
        self.cache.pop(key, None)
        size = self._cache_sizes.pop(key, 0)
        self._cache_total_bytes -= size

    def _load_dataset(self, config, name) -> SpectroDataset:
        """Load dataset from config, applying config-level signal_type if specified."""
        # Handle preloaded datasets - return a deep copy to avoid mutation across pipeline variants
        if isinstance(config, dict) and "_preloaded_dataset" in config:
            dataset: SpectroDataset = copy.deepcopy(config["_preloaded_dataset"])
            return dataset

        _reject_unloadable_relation_config(config)
        _reject_unsupported_positional_options(config)
        cache_key = self._make_cache_key(name, config)

        dataset = SpectroDataset(name=name)
        holdout = _is_holdout(config)
        cached = self.cache.get(cache_key)
        if cached is None:
            bands: dict[str, list[SourceBands]] = {part: [] for part in ("train", "val", "test") if config.get(f"{part}_x") is not None}
            with one_header_message():
                partitions = {part: handle_data(config, part, bands=bands[part]) for part in bands}
            first_bands = next(iter(bands.values()), [])
            for part in list(bands)[1:]:
                x, *others = partitions[part]
                blocks = x if isinstance(x, list) else [x]
                if len(blocks) == len(first_bands):
                    # The dataset takes the headers of the first partition.
                    blocks = [
                        values[:, project(first, other, f"{part} data of source {source}")]
                        for source, (values, first, other) in enumerate(zip(blocks, first_bands, bands[part], strict=True))
                    ]
                    partitions[part] = (blocks if isinstance(x, list) else blocks[0], *others)
            # All partitions now hold the bands of the first one. Names of complete files are the headers of the dataset.
            cached = partitions, first_bands if any(len(source["kept"]) < source["width"] or not source["names"] or source["sample"] for source in first_bands) else None
            self._cache_set(cache_key, cached)
        partitions, dataset._removed_bands = cached

        # Sample indices and target/metadata rows must refer to the same observations.
        metadata_schema = next(((block[2].columns, block[4]) for block in partitions.values() if block[2] is not None), None)
        first_sources = None
        train_labeled = False
        for part, (x, y, metadata, headers, metadata_headers, unit, signal_type) in partitions.items():
            sources = x if isinstance(x, list) else [x]
            rows = sources[0].shape[0]
            labeled = y is not None and y.size > 0
            if part == "val" and holdout and (not rows or not labeled):
                raise ValueError("A declared validation partition requires nonempty validation features and targets")
            if part == "train":
                train_labeled = labeled
            first = first_sources is None
            if first_sources is None:
                first_sources = sources
            else:
                if len(first_sources) != len(sources):
                    raise ValueError(f"Train/{part} source count mismatch")
                for source, (train, other) in enumerate(zip(first_sources, sources, strict=True)):
                    if train.shape[1] != other.shape[1]:
                        raise ValueError(f"Feature dimension mismatch for source {source}: train has {train.shape[1]}, {part} has {other.shape[1]}")
                if not train_labeled and labeled:
                    raise ValueError(f"Labeled {part} with unlabeled train is not supported: target rows would not align with sample ids. Provide training targets or a test-only dataset.")

            dataset._targets.refuse_missing |= refuses_missing_targets(config, part)
            dataset.add_samples(x, {"partition": part}, headers=headers if first else None, header_unit=unit if first else None)
            if first and signal_type is not None:
                for src, sig_type in enumerate(signal_type if isinstance(signal_type, list) else [signal_type]):
                    if sig_type is not None:
                        dataset.set_signal_type(sig_type, src=src, forced=False)
            if labeled:
                dataset.add_targets(y)
            if metadata is None and metadata_schema is not None:
                columns, metadata_headers = metadata_schema
                metadata = pd.DataFrame(index=range(rows), columns=columns)
            if metadata is not None:
                dataset.add_metadata(metadata, headers=metadata_headers)

        # Set NaN tracking flag based on loaded data
        dataset._may_contain_nan = dataset.has_nan
        dataset._validation_measures = "val" in partitions and "test" not in partitions

        return dataset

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
