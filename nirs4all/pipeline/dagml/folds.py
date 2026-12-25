"""Host-side CV split + fold construction for the dag-ml backend.

dag-ml has no runtime splitter, so the host owns the split: fetch the real X/y for the CV pool
(identity-keyed, in request order), call the splitter, and materialize the FoldSet's sample-int
folds — including group-aware folds for repetition datasets and the exclude-aware fold variant.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import fields, replace
from typing import Any, cast

import numpy as np
from sklearn.model_selection import PredefinedSplit

from .errors import DagMlUnsupported
from .steps import DagMlSplitStep, FoldFileDagMlSplitStep, FrozenDagMlSplitStep, _uses_split_features


def _distance_transform(step: Any, features: np.ndarray) -> np.ndarray:
    """Compute one X-only step for partitioning, without sharing state with the model."""
    from n4m import roles
    from n4m.transform.scatter import SNV
    from n4m.transform.smoothing import SavitzkyGolay as MethodsSavitzkyGolay
    from sklearn.base import clone
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

    stateless = (SNV, MethodsSavitzkyGolay)
    learned = (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler, PCA)
    if isinstance(step, type):
        step = step()
    if type(step) in learned:
        # Estimate only the partitioner's geometry on the calibration pool.
        # Neither the temporary estimator nor its matrix reaches model training.
        return np.asarray(clone(step).fit_transform(features if step.copy else features.copy()))
    # The role instances require fitted width state. Use their stateless Methods
    # kernels with the same parameters, and refuse any unrepresentable policy.
    if type(step) is roles.SNV:
        params = step.get_params()
        if params.pop("zero_spread") != "unscaled":
            raise DagMlUnsupported("Split distances require SNV zero_spread='unscaled'")
        step = SNV(**params)
    elif type(step) is roles.SavitzkyGolay:
        step = MethodsSavitzkyGolay(**step.get_params())
    elif isinstance(step, roles.NativeTransformer) and step._method_id.startswith("preprocessing."):
        if "required" in step.input_requirements().values():
            raise DagMlUnsupported("Split preprocessing requires an X-only transform")
        return np.asarray(clone(step).fit_transform(features))
    elif type(step) not in stateless:
        raise DagMlUnsupported(
            "Split distances require X-only Methods preprocessing, row-wise SNV, Savitzky-Golay, PCA or a supported sklearn scaler. "
            "Place the splitter before unsupported preprocessing to fit it within each fold."
        )
    return np.asarray(step.transform(features))


def _metadata_split_features(criterion: dict[str, Any], features: np.ndarray, spectro: Any, pool: list[int]) -> np.ndarray:
    """Apply the X-only transforms of each metadata value to its own calibration rows, in pool order."""
    from .identity import mint_identity
    from .run_paths import _branch_metadata, _separation_preproc_steps_for_branch

    key = str(criterion["by_metadata"])
    metadata, _ = _branch_metadata(spectro, mint_identity(spectro), "by_metadata", key)
    labels = np.asarray([metadata[key][int(sample)] for sample in pool])
    output = None
    for value in dict.fromkeys(labels):
        selected = labels == value
        transformed = features[selected]
        for operator in _separation_preproc_steps_for_branch(criterion["steps"], value):
            transformed = _distance_transform(operator, transformed)
            if transformed.ndim != 2 or len(transformed) != np.count_nonzero(selected):
                raise DagMlUnsupported("Split preprocessing must preserve calibration rows")
        if output is None:
            output = np.empty((len(pool), transformed.shape[1]), dtype=transformed.dtype)
        elif transformed.shape[1] != output.shape[1]:
            raise DagMlUnsupported("Split preprocessing branches require matching feature widths")
        elif not np.can_cast(transformed.dtype, output.dtype):
            output = output.astype(np.result_type(transformed, output))
        output[selected] = transformed
    if output is None:
        raise DagMlUnsupported("Split preprocessing requires calibration rows")
    return output


def _pool_features(spectro: Any, pool: list[int], split_step: DagMlSplitStep | None = None) -> np.ndarray:
    """Real X for the CV pool, in ``pool`` order — what a distance/clustering splitter needs.

    ``x_rows`` addresses each stored row by its own sample int and returns rows in request order
    (identity-keyed, never positional), so the matrix aligns to ``pool`` exactly — the same float32
    spectra the legacy :class:`CrossValidatorController` feeds ``splitter.split``.
    """
    # A row-wise transform must not mix columns of different sources.
    prefix = split_step.distance_prefix if split_step is not None else ()
    if prefix and spectro.n_sources != 1:
        raise DagMlUnsupported("Preprocessing before the split requires a single spectral source")
    features = np.asarray(spectro.x_rows(pool, layout="2d"))
    if len(prefix) == 2 and isinstance(prefix[0], dict) and prefix[1] == {"merge": "concat"}:
        criterion = prefix[0].get("branch")
        if isinstance(criterion, dict) and set(criterion) == {"by_metadata", "steps"}:
            return _metadata_split_features(criterion, features, spectro, pool)
    for step in prefix:
        features = _distance_transform(step, features)
        if features.ndim != 2 or len(features) != len(pool):
            raise DagMlUnsupported("Split preprocessing must preserve calibration rows")
    return features


def _pool_targets(spectro: Any, pool: list[int]) -> np.ndarray:
    """Real y for the CV pool, in ``pool`` order — what a supervised splitter (SPXY, KBins) needs.

    ``spectro.y({"sample": ids})`` returns ASCENDING STORAGE order, not request order, so the block is
    re-keyed to ``pool`` order via ``index_column`` (the storage-vs-request trap the resolver guards
    against). Returned 1D to match the legacy controller's ``dataset.y`` feed.
    """
    block = np.asarray(spectro.y({"sample": pool}, include_augmented=False))
    stored = spectro.index_column("sample", {"sample": pool})
    row_of = {int(sample_int): row for row, sample_int in enumerate(stored)}
    order = [row_of[int(sample_int)] for sample_int in pool]
    block = block[order]
    return block.ravel() if block.ndim > 1 and block.shape[1] == 1 else block


def _splitter_operator(splitter: Any) -> Any:
    """Return the concrete splitter object from an optional dag-ml split wrapper."""
    return splitter.splitter if isinstance(splitter, DagMlSplitStep) else splitter


def _declares_folds(splitter: Any) -> bool:
    """Whether the user declared the fold of each row. The splitter of a fold file is its path, also in the frozen folds that successive models share."""
    return isinstance(_splitter_operator(splitter), (str, PredefinedSplit))


def _split_train_context() -> Any:
    """Legacy split context: train partition, raw processing, base rows only."""
    from nirs4all.pipeline.config.context import DataSelector, ExecutionContext, PipelineState, StepMetadata

    return ExecutionContext(
        selector=DataSelector(partition="train", processing=[["raw"]]),
        state=PipelineState(),
        metadata=StepMetadata(),
    )


def _split_base_samples(spectro: Any) -> list[int]:
    """Sample ints used by the legacy split controller for train-mode splitting."""
    context = _split_train_context()
    return [int(sample_int) for sample_int in spectro._indexer.x_indices(context.selector, include_augmented=False, include_excluded=False)]


def _groups_aligned_to_pool(spectro: Any, pool: list[int], groups_all: np.ndarray) -> np.ndarray:
    """Group values keyed by sample int and returned in ``pool`` request order."""
    stored = _split_base_samples(spectro)
    if len(stored) != len(groups_all):
        raise ValueError(
            "resolved split groups do not align with the legacy train sample index "
            f"({len(groups_all)} groups for {len(stored)} samples)"
        )
    row_of_sample = {sample_int: row for row, sample_int in enumerate(stored)}
    try:
        return groups_all[[row_of_sample[sample_int] for sample_int in pool]]
    except KeyError as exc:
        raise ValueError(f"split group resolution missed sample {exc.args[0]}") from exc


def _blocks_for_pool(splitter: Any, spectro: Any, pool: list[int]) -> np.ndarray | None:
    """Label the rows of ``pool`` that a fold must keep together, or return ``None`` when all rows are independent.

    A block joins rows that share a repetition, a declared unit or group, or a
    ``group_by`` value of the splitter. ``ignore_repetition`` never separates
    replicates. This is the only place that decides it. Folds that the user
    declared are compared with ``group_by`` by :func:`_warn_about_separated_groups`:
    it joins nothing there, nor do rows without a repetition label.
    """
    from nirs4all.controllers.splitters.split import _compute_connected_group_components, _freeze_group_value, _is_missing_label, _repetition_column, resolve_split_groups
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    constraints: list[np.ndarray] = []
    if isinstance(spectro, MultimodalSpectroDataset):
        units = spectro.independent_unit_ids
        declared = (spectro.groups_for_rows(pool), None if units is None else np.asarray(units, dtype=object)[pool])
        constraints = [labels for labels in declared if labels is not None]
    declares = _declares_folds(splitter)
    step = splitter if isinstance(splitter, DagMlSplitStep) and not declares else None
    if step is not None and (not constraints or step.group_by is not None or step.legacy_group is not None):
        resolved = resolve_split_groups(
            spectro, step.splitter, step.group_by, legacy_group=step.legacy_group, group_required=step.group_required,
            context=_split_train_context(), include_augmented=False,
        )
        if resolved.effective_groups is not None:
            constraints.append(_groups_aligned_to_pool(spectro, pool, resolved.effective_groups))
    elif step is None and _is_repetition_dataset(spectro):
        groups = _repetition_groups_for_pool(spectro, pool)
        if declares:  # Read the names again: one missing name turns all of them into numbers above.
            names = spectro._metadata.get_column(cast(str, _repetition_column(spectro)), pool)
            groups = groups.astype(object)
            for row, name in enumerate(names):
                groups[row] = ("no label", row) if _is_missing_label(_freeze_group_value(name)) else name
        constraints.append(groups)
    if len(constraints) > 1:
        blocks = _compute_connected_group_components(constraints)
        # The names of the groups decide the folds of GroupKFold: number the blocks only when they join several groups.
        count = len(np.unique(blocks))
        return next((labels for labels in constraints if len({_freeze_group_value(label) for label in labels}) == count), blocks)
    return constraints[0] if constraints else None


def _group_ids_for_pool(pool: list[int], groups: np.ndarray, *, reserved: set[str] | None = None) -> dict[int, str]:
    """Map label equivalence classes to distinct DAG-ML DataIds for this pool."""
    from nirs4all.controllers.splitters.split import _freeze_group_value

    from .identity import validate_data_id

    keys = [_freeze_group_value(group) for group in groups]
    ids_by_key = {key: str(group) for key, group in zip(keys, groups, strict=True)}
    try:
        distinct_ids = {validate_data_id(group_id) for group_id in ids_by_key.values()}
    except ValueError:
        distinct_ids = set()
    if len(distinct_ids) != len(ids_by_key):
        ids_by_key = {key: f"group-{index}" for index, key in enumerate(ids_by_key)}
    if reserved and not reserved.isdisjoint(ids_by_key.values()):
        # A training ID can stand for a block of several groups, or be generated.
        # A test group never takes one, also when it is a training group: the
        # test cohort only needs its own groups. Preserve every other ID.
        used = reserved.union(ids_by_key.values())
        index = 0
        for key, group_id in ids_by_key.items():
            if group_id in reserved:
                while f"group-{index}" in used:
                    index += 1
                ids_by_key[key] = f"group-{index}"
                index += 1
    return {sample_int: ids_by_key[key] for sample_int, key in zip(pool, keys, strict=True)}


def _split_group_grain(splitter: Any, spectro: Any, pool: list[int]) -> dict[int, str] | None:
    """``{sample_int: group_id}`` for the blocks of ``pool``, or ``None`` when all rows are independent."""
    groups = _blocks_for_pool(splitter, spectro, pool)
    if groups is None:
        return None
    return _group_ids_for_pool(pool, groups)


def _split_pool(splitter: Any, spectro: Any, pool: list[int]) -> list[tuple[Any, Any]]:
    """Call ``splitter.split`` with the REAL X (+ y when supervised), mirroring the legacy controller.

    The host owns the split — dag-ml has no runtime splitter — so this is where a distance/supervised
    NIRS calibration splitter (KennardStone, SPXY, KMeans, SPXYFold, KBinsStratified) actually sees the
    spectra/targets it partitions on. Index-only splitters (KFold/ShuffleSplit) use only ``len(X)`` and
    ignore y, so passing the real X (same row count) and y is a no-op for them — folds are identical to
    splitting on a bare index list, which the parity gate verifies.

    ``y`` is supplied when the splitter declares it and the dataset has targets.
    Rows of one block (repetition, unit or group) stay on the same side of each split.
    Splitters that require groups refuse requests without a group source.
    """
    from nirs4all.controllers.splitters.split import _needs, get_split_grouping_capability
    from nirs4all.operators.splitters import GroupedSplitterWrapper

    split_step = splitter if isinstance(splitter, DagMlSplitStep) else None
    groups = _blocks_for_pool(splitter, spectro, pool)
    splitter = _splitter_operator(splitter)
    capability = get_split_grouping_capability(splitter)
    if groups is None and capability.group_required:
        raise NotImplementedError(
            f"engine='dag-ml' does not yet wire group constraints (group_by/repetition) into the split; "
            f"{splitter.__class__.__name__} requires a group (backlog #21)."
        )

    from nirs4all.data.multimodal import MultimodalSpectroDataset

    features = spectro.split_features(splitter, pool) if isinstance(spectro, MultimodalSpectroDataset) and not spectro.is_table else _pool_features(spectro, pool, split_step)
    needs_y, _ = _needs(splitter)
    kwargs: dict[str, Any] = {}
    op = splitter
    if groups is not None:
        kwargs["groups"] = capability.groups_for_split(groups)
        if capability.group_handling == "wrapper":
            op = GroupedSplitterWrapper(
                splitter=splitter,
                aggregation=split_step.aggregation if split_step is not None else "mean",
                y_aggregation=split_step.y_aggregation if split_step is not None else None,
            )
    if needs_y:
        targets = _pool_targets(spectro, pool)
        if targets.size:
            kwargs["y"] = targets
    from nirs4all.pipeline.config.component_serialization import _methods_descriptor

    if _methods_descriptor(op) is not None:
        from .identity import mint_identity
        from .methods_operands import plan_split

        identity = mint_identity(spectro)
        return plan_split(op, features, _pool_targets(spectro, pool), [identity.to_wire(i) for i in pool], kwargs.get("groups"))
    return list(op.split(features, **kwargs))


def _fold_file_folds(splitter: FoldFileDagMlSplitStep, spectro: Any, pool: list[int], excluded: set[int]) -> list[tuple[list[int], list[int]]]:
    """Import legacy file folds as absolute sample IDs into DAG-ML's FoldSet.

    Files contain sample IDs, whereas ordinary splitters return positions into
    ``pool``. Converting them a second time would silently train on wrong rows
    after filtering or reordering; native fold validation owns that identity.
    """
    from nirs4all.controllers.splitters.fold_file_loader import FoldFileParser

    from .steps import AttachedFoldsDagMlSplitStep

    if isinstance(splitter, AttachedFoldsDagMlSplitStep):
        folds = [(list(train), list(val)) for train, val in splitter.folds]
    else:
        folds = FoldFileParser().parse(splitter.fold_file)
    if not folds:
        raise ValueError(f"No folds found in file: {splitter.fold_file}")
    # Samples held out for a missing target are known dataset IDs outside the
    # CV universe: drop them before the unknown-ID check.
    held_out = set(getattr(spectro, "_dagml_target_missing", ()))
    if held_out:
        folds = [([sample for sample in train if sample not in held_out], [sample for sample in val if sample not in held_out]) for train, val in folds]
    pool_set = set(pool)
    all_fold_ids = {sample for train, val in folds for sample in (*train, *val)}
    missing_ids = all_fold_ids - pool_set
    if missing_ids:
        if len(missing_ids) > len(all_fold_ids) * 0.1:
            origin = "set_folds" if isinstance(splitter, AttachedFoldsDagMlSplitStep) else "Fold file"
            raise ValueError(f"{origin} contains {len(missing_ids)} sample IDs not in dataset: {sorted(missing_ids)[:10]}")
        folds = [([sample for sample in train if sample in pool_set], [sample for sample in val if sample in pool_set]) for train, val in folds]
    return [([int(sample) for sample in train if sample not in excluded], [int(sample) for sample in val]) for train, val in folds]


def _refuse_separated_samples(splitter: Any, spectro: Any, pool: list[int], folds: list[tuple[list[int], list[int]]]) -> None:
    """Refuse declared folds that put rows of one sample or group in both parts of a fold, with the words of DAG-ML."""
    from nirs4all.controllers.splitters.split import _freeze_group_value

    groups = _blocks_for_pool(splitter, spectro, pool)
    if groups is None:
        return
    label = dict(zip(pool, map(_freeze_group_value, groups), strict=True))
    separated = {group for train, val in folds for group in {label[row] for row in train} & {label[row] for row in val}}
    if separated:
        names = [f"`{group}`" for group in dict.fromkeys(map(_freeze_group_value, groups)) if group in separated]
        more = f" and {len(names) - 5} more" if len(names) > 5 else ""
        raise ValueError(
            f"The declared folds leak {len(names)} of {len(set(label.values()))} samples or groups across train/validation: {', '.join(names[:5])}{more}. "
            "The validation score would be too good. Put all rows of one sample or group in the same part of each fold, or use a splitter such as KFold, "
            "which keeps them together."
        )


def _predefined_folds(splitter: Any, spectro: Any, pool: list[int], excluded: set[int]) -> list[tuple[list[int], list[int]]]:
    """Read the folds of a ``PredefinedSplit`` as sample IDs, restricted to ``pool``.

    ``test_fold`` has one entry for each row of ``pool``. When ``pool`` is a part
    of the training rows, it has one entry for each training row.
    """
    operator = _splitter_operator(splitter)
    count = len(operator.test_fold)
    rows = pool if count == len(pool) else _split_base_samples(spectro)
    if count > len(rows) or len(pool) < count and not set(pool) <= set(rows[:count]):
        raise ValueError(f"PredefinedSplit has {count} entries in test_fold, but the dataset has {len(rows)} training rows. Give one entry for each training row.")
    kept = set(pool)
    return [
        ([rows[i] for i in train if rows[i] in kept and rows[i] not in excluded], [rows[i] for i in val if rows[i] in kept])
        for train, val in operator.split()
    ]


def names_its_rows(splitter: Any) -> bool:
    """Whether the user declared the fold of each row, in a file, with ``set_folds`` or in a ``PredefinedSplit``."""
    return isinstance(splitter, FoldFileDagMlSplitStep) or isinstance(_splitter_operator(splitter), PredefinedSplit)


def declared_inner_folds(splitter: Any, spectro: Any, pool: list[int]) -> list[tuple[list[int], list[int]]] | None:
    """Restrict the declared folds to ``pool``, the training rows of one outer fold or of the final model.

    ``pool`` holds no validation row of its outer fold, so that fold has nothing
    left to validate and drops out. Return ``None`` if one inner fold is left of several.
    """
    if isinstance(splitter, FoldFileDagMlSplitStep):
        declared = _fold_file_folds(splitter, spectro, _split_base_samples(spectro), set())
    else:
        declared = _predefined_folds(splitter, spectro, pool, set())
    kept = set(pool)
    restricted = [([row for row in train if row in kept], [row for row in val if row in kept]) for train, val in declared]
    folds = [(train, val) for train, val in restricted if train and val]
    return folds if len(folds) >= min(2, len(declared)) else None


def _contains_split_step(value: Any) -> bool:
    """Whether a recipe has a splitter at any level, for example inside a branch."""
    from .steps import _is_split_step

    if _is_split_step(value):
        return True
    if isinstance(value, dict):
        return any(_contains_split_step(item) for item in value.values())
    return isinstance(value, (list, tuple)) and any(_contains_split_step(item) for item in value)


def use_attached_folds(pipeline: Any, spectro: Any) -> Any:
    """Cross-validate on the folds of ``SpectroDataset.set_folds`` when the recipe has no splitter.

    A splitter or a declared validation partition in the same run wins, and a
    warning says that the attached folds are not used.
    """
    from .steps import AttachedFoldsDagMlSplitStep

    folds = tuple((tuple(int(sample) for sample in train), tuple(int(sample) for sample in val)) for train, val in getattr(spectro, "folds", None) or ())
    if not isinstance(pipeline, list) or not any(val for _, val in folds):
        return pipeline
    winner = (
        "the splitter of the pipeline" if _contains_split_step(pipeline)
        else "the declared validation partition" if spectro.index_column("sample", {"partition": "val"})
        else None
    )
    if winner is not None:
        warnings.warn(f"The {len(folds)} folds attached to the dataset with set_folds are not used: {winner} decides.", UserWarning, stacklevel=2)
        return pipeline
    return [AttachedFoldsDagMlSplitStep(splitter="set_folds", folds=folds), *pipeline]


def use_declared_groups(step: Any, spectro: Any) -> Any:
    """Give the ``groups`` passed with in-memory arrays to a splitter that takes groups and names no column.

    Any other step comes back unchanged.
    """
    from nirs4all.controllers.splitters.split import get_split_grouping_capability

    from .steps import _dict_split_step, _is_split_step

    column = getattr(spectro, "_groups_column", None)
    if column is None or not _is_split_step(step):
        return step
    split = step if isinstance(step, DagMlSplitStep) else _dict_split_step(step) or DagMlSplitStep(splitter=step)
    if split.group_by is not None or split.legacy_group is not None:
        return step
    if isinstance(split, FoldFileDagMlSplitStep) or get_split_grouping_capability(split.splitter).group_handling != "native":
        return step
    if isinstance(step, DagMlSplitStep):
        return replace(step, group_by=column)
    return {**(step if isinstance(step, dict) else {"split": step}), "group_by": column}


def lower_fold_file_holdout(pipeline: list[Any], spectro: Any) -> tuple[list[Any], list[int] | None]:
    """Turn a lone file fold into the train/test partition used by legacy.

    A holdout is not cross-validation: the native full-training phase owns the
    fit and held-out score, while the host owns parsing the file and updating
    its dataset partition before a CLI adapter snapshot is taken. A recipe with
    choices keeps the fold: its validation rows choose the candidate.
    """
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    from .steps import _is_split_step, _split_pipeline

    if sum(_is_split_step(step) for step in pipeline) != 1 or PipelineConfigs._has_gen_keys(pipeline):
        return pipeline, None
    steps, splitter = _split_pipeline(pipeline)
    if not isinstance(splitter, FoldFileDagMlSplitStep) or spectro.index_column("sample", {"partition": "test"}):
        return pipeline, None
    pool = [int(sample) for sample in spectro.index_column("sample", {"partition": "train"})]
    folds = _fold_file_folds(splitter, spectro, pool, set())
    if len(folds) != 1 or not folds[0][1]:
        return pipeline, None
    _warn_about_separated_groups(splitter, spectro, folds)
    train, test = folds[0]
    if not train or len(train) != len(set(train)) or len(test) != len(set(test)) or set(train) & set(test):
        raise ValueError("single-fold holdout requires non-empty, unique, disjoint train and validation sample IDs")
    spectro._indexer.update_by_indices(test, {"partition": "test"})
    return steps, train


def _is_repetition_dataset(spectro: Any) -> bool:
    """Return whether the split must keep related observations together."""
    from nirs4all.controllers.splitters.split import _repetition_column, declared_split_columns

    return bool(_repetition_column(spectro) or declared_split_columns(spectro))


def _has_repeated_samples(spectro: Any) -> bool:
    """Whether several rows are one sample. A declared group, such as a patient, holds different samples."""
    from nirs4all.controllers.splitters.split import _repetition_column

    return bool(_repetition_column(spectro) or getattr(spectro, "specimen_column", None))


def check_repetition_columns(spectro: Any) -> None:
    """Refuse a ``repetition`` or ``aggregate`` name that is no metadata column, before a model is trained. ``y`` is the target value."""
    for name in (spectro.repetition, None if spectro.aggregate == "y" else spectro.aggregate):
        if name and name not in spectro.metadata_columns:
            raise ValueError(f"repetition or aggregate: {name!r} is not a column of the metadata; columns: {spectro.metadata_columns}")


def _declared_group_column(spectro: Any) -> str | None:
    """Return the metadata column of the groups that the dataset declares by itself, or None."""
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    if isinstance(spectro, MultimodalSpectroDataset):
        return None if spectro.cohort.groups is None else "group_id"
    return cast("str | None", getattr(spectro, "identity_columns", {}).get("group_id"))


def validate_repetition_holdout(spectro: Any, train_ids: list[int] | None, validation_ids: Sequence[int] = ()) -> None:
    """Refuse one physical sample on both sides of an evaluation, and warn about shared names and groups.

    ``validation_ids`` are the declared validation rows that this run uses. Rows
    without a label are left out: their sample or group is unknown.
    """
    from nirs4all.controllers.splitters.split import _freeze_group_value, _is_missing_label, _repetition_column, declared_split_columns

    roles = getattr(spectro, "identity_columns", {})
    samples = {_repetition_column(spectro), getattr(spectro, "specimen_column", None)}
    group_column = _declared_group_column(spectro)
    columns = dict.fromkeys(name for name in (_repetition_column(spectro), *declared_split_columns(spectro), group_column, roles.get("sample_id")) if name)
    held_out = [*spectro.index_column("sample", {"partition": "test"}), *validation_ids]
    if not columns or not held_out:
        return
    train = train_ids if train_ids is not None else spectro.index_column("sample", {"partition": "train"})
    # Resolve all rows together. Separately encoded group IDs are local
    # to each pool and cannot establish independence across the boundary.
    origins = spectro._indexer.get_origins_for_samples([*train, *held_out])
    for name in columns:
        labels = [_freeze_group_value(label) for label in spectro._metadata.get_column(name, origins)]
        shared = {label for label in set(labels[:len(train)]) & set(labels[len(train):]) if not _is_missing_label(label)}
        if not shared:
            continue
        if name in samples:
            raise ValueError(f"Grouping column {name!r} identifies the same sample in train and test partitions. Keep every measurement of one physical "
                             "sample in a single partition. If the names restart in each file, give each sample its own name.")
        if name == group_column:
            _warn_about_shared_groups(shared, name)
        else:
            warnings.warn(
                f"{len(shared)} name(s) of {name!r} are in the training data and in the test or validation data. If they are the same samples, the "
                "test score is too good. If the numbers restart in each file, the score is right.", UserWarning, stacklevel=2,
            )


def _warn_about_shared_groups(shared: set[Any], columns: Any) -> None:
    if shared:
        warnings.warn(
            f"{len(shared)} group(s) of {columns!r} are in both the training and the test partition. The folds keep each group "
            "together, but the test score measures new samples of known groups, not new groups.",
            UserWarning, stacklevel=3,
        )


def _group_columns(splitter: DagMlSplitStep, spectro: Any) -> Any:
    """Return the ``group_by`` of the splitter, or the column of the ``groups`` given with arrays, or None."""
    from nirs4all.controllers.splitters.split import _normalize_group_alias

    return _normalize_group_alias(splitter.group_by, splitter.legacy_group) or getattr(spectro, "_groups_column", None)


def _warn_about_separated_groups(splitter: DagMlSplitStep, spectro: Any, folds: Iterable[tuple[Iterable[int], Iterable[int]]]) -> None:
    """Warn when declared folds put rows of one ``group_by`` group in both parts of a fold."""
    from nirs4all.controllers.splitters.split import _freeze_group_value, _is_missing_label, compute_effective_groups

    columns = _group_columns(splitter, spectro)
    if columns is None:
        return
    parts = [(set(train), set(val)) for train, val in folds]
    selector = {"sample": sorted({row for train, val in parts for row in train | val})}
    labels = compute_effective_groups(spectro, columns, ignore_repetition=True, context=selector, include_augmented=False)
    rows = spectro._indexer.x_indices(selector, include_augmented=False, include_excluded=False).tolist()
    names = zip(rows, map(_freeze_group_value, cast(np.ndarray, labels)), strict=True)
    label = {row: name for row, name in names if not _is_missing_label(name)}
    per_fold = [{label[row] for row in train & label.keys()} & {label[row] for row in val & label.keys()} for train, val in parts]
    if separated := {name for fold in per_fold for name in fold}:
        warnings.warn(
            f"{len(separated)} of {len(set(label.values()))} groups of {columns!r} are in both the training and the validation part of a fold "
            f"({sum(map(bool, per_fold))} of {len(parts)} folds). nirs4all does not change the folds that you declare. The validation score measures "
            "new samples of known groups, not new groups. To keep each group in one part, correct the folds or use GroupKFold.",
            UserWarning, stacklevel=3,
        )


def warn_about_inner_folds(pipeline: Any, spectro: Any) -> None:
    """Warn once per run when a scikit-learn estimator of the recipe can cross-validate rows of repeated samples by itself."""
    if not _is_repetition_dataset(spectro):
        return
    names: set[str] = set()
    pending = [pipeline]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, "get_params") and not isinstance(item, type):
            params = item.get_params(deep=True)
            for name, value in params.items():
                owner = item if name == "cv" else params.get(name[:-4]) if name.endswith("__cv") else None
                if owner is not None and type(owner).__module__.startswith("sklearn.") and not isinstance(value, str):
                    names.add(type(owner).__name__)
    if names:
        warnings.warn(
            f"The dataset declares repetitions, but the folds that {', '.join(sorted(names))} can make with its own `cv` are drawn by rows: scans of "
            "one sample can be on both sides, and the inner scores are then too good. The folds of the pipeline keep them together. A stack written as "
            'a `branch` and `{"merge": "predictions"}` does so in its inner folds too, with this column as `group_by` of the split step in place of '
            "the declared repetition.",
            UserWarning, stacklevel=2,
        )


def warn_about_split_options(pipeline: Any, spectro: Any, train_ids: list[int] | None) -> None:
    """Warn once per run about an ineffective option, unused or missing group labels, and ``group_by`` groups in both training and test."""
    from nirs4all.controllers.splitters.split import _freeze_group_value, _is_missing_label, _normalize_group_alias, _repetition_column, compute_effective_groups, declared_split_columns

    from .steps import _split_pipeline

    _, splitter = _split_pipeline(pipeline)
    if splitter is None:
        return
    train = train_ids if train_ids is not None else spectro.index_column("sample", {"partition": "train"})
    declares = _declares_folds(splitter)
    if declares:
        step = splitter if isinstance(splitter, DagMlSplitStep) else DagMlSplitStep(splitter=splitter)
        if _group_columns(step, spectro) is not None:  # Else do not read the fold file again.
            read = _predefined_folds if isinstance(step.splitter, PredefinedSplit) else _fold_file_folds
            _warn_about_separated_groups(step, spectro, step.folds if isinstance(step, FrozenDagMlSplitStep) else read(cast(Any, step), spectro, [int(row) for row in train], set()))
    declared = _normalize_group_alias(splitter.group_by, splitter.legacy_group) if isinstance(splitter, DagMlSplitStep) else None
    if getattr(spectro, "_groups_column", None) is not None and declared is None and not declares:
        warnings.warn(
            f"The 'groups' of the dataset are not used: {type(_splitter_operator(splitter)).__name__} takes no groups, so rows of one group can be in both "
            "the training and the validation part of a fold. To keep each group in one part, use GroupKFold, or "
            "{'split': splitter, 'group_by': 'groups'}.",
            UserWarning, stacklevel=2,
        )
    grouping = [_repetition_column(spectro), *declared_split_columns(spectro), *([declared] if isinstance(declared, str) else declared or [])]
    for column in dict.fromkeys(name for name in grouping if name):
        labels = spectro._metadata.get_column(column, spectro.index_column("origin", {"sample": [int(sample) for sample in train]}))
        if missing := sum(_is_missing_label(_freeze_group_value(label)) for label in labels):
            warnings.warn(
                f"{missing} of {len(labels)} training rows have no label in {column!r}, so their sample or group is unknown. The folds "
                f"{'that you declare are not checked for them, and' if declares else 'keep them together as one group, but'} can separate them from labelled rows of the same sample. "
                "Scores can then be too good. Fill in the labels.",
                UserWarning, stacklevel=2,
            )
    if not isinstance(splitter, DagMlSplitStep) or isinstance(splitter, FoldFileDagMlSplitStep):
        return
    if splitter.ignore_repetition and _is_repetition_dataset(spectro):
        warnings.warn(
            "'ignore_repetition' has no effect and will be removed. Replicates of one sample are the same specimen: "
            "a fold that separated them would validate on samples it has trained on.",
            UserWarning, stacklevel=2,
        )
    test = {int(sample) for sample in spectro.index_column("sample", {"partition": "test"})}
    if not test:
        return
    columns = declared
    if columns is None or columns in (_declared_group_column(spectro), [_declared_group_column(spectro)]):  # Reported by validate_repetition_holdout.
        return
    selector = {"sample": [*(int(sample) for sample in train), *sorted(test)]}
    labels = compute_effective_groups(spectro, columns, ignore_repetition=True, context=selector, include_augmented=False)
    rows = spectro._indexer.x_indices(selector, include_augmented=False, include_excluded=False).tolist()
    groups: dict[bool, set[Any]] = {False: set(), True: set()}
    for row, label in zip(rows, cast(np.ndarray, labels), strict=True):
        if not _is_missing_label(_freeze_group_value(label)):
            groups[row in test].add(_freeze_group_value(label))
    _warn_about_shared_groups(groups[False] & groups[True], columns)


def _repetition_groups_for_pool(spectro: Any, pool: list[int]) -> np.ndarray:
    """Per-row group value for ``pool`` (the repetition column), aligned to ``pool`` order.

    ``compute_effective_groups`` returns the group vector in ASCENDING STORAGE order (the
    metadata column order); re-key it to ``pool`` request order so it aligns 1:1 with the
    ``_pool_features``/``_pool_targets`` matrices the splitter sees — the storage-vs-request
    trap the resolver guards against. The result is the ``groups`` vector a group-aware
    splitter (or ``GroupedSplitterWrapper``) consumes so all replicates of a sample stay
    together on one fold side.
    """
    from nirs4all.controllers.splitters.split import compute_effective_groups

    selector = {"sample": pool}
    groups_all = compute_effective_groups(spectro, context=selector, include_augmented=False)
    if groups_all is None:
        raise ValueError("repetition dataset has no effective groups (no repetition/group_by column)")
    stored = spectro._indexer.x_indices(selector, include_augmented=False, include_excluded=False).tolist()
    if len(stored) != len(groups_all):
        raise ValueError(f"repetition groups do not align with base rows ({len(groups_all)} groups for {len(stored)} rows)")
    row_of_sample = {sample_int: row for row, sample_int in enumerate(stored)}
    return groups_all[[row_of_sample[sample_int] for sample_int in pool]]


def validation_holdout_conflict(pipeline: list[Any], spectro: Any) -> Exception | None:
    """Say why the declared validation rows cannot be the one holdout of this recipe."""
    from nirs4all.api.general_transfer import _frozen_transforms
    from nirs4all.operators.models.meta import MetaModel
    from nirs4all.operators.models.residual import ResidualModel

    from .detect import _is_augmentation_step
    from .steps import _is_split_step
    from .target_missing import missing_target_rows

    if any(_is_split_step(step) for step in pipeline):
        return ValueError("A declared validation partition cannot be combined with a second outer splitter")
    if any(_frozen_transforms(value) for step in pipeline if isinstance(step, dict) for value in step.values()):
        return ValueError("retrain(mode='transfer') keeps the captured preprocessing and has one model to train, so nothing is chosen")
    if any(
        isinstance(step.get("model") if isinstance(step, dict) else step, (MetaModel, ResidualModel))
        or isinstance(step, dict) and "residual" in step for step in pipeline
    ):
        return DagMlUnsupported("Stacking and residual models require inner folds independent of the declared validation partition")
    targets = spectro.y({"partition": "val"})
    if len(targets) != len(spectro.index_column("sample", {"partition": "val"})) or missing_target_rows(targets).any():
        return ValueError("A declared validation partition requires measured targets for every validation row")
    if (
        _is_repetition_dataset(spectro) or spectro.index_column("sample", {}) != spectro.index_column("origin", {})
        or any(_is_augmentation_step(step) or isinstance(step, dict) and (
            {"branch", "merge", "rep_to_sources", "rep_to_pp", "exclude"} & step.keys() or step.get("fit_on_all")
        ) for step in pipeline)
    ):
        return DagMlUnsupported("Declared validation requires a fixed observation cohort and training-only preprocessing")
    return None


class FoldLocalFolds(list[tuple[list[int], list[int]]]):
    """Folds whose train lists already carry a fold-local exclusion.

    :func:`~nirs4all.pipeline.dagml.envelope.build_fold_set` declares them
    ``train_exclusion: "fold_local"`` so DAG-ML trains each fold on its host train list instead of
    also removing the envelope's (full-train) excluded samples.
    """

    def __init__(self, folds: Iterable[tuple[list[int], list[int]]] = ()) -> None:
        super().__init__(folds)
        self.dropped: set[int] = set()


def fold_population(folds: list[tuple[list[int], list[int]]]) -> set[int]:
    """Return all represented samples, including fold-local drops eligible for refit."""
    seen = set(folds.dropped) if isinstance(folds, FoldLocalFolds) else set()
    for training, validation in folds:
        seen.update(training)
        seen.update(validation)
    return seen


class FoldDraws:
    """Folds drawn during one campaign: an equal splitter on equal rows is drawn once, seeded or not."""

    def __init__(self) -> None:
        self._drawn: dict[tuple[str, tuple[int, ...]], list[tuple[list[int], list[int]]]] = {}

    def folds(self, splitter: Any, spectro: Any, pool: list[int], excluded: Any) -> list[tuple[list[int], list[int]]]:
        """Return the drawn folds, with ``excluded`` rows removed from the training sides."""
        if isinstance(splitter, FrozenDagMlSplitStep):
            return _build_folds(splitter, spectro, pool, excluded)
        key = _splitter_key(splitter), tuple(pool)
        if key not in self._drawn:
            self._drawn[key] = _build_folds(splitter, spectro, pool, set())
        folds = [(list(train), list(validation)) for train, validation in self._drawn[key]]
        from .exclude import FoldLocalExclusion

        if isinstance(excluded, FoldLocalExclusion):
            return excluded.apply(spectro, folds)
        return [([row for row in train if row not in excluded], validation) for train, validation in folds]


def _splitter_key(splitter: Any) -> str:
    """Describe a splitter by its settings. Preprocessing counts only when the splitter reads the spectra."""
    from nirs4all.pipeline.config.component_serialization import serialize_component

    step = splitter if isinstance(splitter, DagMlSplitStep) else DagMlSplitStep(splitter=splitter)
    settings = {field.name: getattr(step, field.name) for field in fields(step)}
    if not _uses_split_features(step):
        del settings["distance_prefix"]
    return json.dumps({name: serialize_component(value) for name, value in settings.items()}, sort_keys=True, default=lambda value: type(value).__name__)


def plan_folds(
    splitter: Any, spectro: Any, pool: list[int], excluded: Any = frozenset(),
) -> tuple[list[tuple[list[int], list[int]]], dict[int, str] | None]:
    """Return the folds of ``pool`` and the block of each row. No fold separates a block."""
    return _build_folds(splitter, spectro, pool, excluded), _split_group_grain(splitter, spectro, pool)


def _build_folds(splitter: Any, spectro: Any, pool: list[int], excluded: set[int]) -> list[tuple[list[int], list[int]]]:
    """Split ``pool`` over the REAL X/y and drop ``excluded`` from each fold's TRAIN, keeping it in VALIDATION.

    The split runs on the actual spectra (and targets, for supervised splitters) fetched from
    ``spectro`` — the legacy ``CrossValidatorController`` feed — so distance/supervised NIRS splitters
    partition on real data instead of the sample-int list. Index returned by ``split`` is positional
    into ``pool`` and mapped back to absolute sample ints, exactly as the legacy controller maps
    ``base_sample_ids[train_idx]``.

    In legacy mode ``excluded`` is empty (excluded samples are already absent from ``pool``), so this
    is a plain split. In the opt-in (``keep_in_oof=True``) mode ``pool`` is the full train and
    ``excluded`` is a :class:`~nirs4all.pipeline.dagml.exclude.FoldLocalExclusion`: the plain split
    is computed first, then each fold's train drops what the exclude steps flag when fitted on that
    train alone, so validation targets never shape a fold's training rows. Validation keeps every
    sample (predicted in the OOF). The adapter owns the split — dag-ml has no runtime splitter — and
    the returned :class:`FoldLocalFolds` make the fold set declare its train lists authoritative.
    """
    from .exclude import FoldLocalExclusion

    if isinstance(excluded, FoldLocalExclusion):
        return excluded.apply(spectro, _build_folds(splitter, spectro, pool, set()))
    if isinstance(splitter, FrozenDagMlSplitStep):
        folds = splitter.materialized_folds(pool, excluded)
    elif isinstance(splitter, FoldFileDagMlSplitStep):
        folds = _fold_file_folds(splitter, spectro, pool, excluded)
    elif names_its_rows(splitter):
        folds = _predefined_folds(splitter, spectro, pool, excluded)
    else:
        folds = [
            ([pool[i] for i in train_idx if pool[i] not in excluded], [pool[i] for i in val_idx])
            for train_idx, val_idx in _split_pool(splitter, spectro, pool)
        ]
    if names_its_rows(splitter):
        _refuse_separated_samples(splitter, spectro, pool, folds)
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    if isinstance(spectro, MultimodalSpectroDataset) and spectro.is_classification:
        validation_samples = [sample for _, validation in folds for sample in validation]
        if len(validation_samples) != len(set(validation_samples)):
            raise ValueError(
                "multimodal classification requires non-overlapping validation folds; "
                "repeated validation would average encoded class labels"
            )
    return folds
