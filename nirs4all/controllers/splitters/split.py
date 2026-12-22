from __future__ import annotations

import inspect
import sys
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext

if TYPE_CHECKING:  # pragma: no cover
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.steps.parser import ParsedStep

SplitGroupHandling = Literal["native", "wrapper"]


@dataclass(frozen=True)
class SplitGroupingCapability:
    group_required: bool
    group_handling: SplitGroupHandling
    integer_groups: bool = False

    def groups_for_split(self, groups: np.ndarray) -> np.ndarray:
        """Adapt categorical labels to the splitter's input representation."""
        if not self.integer_groups or groups.dtype.kind in "iub":
            return groups
        if groups.dtype.kind == "f" and np.all(np.isfinite(groups) & (groups == np.trunc(groups))):
            return groups

        # Assign an ID per distinct label, preserving row order and equality.
        ids: dict[Any, int] = {}
        return np.fromiter(
            (ids.setdefault(_freeze_group_value(group), len(ids)) for group in groups),
            dtype=np.int64,
            count=len(groups),
        )


@dataclass(frozen=True)
class ResolvedSplitGroups:
    capability: SplitGroupingCapability
    group_by: str | list[str] | None
    effective_groups: np.ndarray | None
    uses_repetition: bool
    uses_group_by: bool
    satisfied_by_repetition_only: bool

    @property
    def requires_wrapper(self) -> bool:
        return (
            self.effective_groups is not None
            and self.capability.group_handling == "wrapper"
        )


_NATIVE_REQUIRED_GROUP_CAPABILITY = SplitGroupingCapability(
    group_required=True,
    group_handling="native",
)
_OPTIONAL_WRAPPER_GROUP_CAPABILITY = SplitGroupingCapability(
    group_required=False,
    group_handling="wrapper",
)

# Source of truth for how splitters consume effective groups.
_SPLITTER_GROUPING_CAPABILITIES: dict[str, SplitGroupingCapability] = {
    "GroupKFold": _NATIVE_REQUIRED_GROUP_CAPABILITY,
    "GroupShuffleSplit": _NATIVE_REQUIRED_GROUP_CAPABILITY,
    "LeaveOneGroupOut": _NATIVE_REQUIRED_GROUP_CAPABILITY,
    "LeavePGroupsOut": _NATIVE_REQUIRED_GROUP_CAPABILITY,
    "StratifiedGroupKFold": _NATIVE_REQUIRED_GROUP_CAPABILITY,
    "KFold": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    "RepeatedKFold": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    "ShuffleSplit": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    "StratifiedKFold": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    "StratifiedShuffleSplit": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    "RepeatedStratifiedKFold": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    "LeaveOneOut": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    "TimeSeriesSplit": _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
}


def get_split_grouping_capability(splitter: Any) -> SplitGroupingCapability:
    """Return how a splitter consumes effective groups."""
    requirements = getattr(splitter, "input_requirements", None)
    if callable(requirements):
        requirement = requirements().get("groups")
        if requirement in ("required", "optional"):
            # Only Methods roles use the native integer group input.
            roles = sys.modules.get("n4m.roles")
            return SplitGroupingCapability(
                group_required=requirement == "required",
                group_handling="native",
                integer_groups=roles is not None and isinstance(splitter, roles.NativeSplitter),
            )
        if requirement == "none":
            return _OPTIONAL_WRAPPER_GROUP_CAPABILITY

    return _SPLITTER_GROUPING_CAPABILITIES.get(
        splitter.__class__.__name__,
        _OPTIONAL_WRAPPER_GROUP_CAPABILITY,
    )


_NAN_GROUP = object()


def _freeze_group_value(value: Any) -> Any:
    """Normalize a group label into a stable, hashable key."""
    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return _NAN_GROUP

    if isinstance(value, np.ndarray):
        value = value.tolist()

    if isinstance(value, list):
        return tuple(_freeze_group_value(item) for item in value)

    if isinstance(value, tuple):
        return tuple(_freeze_group_value(item) for item in value)

    return value


def _is_missing_label(value: Any) -> bool:
    """Say whether a group label is unknown: null, NaN, blank text, or a combination with an unknown part."""
    if isinstance(value, tuple):
        return any(_is_missing_label(part) for part in value)
    return value is None or value is _NAN_GROUP or (isinstance(value, str) and not value.strip())


def _separate_unlabelled_rows(groups: np.ndarray) -> np.ndarray:
    """Return the labels unchanged, or as blocks where each row without a label stands alone."""
    if not any(_is_missing_label(_freeze_group_value(group)) for group in groups):
        return groups
    return _compute_connected_group_components([groups])


def _build_group_constraint(
    dataset: SpectroDataset,
    columns: list[str],
    context: Any | None,
    include_augmented: bool,
) -> np.ndarray:
    """Return one grouping constraint from one or more metadata columns."""
    if len(columns) == 1:
        return dataset.metadata_column(
            columns[0],
            context,
            include_augmented=include_augmented,
        )

    arrays = [
        dataset.metadata_column(col, context, include_augmented=include_augmented)
        for col in columns
    ]
    tuple_groups = [tuple(row) for row in zip(*arrays, strict=False)]
    groups = np.empty(len(tuple_groups), dtype=object)
    groups[:] = tuple_groups
    return groups


def _compute_connected_group_components(
    constraints: list[np.ndarray],
) -> np.ndarray:
    """Join rows that share a label in any constraint. A missing label joins nothing."""
    if not constraints:
        return np.array([], dtype=int)

    n_samples = len(constraints[0])
    if any(len(constraint) != n_samples for constraint in constraints):
        raise ValueError("All grouping constraints must have the same length.")

    parent = list(range(n_samples))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for constraint in constraints:
        first_seen_by_value: dict[Any, int] = {}
        for sample_idx, raw_value in enumerate(constraint):
            value = _freeze_group_value(raw_value)
            if _is_missing_label(value):
                continue
            first_idx = first_seen_by_value.get(value)
            if first_idx is None:
                first_seen_by_value[value] = sample_idx
            else:
                union(first_idx, sample_idx)

    component_ids = np.empty(n_samples, dtype=int)
    root_to_component: dict[int, int] = {}
    next_component_id = 0

    for sample_idx in range(n_samples):
        root = find(sample_idx)
        component_id = root_to_component.get(root)
        if component_id is None:
            component_id = next_component_id
            root_to_component[root] = component_id
            next_component_id += 1
        component_ids[sample_idx] = component_id

    return component_ids


def _repetition_column(dataset: SpectroDataset) -> str | None:
    """Resolve the statistical unit shared by splitters and fit-row consumers."""
    return getattr(dataset, "repetition", None) or ("physical_sample_id" if "physical_sample_id" in getattr(dataset, "metadata_columns", ()) else None)


def declared_split_columns(dataset: SpectroDataset) -> list[str]:
    """Keep groups and specimens declared by IO intact across fold boundaries."""
    roles = getattr(dataset, "identity_columns", {})
    columns = [roles["group_id"]] if "group_id" in roles else []
    if "sample_id" in roles and "observation_id" in roles and roles["sample_id"] != roles["observation_id"]:
        columns.append(roles["sample_id"])
    return list(dict.fromkeys(columns))


def split_identities(dataset: SpectroDataset, sample_ids: list[int]) -> tuple[np.ndarray, list[Any]]:
    """Return storage origins and statistical keys in exact matrix order.

    Metadata belongs to the base observation. Several base observations can
    describe one sample, even across partitions or outside the active fold.
    """
    origins = np.asarray(dataset._indexer.get_origins_for_samples(sample_ids), dtype=int)
    column = _repetition_column(dataset)
    if column is None:
        return origins, origins.tolist()
    groups = dataset._metadata.get_column(column, origins)
    keys = [_freeze_group_value(value) for value in groups]
    return origins, [("unlabelled", int(origin)) if _is_missing_label(key) else key for origin, key in zip(origins, keys, strict=True)]


def compute_effective_groups(
    dataset: SpectroDataset,
    group_by: str | list[str] | None = None,
    ignore_repetition: bool = False,
    context: Any | None = None,
    include_augmented: bool = False
) -> np.ndarray | None:
    """Compute final group labels for splitting.

    Applies repetition and explicit ``group_by`` columns as split constraints.
    When both are present, the effective groups are the connected components
    induced by:
    - same repetition value
    - same explicit ``group_by`` value (or tuple of values for multi-column
      ``group_by``)

    This is stricter than a plain tuple of ``(repetition, group_by)`` because
    it guarantees that raw ``group_by`` values cannot leak across folds when
    the dataset repetition column is also enforced.

    A row whose label is missing (null, NaN or blank) is related to no other
    row through that column.

    Parameters
    ----------
    dataset : SpectroDataset
        The dataset containing metadata columns for grouping.
    group_by : str or List[str], optional
        Additional column(s) to group by. Combined with repetition
        column if repetition is defined and not ignored.
    ignore_repetition : bool, default=False
        If True, compute the labels of ``group_by`` alone. A run never
        separates replicates, whatever the ``ignore_repetition`` option
        of its split step says.
    context : Any, optional
        Execution context for selecting samples (e.g., partition filter).
        If None, uses all samples.
    include_augmented : bool, default=False
        If True, include augmented samples. Typically False for splitting
        to avoid data leakage.

    Returns
    -------
    np.ndarray or None
        Array of group labels (one per sample), or None if no grouping needed.
        - For single column: array of column values
        - For multi-column explicit ``group_by`` without repetition:
          array of tuples (e.g., ``(Site, Year)``)
        - For repetition + explicit ``group_by``:
          connected-component labels enforcing both constraints

    Examples
    --------
    >>> # Repetition only (auto from dataset)
    >>> groups = compute_effective_groups(dataset)
    >>> # groups = ['S1', 'S1', 'S2', 'S2', ...]

    >>> # Repetition + additional grouping
    >>> groups = compute_effective_groups(dataset, group_by=['Year'])
    >>> # groups = connected-component labels enforcing both sample_id and Year

    >>> # Explicit grouping without repetition
    >>> groups = compute_effective_groups(dataset, group_by='Batch', ignore_repetition=True)
    >>> # groups = ['B1', 'B1', 'B2', 'B2', ...]
    """
    columns_to_use: list[str] = []

    # Add repetition column first (unless ignored)
    repetition_column = None if ignore_repetition else _repetition_column(dataset)
    if repetition_column:
        columns_to_use.append(repetition_column)

    # Add group_by columns (deduplicate if already in repetition)
    if group_by:
        if isinstance(group_by, str):
            if group_by not in columns_to_use:
                columns_to_use.append(group_by)
        else:
            for col in group_by:
                if col not in columns_to_use:
                    columns_to_use.append(col)

    required = declared_split_columns(dataset)
    if required:
        if repetition_column and repetition_column not in required:
            required.append(repetition_column)
        constraints = [dataset.metadata_column(column, context, include_augmented=include_augmented) for column in required]
        extra_columns = [column for column in columns_to_use if column not in required]
        if extra_columns:
            constraints.append(_build_group_constraint(dataset, extra_columns, context, include_augmented))
        return _separate_unlabelled_rows(constraints[0]) if len(constraints) == 1 else _compute_connected_group_components(constraints)

    if not columns_to_use:
        return None

    # Validate columns exist in metadata
    available_columns = dataset.metadata_columns
    for col in columns_to_use:
        if col not in available_columns:
            raise ValueError(
                f"Grouping column '{col}' not found in metadata.\n"
                f"Available columns: {available_columns}"
            )

    if len(columns_to_use) == 1:
        return _separate_unlabelled_rows(dataset.metadata_column(
            columns_to_use[0],
            context,
            include_augmented=include_augmented,
        ))

    if repetition_column and columns_to_use[0] == repetition_column:
        repetition_constraint = dataset.metadata_column(
            repetition_column,
            context,
            include_augmented=include_augmented,
        )
        explicit_group_columns = columns_to_use[1:]
        explicit_group_constraint = _build_group_constraint(
            dataset,
            explicit_group_columns,
            context,
            include_augmented,
        )
        return _compute_connected_group_components(
            [repetition_constraint, explicit_group_constraint],
        )

    return _separate_unlabelled_rows(_build_group_constraint(
        dataset,
        columns_to_use,
        context,
        include_augmented,
    ))

def _is_native_group_splitter(splitter: Any) -> bool:
    """Check if splitter has native group support.

    Returns True if the splitter is a known group-aware splitter that
    properly handles the 'groups' parameter directly.
    """
    return get_split_grouping_capability(splitter).group_handling == "native"


def _normalize_group_columns(
    group_by: Any,
) -> str | list[str] | None:
    """Validate and normalize explicit group column input."""
    if group_by is None:
        return None

    if isinstance(group_by, str):
        return group_by or None

    if isinstance(group_by, (list, tuple)):
        normalized: list[str] = []
        for index, column in enumerate(group_by):
            if not isinstance(column, str):
                raise TypeError(
                    "group_by must be a string or a list of strings. "
                    f"Entry {index} has type {type(column).__name__}."
                )
            if column:
                normalized.append(column)
        return normalized or None

    raise TypeError(
        "group_by must be a string or a list of strings, "
        f"got {type(group_by).__name__}."
    )


def _normalize_group_alias(
    group_by: Any,
    legacy_group: Any = None,
) -> str | list[str] | None:
    """Normalize legacy ``group`` onto ``group_by`` with deprecation warning."""
    normalized_group_by = _normalize_group_columns(group_by)
    normalized_legacy_group = _normalize_group_columns(legacy_group)

    if normalized_legacy_group is None:
        return normalized_group_by

    if normalized_group_by is not None and normalized_group_by != normalized_legacy_group:
        raise ValueError(
            "Use only 'group_by'. The legacy 'group' alias cannot be combined with "
            "a different 'group_by' value."
        )

    warnings.warn(
        "The legacy 'group' alias is deprecated and will be removed in a future "
        "release. Use 'group_by' instead.",
        DeprecationWarning,
        stacklevel=3,
    )
    return normalized_group_by if normalized_group_by is not None else normalized_legacy_group


def resolve_split_groups(
    dataset: SpectroDataset,
    splitter: Any,
    group_by: Any = None,
    *,
    legacy_group: Any = None,
    group_required: bool | None = None,
    ignore_repetition: bool = False,
    context: Any | None = None,
    include_augmented: bool = False,
) -> ResolvedSplitGroups:
    """Resolve effective split groups from repetition + explicit grouping."""
    capability = get_split_grouping_capability(splitter)
    normalized_group_by = _normalize_group_alias(group_by, legacy_group)
    uses_repetition = bool(not ignore_repetition and _repetition_column(dataset))
    uses_group_by = normalized_group_by is not None or bool(declared_split_columns(dataset))
    effective_group_required = (
        capability.group_required if group_required is None else group_required
    )

    if effective_group_required and not uses_repetition and not uses_group_by:
        raise ValueError(
            f"{splitter.__class__.__name__} requires an effective group, but neither "
            "dataset repetition nor 'group_by' was provided."
        )

    effective_groups = compute_effective_groups(
        dataset=dataset,
        group_by=normalized_group_by,
        ignore_repetition=ignore_repetition,
        context=context,
        include_augmented=include_augmented,
    )

    satisfied_by_repetition_only = effective_group_required and uses_repetition and not uses_group_by
    if satisfied_by_repetition_only:
        warnings.warn(
            f"{splitter.__class__.__name__} requires an effective group. No explicit "
            f"'group_by' was provided, so the split will use only the configured dataset "
            f"repetition '{_repetition_column(dataset)}'.",
            UserWarning,
            stacklevel=3,
        )

    return ResolvedSplitGroups(
        capability=capability,
        group_by=normalized_group_by,
        effective_groups=effective_groups,
        uses_repetition=uses_repetition,
        uses_group_by=uses_group_by,
        satisfied_by_repetition_only=satisfied_by_repetition_only,
    )


def _needs(splitter: Any) -> tuple[bool, bool]:
    """Return booleans *(needs_y, needs_groups)* for the given splitter.

    Introspects the signature of ``split`` *plus* estimator tags (when
    available) so it works for *any* class respecting the sklearn contract.
    """
    requirements = getattr(splitter, "input_requirements", None)
    if callable(requirements):
        inputs = requirements()
        return inputs.get("y", "none") != "none", inputs.get("groups", "none") != "none"

    split_fn = getattr(splitter, "split", None)
    if not callable(split_fn):
        # No split method → cannot be a valid splitter
        return False, False

    sig = inspect.signature(split_fn)
    params = sig.parameters

    needs_y = "y" in params # and params["y"].default is inspect._empty
    # Check if 'groups' parameter exists - sklearn group splitters have groups=None default
    # but still require the parameter to be provided for proper operation
    needs_g = "groups" in params

    # Honour estimator tags (sklearn >=1.3)
    if hasattr(splitter, "_get_tags"):
        tags = splitter._get_tags()
        needs_y = needs_y or tags.get("requires_y", False)

    return needs_y, needs_g

@register_controller
class CrossValidatorController(OperatorController):
    """Discover sklearn-compatible splitters for a DAG pipeline."""

    priority = 10  # processed early but after mandatory pre‑processing steps

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:  # noqa: D401
        """Return *True* if *operator* behaves like a splitter.

        **Criteria** – must expose a callable ``split`` whose first positional
        argument is named *X*.  Optional presence of ``get_n_splits`` is a plus
        but not mandatory, so user‑defined simple splitters are still accepted.

        Also matches on the 'split' keyword for group-aware splitting syntax.
        """
        # Priority 1: Match on 'split' keyword (explicit workflow operator)
        if keyword == "split":
            return True

        # Priority 2: Match dict with 'split' key
        if isinstance(step, dict) and "split" in step:
            return True

        # Priority 3: Match objects with split() method (existing behavior)
        if operator is None:
            return False

        split_fn = getattr(operator, "split", None)
        if not callable(split_fn):
            return False
        try:
            sig = inspect.signature(split_fn)
        except (TypeError, ValueError):  # edge‑cases: C‑extensions or cythonised
            return True  # accept – we can still attempt runtime call
        params: list[inspect.Parameter] = [
            p for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        return bool(params) and params[0].name == "X"

    @classmethod
    def use_multi_source(cls) -> bool:  # noqa: D401
        """Cross‑validators themselves are single‑source operators."""
        return False

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        """Retain the prediction-mode registry capability."""
        return True

    def execute(
        self,
        step_info: ParsedStep,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: RuntimeContext,
        source: int = -1,
        mode: str = "train",
        loaded_binaries: Any = None,
        prediction_store: Any = None
    ) -> tuple[ExecutionContext, Any]:
        """Refuse local fold execution."""
        raise NotImplementedError("Local splitter execution is no longer supported. Use nirs4all.run with engine='dag-ml'.")
