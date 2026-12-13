"""Utilities for forwarding pipeline folds to split-aware estimators."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Fold = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class PrecomputedFoldSplitter:
    """Picklable sklearn-compatible splitter backed by explicit fold indices."""

    folds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    n_samples: int | None = None
    label: str = "pipeline"

    @classmethod
    def from_folds(
        cls,
        folds: Iterable[tuple[Sequence[int], Sequence[int]]],
        *,
        n_samples: int | None = None,
        label: str = "pipeline",
    ) -> PrecomputedFoldSplitter:
        normalised: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for train_idx, val_idx in folds:
            train_tuple = tuple(int(i) for i in train_idx)
            val_tuple = tuple(int(i) for i in val_idx)
            if train_tuple and val_tuple:
                normalised.append((train_tuple, val_tuple))
        return cls(tuple(normalised), n_samples=n_samples, label=label)

    def split(self, X, y=None, groups=None):  # noqa: ANN001, ARG002 - sklearn protocol
        if self.n_samples is not None and len(X) != int(self.n_samples):
            raise ValueError(
                f"{self.label} splitter expected {self.n_samples} rows, got {len(X)}"
            )
        for train_idx, val_idx in self.folds:
            yield np.asarray(train_idx, dtype=int), np.asarray(val_idx, dtype=int)

    def get_n_splits(self, X=None, y=None, groups=None) -> int:  # noqa: ANN001, ARG002 - sklearn protocol
        return len(self.folds)

    @property
    def validation_folds(self) -> list[list[int]]:
        """Return validation indices in the external-folds format used by AOM_lib."""

        return [list(val_idx) for _, val_idx in self.folds]

    @property
    def fold_ids(self) -> np.ndarray:
        """Return the canonical per-row fold identifiers consumed by n4m."""

        if self.n_samples is None:
            raise ValueError("n4m fold_ids require a splitter with a known row count")
        result = np.full(int(self.n_samples), -1, dtype=np.int32)
        universe = set(range(self.n_samples))
        for fold_id, (train_idx, val_idx) in enumerate(self.folds):
            positions = np.asarray(val_idx, dtype=int)
            if np.any(positions < 0) or np.any(positions >= int(self.n_samples)):
                raise ValueError("pipeline validation fold contains an out-of-range row")
            if len(set(val_idx)) != len(val_idx) or np.any(result[positions] != -1):
                raise ValueError("pipeline validation folds assign a row more than once")
            if len(set(train_idx)) != len(train_idx) or set(train_idx) != universe.difference(val_idx):
                raise ValueError("fold_ids require the training rows to be the exact complement of validation")
            result[positions] = fold_id
        if np.any(result == -1):
            raise ValueError("pipeline validation folds must assign every training row")
        return result

    def for_training_subset(
        self,
        train_indices: Sequence[int],
        *,
        label: str | None = None,
    ) -> PrecomputedFoldSplitter | None:
        """Restrict this splitter to rows selected by ``train_indices``.

        ``train_indices`` are row positions in the current splitter's coordinate
        system. The returned splitter uses positions in ``X[train_indices]``.
        """

        active = np.asarray(train_indices, dtype=int)
        if active.ndim != 1 or active.size == 0:
            return None
        local_folds = [(train, val) for _, train, val in _project_folds(self.folds, active) if train]
        if not local_folds:
            return None
        return PrecomputedFoldSplitter.from_folds(
            local_folds,
            n_samples=int(active.size),
            label=label or f"{self.label}:subset",
        )


def _project_folds(
    folds: Iterable[tuple[Sequence[int], Sequence[int]]], active: np.ndarray,
) -> Iterable[tuple[int, tuple[int, ...], tuple[int, ...]]]:
    """Restrict both sides of each represented fold to the active row order."""
    positions = {row: i for i, row in enumerate(active)}
    for number, (train, validation) in enumerate(folds):
        held_out = tuple(positions[row] for row in validation if row in positions)
        if held_out:
            yield number, tuple(positions[row] for row in train if row in positions), held_out


def methods_fold_ids(dataset: Any, ids: list[int], *, preserve_numbers: bool) -> np.ndarray:
    """Encode the restricted split exactly, including repeated and resampled observations."""
    from nirs4all.controllers.splitters.split import split_identities

    folds = getattr(dataset, "_nirs4all_aom_pipeline_folds", None) or dataset.folds
    origins, keys = split_identities(dataset, ids)
    parents, inverse = np.unique(origins, return_inverse=True)
    projected = list(_project_folds(folds, parents))
    local = tuple((train, val) for _, train, val in projected)
    if len(local) < 2:
        raise ValueError("fewer than two pipeline folds remain")
    assignment = PrecomputedFoldSplitter(local, len(parents)).fold_ids[inverse]
    by_sample: dict[Any, int] = {}
    for key, fold in zip(keys, assignment, strict=True):
        if by_sample.setdefault(key, fold) != fold:
            raise ValueError("pipeline folds split a physical sample across validation sets")
    if preserve_numbers:
        numbers = np.asarray([number for number, _, _ in projected], dtype=np.int32)
        return np.asarray(numbers[assignment])
    return assignment


def make_pipeline_fold_splitter(
    pipeline_folds: Sequence[tuple[Sequence[int], Sequence[int]]] | None,
    *,
    n_samples: int,
    train_indices: Sequence[int] | None = None,
    label: str = "pipeline",
) -> PrecomputedFoldSplitter | None:
    """Build a splitter in the coordinate system of the current training matrix."""

    if not pipeline_folds:
        return None
    candidate: PrecomputedFoldSplitter | None
    if train_indices is None:
        candidate = PrecomputedFoldSplitter.from_folds(
            pipeline_folds,
            n_samples=int(n_samples),
            label=label,
        )
    else:
        parent = PrecomputedFoldSplitter.from_folds(
            pipeline_folds,
            label=f"{label}:parent",
        )
        candidate = parent.for_training_subset(train_indices, label=label)
    if candidate is None or candidate.get_n_splits() < 2:
        return None
    return candidate


def is_aom_estimator(estimator: Any) -> bool:
    """Return whether an estimator belongs to the vendored AOM family."""

    cls = estimator.__class__
    module = str(getattr(cls, "__module__", "")).lower()
    name = str(getattr(cls, "__name__", "")).lower()
    return (
        "aom" in name
        or "._aom_nirs." in module
        or ".sklearn.aom_" in module
        or module.endswith(".aom_pls_aomlib")
    )


def pipeline_cv_policy_enabled(policy: Any) -> bool:
    """Interpret train_params.use_pipeline_folds_for_aom."""

    if isinstance(policy, str):
        return policy.strip().lower() not in {"0", "false", "no", "off", "none", "disabled"}
    return bool(policy)


def pipeline_cv_policy_required(policy: Any) -> bool:
    """Return whether missing pipeline folds should fail the fit."""

    return isinstance(policy, str) and policy.strip().lower() in {"required", "require", "strict"}


def apply_pipeline_folds_to_aom_estimator(
    estimator: Any,
    splitter: PrecomputedFoldSplitter | None,
    *,
    policy: Any = "auto",
    unavailable_reason: str | None = None,
) -> bool:
    """Inject pipeline folds into supported AOM estimator parameters.

    Returns ``True`` when at least one estimator parameter was changed.
    """

    if not is_aom_estimator(estimator) or not pipeline_cv_policy_enabled(policy):
        return False
    if splitter is None:
        if pipeline_cv_policy_required(policy):
            reason = unavailable_reason or "no pipeline fold splitter was provided"
            raise ValueError(f"Pipeline folds are required for {estimator.__class__.__name__}, but {reason}.")
        return False
    params = estimator.get_params(deep=False) if hasattr(estimator, "get_params") else {}
    updates: dict[str, Any] = {}
    if "external_folds" in params:
        updates["external_folds"] = splitter.validation_folds
        if "selection" in params:
            updates["selection"] = "external"
        if "cv" in params:
            updates["cv"] = splitter.get_n_splits()
    if "cv_splitter" in params:
        repeats = params.get("repeats", 1)
        if repeats not in (None, 1, "1"):
            if pipeline_cv_policy_required(policy):
                raise ValueError(
                    f"Pipeline folds cannot be used with {estimator.__class__.__name__} "
                    "when repeats > 1; set repeats=1."
                )
            return bool(updates and _set_estimator_params(estimator, updates))
        updates["cv_splitter"] = splitter
        if "cv" in params:
            updates["cv"] = splitter.get_n_splits()
    if "fold_ids" in params:
        try:
            updates["fold_ids"] = splitter.fold_ids
        except ValueError:
            if pipeline_cv_policy_required(policy):
                raise
            return False
        if "cv" in params:
            updates["cv"] = splitter.get_n_splits()
    if "outer_cv" in params:
        updates["outer_cv"] = splitter
        if "inner_cv" in params:
            updates["inner_cv"] = splitter
    elif "cv" in params and "external_folds" not in params and "cv_splitter" not in params and "fold_ids" not in params:
        updates["cv"] = splitter
    if not updates:
        if pipeline_cv_policy_required(policy):
            raise ValueError(
                f"{estimator.__class__.__name__} does not expose a supported pipeline-fold parameter "
                "(expected one of cv, cv_splitter, fold_ids, outer_cv, external_folds)."
            )
        return False
    return _set_estimator_params(estimator, updates)


def _set_estimator_params(estimator: Any, updates: dict[str, Any]) -> bool:
    if hasattr(estimator, "set_params"):
        estimator.set_params(**updates)
    else:
        for key, value in updates.items():
            setattr(estimator, key, value)
    return True
