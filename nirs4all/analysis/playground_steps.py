"""Exploration steps delegated to existing library/sklearn operators.

The caller supplies an already resolved operator, not an import path. No
dynamic registry traversal, parameter dropping or retry is performed here.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from typing import Any

import numpy as np
from n4m import roles
from sklearn.base import clone

from nirs4all.analysis.playground_types import PreviewBatch, PreviewLimits, positive_count
from nirs4all.data.selection.sampling import kmeans_sample, random_sample, stratified_sample


def sample_batch(batch: PreviewBatch, *, method: str = "all", n_samples: int = 100,
                 seed: int = 42) -> tuple[PreviewBatch, list[str]]:
    """Use owner sampling, retaining all aligned columns and original indices."""
    count = positive_count(n_samples, "n_samples")
    positive_count(seed, "seed", allow_zero=True)
    messages: list[str] = []
    if method == "all":
        return batch, messages
    if method == "random" or method == "stratified" and batch.y is None:
        if method == "stratified":
            messages.append("Stratified sampling has no observed y; historical random sampling is used")
        indices = random_sample(len(batch.x), count, seed)
    elif method == "stratified":
        assert batch.y is not None  # Missing-target policy was handled above.
        indices = stratified_sample(batch.x, batch.y, count, seed)
    elif method == "kmeans":
        indices = kmeans_sample(batch.x, count, seed)
    else:
        raise ValueError(f"Unknown sampling method: {method}")
    return batch.take(indices), messages


def _learning_rows(batch: PreviewBatch) -> PreviewBatch:
    """The training rows, as in a run. All rows without partitions, or when none of them is a training row."""
    rows = np.flatnonzero(batch.partitions == "train") if batch.partitions is not None else np.empty(0, dtype=int)
    return batch.take(rows) if 0 < len(rows) < len(batch.x) else batch


def _fit_kwargs(operator: Any, batch: PreviewBatch) -> dict[str, Any]:
    signature = inspect.signature(operator.fit_transform)
    kwargs: dict[str, Any] = {}
    if "y" in signature.parameters and batch.y is not None:
        kwargs["y"] = batch.y.copy()
    from n4m import roles
    if isinstance(operator, roles.NativeTransformer):
        if operator.input_requirements().get("axis", "none") != "none":
            kwargs["axis"] = batch.wavelengths.copy()
        if operator.input_requirements().get("y", "none") == "none":
            kwargs.pop("y", None)
        return kwargs
    fit_signature = inspect.signature(operator.fit)
    if getattr(operator, "_requires_wavelengths", False) or "wavelengths" in signature.parameters or "wavelengths" in fit_signature.parameters:
        # Historical inputs without measured headers use relative feature
        # positions. Keep that capability, explicitly labelled feature_index.
        kwargs["wavelengths"] = batch.wavelengths.copy()
    return kwargs


def _output_axis(operator: Any, batch: PreviewBatch, width: int) -> tuple[np.ndarray, str, str | None]:
    from n4m.roles import ResampleTransformer


    if isinstance(operator, roles.Resampler):
        # get_feature_names_out rounds to two decimals; fitted owner grid is exact.
        return np.asarray(operator.fit_result_["axis"], dtype=float).ravel(), batch.axis_kind, batch.header_unit
    if isinstance(operator, (roles.CropTransformer, ResampleTransformer)):
        return np.asarray(operator.transform(batch.wavelengths[None])[0]), batch.axis_kind, batch.header_unit
    if callable(getattr(operator, "get_support", None)):
        return batch.wavelengths[operator.get_support(indices=True)], batch.axis_kind, batch.header_unit
    if callable(getattr(operator, "get_feature_names_out", None)):
        names = operator.get_feature_names_out(batch.wavelengths.astype(str))
        try:
            return np.asarray(names, dtype=float), batch.axis_kind, batch.header_unit
        except (TypeError, ValueError):
            return np.arange(width, dtype=float), "feature_index", None
    if width == len(batch.wavelengths):
        return batch.wavelengths.copy(), batch.axis_kind, batch.header_unit
    return np.arange(width, dtype=float), "feature_index", None


def transform_batch(batch: PreviewBatch, operator: Any, *, limits: PreviewLimits | None = None) -> PreviewBatch:
    """Fit a clone on the training rows and transform all rows, tracking the true output feature axis."""
    budget = limits or PreviewLimits()
    budget.admit(*batch.x.shape)
    # Known resampling expansion is admitted before clone/fit/allocation.
    parameters = operator.get_params(deep=False)
    requested = parameters.get("target_wavelengths")
    width = len(requested) if requested is not None and len(requested) else parameters.get("tgt_n") or parameters.get("num_samples")
    if width not in (None, -1):
        budget.admit(len(batch.x), positive_count(width, "output features"))
    fitted = clone(operator)
    pool = _learning_rows(batch)
    if pool is batch:
        transformed = fitted.fit_transform(batch.x.copy(), **_fit_kwargs(fitted, batch))
    else:
        transformed = fitted.fit(pool.x, **_fit_kwargs(fitted, pool)).transform(batch.x.copy())
    if hasattr(transformed, "toarray"):
        budget.admit(*transformed.shape)
        transformed = transformed.toarray()
    result = np.asarray(transformed, dtype=float)
    if result.ndim != 2 or len(result) != len(batch.x):
        raise ValueError("Preprocessing must preserve sample rows")
    budget.admit(*result.shape)
    axis, kind, unit = _output_axis(fitted, batch, result.shape[1])
    return replace(batch, x=result, wavelengths=axis, axis_kind=kind, header_unit=unit)


def augment_batch(batch: PreviewBatch, operator: Any, *, copies: int = 1,
                  limits: PreviewLimits | None = None) -> tuple[PreviewBatch, dict[str, int]]:
    """Append operator-generated copies, aligning observed labels and metadata.

    Bounds are checked before cloning, fitting, copying or concatenation.
    Reusing one cloned operator across copies preserves its random-state policy.
    """
    count = positive_count(copies, "copies", allow_zero=True)
    budget = limits or PreviewLimits()
    total = len(batch.x) * (count + 1)
    budget.admit(total, batch.x.shape[1])
    from nirs4all.operators.augmentation.native import NativeRoleAugmenter, as_augmenter

    fitted = as_augmenter(clone(operator))
    native = isinstance(fitted, NativeRoleAugmenter)
    if native and count:
        fitted.fit(batch.x, **_fit_kwargs(fitted, batch))
    matrices = [batch.x]
    for _ in range(count):
        apply = fitted.transform if native else fitted.fit_transform
        augmented = np.asarray(apply(batch.x.copy(), **_fit_kwargs(fitted, batch)), dtype=float)
        if augmented.shape != batch.x.shape:
            raise ValueError("Augmentation must preserve each copied matrix shape")
        matrices.append(augmented)
    repeated = batch.take(np.tile(np.arange(len(batch.x)), count + 1))
    return replace(repeated, x=np.concatenate(matrices, axis=0)), {
        "original_count": len(batch.x), "augmented_count": total - len(batch.x), "total_count": total,
    }
