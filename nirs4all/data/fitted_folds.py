"""Replay fitted host transforms and combine fold predictions in SDK readers and standalone exports.

This module also ships verbatim in generated scripts. Use only NumPy and
the standard library, without SDK imports.
"""

from collections.abc import Callable
from typing import Any

import numpy as np


def fitted_transform(transformer: Any) -> Callable[..., Any]:
    """Require an out-of-sample transform before applying a saved feature step."""
    transform: Callable[..., Any] | None = getattr(transformer, "transform", None)
    if not callable(transform):
        raise TypeError(f"{type(transformer).__name__} has no callable transform for prediction")
    return transform


def restore_targets(prediction: Any, transformers: list[Any]) -> np.ndarray:
    """Undo every fitted target transformation in reverse order, preserving output shape."""
    values = np.asarray(prediction)
    shape = values.shape
    for transformer in reversed(transformers):
        inverse = getattr(transformer, "inverse_transform", None)
        if not callable(inverse):
            raise TypeError(f"{type(transformer).__name__} has no callable inverse_transform for prediction")
        values = np.asarray(inverse(values.reshape(-1, 1) if values.ndim == 1 else values))
    return values.reshape(shape)


def _validated_weights(weights: np.ndarray, count: int, *, voting: bool) -> np.ndarray:
    values = np.asarray(weights, dtype=float)
    total = values.sum()
    if values.shape != (count,) or not np.isfinite(values).all() or not np.isfinite(total) or total == 0:
        raise ValueError("Fold weights must be finite, one per fold and have a nonzero sum")
    if voting and np.any(values < 0):
        raise ValueError("Voting weights must be nonnegative")
    return values


def hard_vote(
    class_predictions: list[np.ndarray],
    weights: np.ndarray | None = None,
    n_classes: int | None = None
) -> np.ndarray:
    """Compute hard voting (majority vote) from class predictions.

    The largest vote total wins. Ties resolve to the smallest label.
    Supports weighted voting where each model's vote is weighted.

    Args:
        class_predictions: Arrays of shape (n_samples,), (n_samples, 1), or (n_samples, n_outputs).
        weights: Optional weights for each model's vote.
                If None, uses uniform weights (standard majority vote).
        n_classes: Optional size of a declared zero-based class index domain.

    Returns:
        Final labels as (n_samples, n_outputs), preserving each independent output.
        Single-target input returns (n_samples, 1).

    Raises:
        ValueError: If class_predictions is empty.
    """
    if not class_predictions:
        raise ValueError("class_predictions cannot be empty")

    n_models = len(class_predictions)
    shape = np.asarray(class_predictions[0]).shape
    output_shape = (shape[0], 1) if len(shape) == 1 else shape
    if len(output_shape) != 2 or any(np.asarray(p).shape != shape for p in class_predictions):
        raise ValueError("Class predictions must have matching sample and output dimensions")

    # Encode observed labels without treating a negative label as an array
    # index or allocating an axis proportional to an external class ID.
    labels = np.stack(class_predictions)
    if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
        raise ValueError("Class predictions must be finite")
    if n_classes is not None and (labels.dtype.kind not in "biuf" or np.any(labels < 0)
                                  or np.any(labels >= n_classes) or np.any(labels != np.floor(labels))):
        raise ValueError("Class predictions must index the declared class domain")
    weights = np.ones(n_models) if weights is None else _validated_weights(weights, n_models, voting=True)
    if not labels.size:
        return np.asarray(labels[0].reshape(output_shape))
    domain, codes = np.unique(labels, return_inverse=True)
    codes = codes.reshape(n_models, -1)
    votes = np.zeros((codes.shape[1], domain.size), dtype=float)
    for indices, weight in zip(codes, weights, strict=True):
        votes[np.arange(indices.size), indices] += weight
    return np.asarray(domain[votes.argmax(axis=1)].reshape(output_shape))


def combine_fitted_folds(models: list[Any], predictions: list[np.ndarray], weights: np.ndarray | None = None) -> np.ndarray:
    """Replay the same ordered input through a fitted host ensemble.

    The caller invokes each controller on the same input rows. Single-output
    classifiers preserve the shape supplied by their predict method.
    """
    if not models or len(models) != len(predictions):
        raise ValueError("One prediction array is required per fitted model")
    classifier = [getattr(model, "classes_", None) is not None for model in models]
    if any(classifier):
        if not all(classifier):
            raise ValueError("Cannot combine classifier and regressor folds")
        return hard_vote(predictions, weights).reshape(np.shape(predictions[0]))
    if any(np.shape(values) != np.shape(predictions[0]) for values in predictions):
        raise ValueError("Fold predictions must have matching shapes")
    if weights is None:
        return np.asarray(np.mean(predictions, axis=0))
    checked = _validated_weights(weights, len(models), voting=False)
    return np.asarray(sum(w * y for w, y in zip(checked, predictions, strict=True)) / sum(checked))
