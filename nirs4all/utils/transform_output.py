"""Adapt transformer results to dense spectral storage with bounded allocation."""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.metaestimators import available_if

MAX_DENSE_TRANSFORM_BYTES = 256 * 1024 * 1024


def normalize_transform_output(output: Any, operator_name: str, *, max_dense_bytes: int = MAX_DENSE_TRANSFORM_BYTES) -> Any:
    """Preserve dense arrays and convert sparse matrices only within the budget."""
    from scipy.sparse import issparse

    if not issparse(output):
        return output
    dense_bytes = int(output.shape[0]) * int(output.shape[1]) * int(output.dtype.itemsize)
    if dense_bytes > max_dense_bytes:
        raise ValueError(
            f"{operator_name} returned sparse features with shape {output.shape}; "
            f"dense spectral storage would require {dense_bytes} bytes, exceeding the {max_dense_bytes}-byte "
            "sparse conversion limit. Reduce the output feature count or dataset size."
        )
    return output.toarray()


def dense_transform(operator: Any, x: Any) -> Any:
    return normalize_transform_output(operator.transform(x), type(operator).__name__)


class SpectralTransform(TransformerMixin, BaseEstimator):
    """Keep the SDK feature contract between steps of a fitted sklearn pipeline."""

    def __init__(self, operator: Any):
        self.operator = operator

    def fit(self, X: Any, y: Any = None, **params: Any) -> SpectralTransform:
        self.operator.fit(X, y, **params)
        return self

    def fit_transform(self, X: Any, y: Any = None, **params: Any) -> Any:
        if hasattr(self.operator, "fit_transform"):
            result = self.operator.fit_transform(X, y, **params)
            # Cross-decomposition estimators can return both X and Y scores.
            # In an X slot use precisely the projection available at prediction.
            if isinstance(result, tuple):
                result = self.operator.transform(X)
        else:
            result = self.fit(X, y, **params).operator.transform(X)
        features = normalize_transform_output(result, type(self.operator).__name__)
        self.densified_ = features is not result
        return features

    def transform(self, X: Any) -> Any:
        return dense_transform(self.operator, X)

    @property
    def n_features_in_(self) -> int:
        return int(self.operator.n_features_in_)

    @property
    def feature_names_in_(self) -> Any:
        return self.operator.feature_names_in_

    @available_if(lambda self: hasattr(self.operator, "get_feature_names_out"))
    def get_feature_names_out(self, input_features: Any = None) -> Any:
        return self.operator.get_feature_names_out(input_features)
