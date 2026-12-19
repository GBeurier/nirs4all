"""Fold-local routing for filter and tag preprocessing followed by row concat."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone

from nirs4all.operators.filters.base import SampleFilter

from .methods_operands import bind_branch_transform


class FilterRouter(TransformerMixin, BaseEstimator):
    """Fit both chains on the complete DAG training view and route rows using X alone."""

    def __init__(self, predicate: SampleFilter, passing: list[Any], failing: list[Any]) -> None:
        self.predicate = predicate
        self.passing = passing
        self.failing = failing

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> FilterRouter:
        """Learn the predicate and both feature spaces within this fold."""
        self.predicate_ = clone(self.predicate).fit(X, y)
        # Bind Methods roles after the DSL has restored the authoring objects.
        # A nested Core recipe decoded as a constructor would lose its role tokens.
        self.branches_ = [[clone(bind_branch_transform(step)) for step in body] for body in (self.passing, self.failing)]
        layouts = []
        for branch in self.branches_:
            # A transform may operate in place. Each chain starts from raw X.
            values = np.array(X, copy=True)
            for step in branch:
                step.fit(values, y)
                values = np.asarray(step.transform(values))
            if values.ndim != 2 or len(values) != len(X):
                raise ValueError("Filter preprocessing must preserve rows in a two-dimensional matrix")
            layouts.append((values.shape[1], values.dtype))
        (passing_width, passing_dtype), (failing_width, failing_dtype) = layouts
        if passing_width != failing_width:
            raise ValueError("Filter preprocessing branches must produce the same feature width")
        self.width_ = passing_width
        self.dtype_ = np.result_type(passing_dtype, failing_dtype)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Use the same fitted, target-free predicate in training, validation and replay."""
        try:
            keep = np.asarray(self.predicate_.get_mask(X))
        except Exception as exc:
            raise ValueError(f"Filter routing requires get_mask(X) without targets: {exc}") from exc
        if keep.dtype != bool or keep.shape != (len(X),):
            raise ValueError("Filter routing requires one boolean per input row")
        result = np.empty((len(X), self.width_), dtype=self.dtype_)
        for branch, mask in zip(self.branches_, (keep, ~keep), strict=True):
            if not mask.any():
                continue
            values = X[mask]
            for step in branch:
                values = np.asarray(step.transform(values))
            if values.shape != (mask.sum(), self.width_):
                raise ValueError("Filter preprocessing changed the row count or fitted feature width")
            result[mask] = values
        return result


def make_filter_router(predicate: SampleFilter, passing: list[Any], failing: list[Any]) -> FilterRouter:
    """Package the two cleaned branch bodies for the standard DAG transform controller."""
    return FilterRouter(predicate, passing, failing)
