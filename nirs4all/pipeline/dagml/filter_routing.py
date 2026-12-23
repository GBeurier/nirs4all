"""Fold-local routing for filter and tag preprocessing followed by row concat."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone

from nirs4all.operators.filters.base import SampleFilter

from .methods_operands import bind_branch_transform


class FilterRouter(TransformerMixin, BaseEstimator):
    """Fit each chain on the training rows that the predicate sends to it, and route rows using X alone."""

    # An archive of SDK 1.10.0 stores neither attribute: both of its branches are fitted.
    names: tuple[str, str] = ("passing", "failing")
    fitted_: Sequence[bool] = (True, True)

    def __init__(self, predicate: SampleFilter, passing: list[Any], failing: list[Any], names: tuple[str, str] = ("passing", "failing")) -> None:
        self.predicate = predicate
        self.passing = passing
        self.failing = failing
        self.names = names

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> FilterRouter:
        """Learn the predicate, then each feature space on the training rows of its branch."""
        from nirs4all.controllers.transforms.transformer import TransformerMixinController

        self.predicate_ = clone(self.predicate).fit(X, y)
        # Bind Methods roles after the DSL has restored the authoring objects.
        # A nested Core recipe decoded as a constructor would lose its role tokens.
        self.branches_ = [[clone(bind_branch_transform(step)) for step in body] for body in (self.passing, self.failing)]
        self.n_training_rows_ = len(X)
        keep = self._keep(X)
        self.fitted_ = []
        layouts = []
        for branch, body, mask in zip(self.branches_, (self.passing, self.failing), (keep, ~keep), strict=True):
            if not mask.any() and all(TransformerMixinController._is_stateless(step) for step in body):
                mask = np.ones(len(X), dtype=bool)  # Nothing is learned: any row gives the feature width.
            self.fitted_.append(bool(mask.any()))
            if not mask.any():
                continue  # `transform` refuses the rows that go to an unfitted branch.
            # The selection copies the rows: a transform may operate in place.
            values, targets = X[mask], None if y is None else np.asarray(y)[mask]
            for step in branch:
                step.fit(values, targets)
                values = np.asarray(step.transform(values))
            if values.ndim != 2 or len(values) != mask.sum():
                raise ValueError("Filter preprocessing must preserve rows in a two-dimensional matrix")
            layouts.append((values.shape[1], values.dtype))
        if len({width for width, _ in layouts}) != 1:
            raise ValueError("Filter preprocessing branches must produce the same feature width")
        self.width_ = layouts[0][0]
        self.dtype_ = np.result_type(*(dtype for _, dtype in layouts))
        return self

    def _keep(self, X: np.ndarray) -> np.ndarray:
        try:
            keep = np.asarray(self.predicate_.get_mask(X))
        except Exception as exc:
            raise ValueError(f"Filter routing requires get_mask(X) without targets: {exc}") from exc
        if keep.dtype != bool or keep.shape != (len(X),):
            raise ValueError("Filter routing requires one boolean per input row")
        return keep

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Use the same fitted, target-free predicate in training, validation and replay."""
        keep = self._keep(X)
        result = np.empty((len(X), self.width_), dtype=self.dtype_)
        for branch, name, fitted, mask in zip(self.branches_, self.names, self.fitted_, (keep, ~keep), strict=True):
            if not mask.any():
                continue
            if not fitted:
                raise ValueError(
                    f"Branch {name!r} has 0 of the {self.n_training_rows_} training rows, but {mask.sum()} of the {len(X)} rows to "
                    "predict go to it. Use fewer folds, a filter that flags more rows, or the same steps for both branches."
                )
            values = X[mask]
            for step in branch:
                values = np.asarray(step.transform(values))
            if values.shape != (mask.sum(), self.width_):
                raise ValueError("Filter preprocessing changed the row count or fitted feature width")
            result[mask] = values
        return result


def make_filter_router(predicate: SampleFilter, passing: list[Any], failing: list[Any], names: tuple[str, str]) -> FilterRouter:
    """Package the two cleaned branch bodies for the standard DAG transform controller."""
    return FilterRouter(predicate, passing, failing, names)
