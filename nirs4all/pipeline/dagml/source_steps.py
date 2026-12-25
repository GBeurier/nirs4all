"""With several sources, a step reads each source alone until a merge or the model joins them."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone

from nirs4all.utils.transform_output import SpectralTransform, dense_transform


class SourceSteps(TransformerMixin, BaseEstimator):
    """Fit one chain of steps on the columns of each source, and join the outputs in source order.

    Args:
        chains: The steps of each source.
        widths: The number of columns of each source in the joined matrix.
    """

    def __init__(self, chains: list[list[Any]], widths: list[int]) -> None:
        self.chains = chains
        self.widths = widths

    def _blocks(self, X: Any) -> list[np.ndarray]:
        values = np.asarray(X)
        if values.ndim != 2 or values.shape[1] != sum(self.widths):
            raise ValueError(f"The sources of the training data have {self.widths} columns, but the input has shape {values.shape}")
        return np.split(values, np.cumsum(self.widths)[:-1], axis=1)

    def fit(self, X: Any, y: Any = None) -> SourceSteps:
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        self.chains_ = [[clone(step) for step in chain] for chain in self.chains]
        blocks = self._blocks(X)
        self.step_widths_ = []  # The joined number of columns after each step.
        for position in range(max(map(len, self.chains_))):
            blocks = [np.asarray(SpectralTransform(chain[position]).fit_transform(block, y)) for chain, block in zip(self.chains_, blocks, strict=True)]
            self.step_widths_.append(sum(block.shape[1] for block in blocks))
        return np.hstack(blocks)

    def transform(self, X: Any) -> np.ndarray:
        blocks = self._blocks(X)
        for position in range(len(self.step_widths_)):
            blocks = [np.asarray(dense_transform(chain[position], block)) for chain, block in zip(self.chains_, blocks, strict=True)]
        return np.hstack(blocks)

    @property
    def n_features_in_(self) -> int:
        return int(sum(self.widths))


class JoinSources(TransformerMixin, BaseEstimator):
    """A merge of sources: the steps after it read the joined row."""

    _stateless = True

    def fit(self, X: Any, y: Any = None) -> JoinSources:  # noqa: ARG002 - sklearn signature
        return self

    def transform(self, X: Any) -> Any:
        return X


def joins_sources(step: Any) -> bool:
    """Whether the steps after ``step`` read the joined row."""
    from sklearn.compose import ColumnTransformer

    from .filter_routing import FilterRouter
    from .run_paths import DuplicationBranchMergeTransformer

    if type(step) is ColumnTransformer and [list(item[:2]) for item in step.transformers] in ([["source", "passthrough"]], [["selected", "passthrough"]]):
        return True  # A stored recipe of a stack of sources selects the columns of one source in the joined row.
    return isinstance(step, (JoinSources, SourceSteps, FilterRouter, DuplicationBranchMergeTransformer))


def by_source(steps: list[Any], widths: list[int], axes: list[Any] | None = None) -> list[Any]:
    """Let each step of a chain read each source alone, up to the step that joins them.

    A branch joins its outputs branch by branch, and inside a branch source by source. The steps before
    it are thus fitted again in front of each branch.
    """
    from .filter_routing import FilterRouter
    from .node_runner import _coordinate_chain
    from .run_paths import DuplicationBranchMergeTransformer

    end = next((position for position, step in enumerate(steps) if joins_sources(step)), len(steps))
    before, after = steps[:end], _coordinate_chain(steps[end + 1:], None)

    def alone(chain: list[Any]) -> list[Any]:
        return [SourceSteps([_coordinate_chain(chain, axes, index) for index in range(len(widths))], widths)] if chain else []

    if end == len(steps):
        return alone(before)
    join = steps[end]
    if isinstance(join, DuplicationBranchMergeTransformer):
        branches = []
        for branch in join.branches:
            models = [spec for spec in branch["steps"] if isinstance(spec, dict) and spec["kind"] == "model"]
            chain = [join._instantiate(spec) if isinstance(spec, dict) else spec for spec in branch["steps"] if spec not in models]
            branches.append({"steps": [*alone([*before, *chain]), *models]})
        return [clone(join).set_params(branches=branches), *after]
    if isinstance(join, FilterRouter):
        return [*alone(before), clone(join).set_params(passing=alone(join.passing), failing=alone(join.failing)), *after]
    return [*alone(before), *([] if isinstance(join, JoinSources) else [join]), *after]
