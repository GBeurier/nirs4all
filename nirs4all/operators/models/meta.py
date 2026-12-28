"""A stack: a model that learns from the predictions of the models before it.

DAG-ML makes these predictions out of fold, so the stack never reads a prediction for a row that trained its model.

Example:
    >>> from nirs4all.operators.models import MetaModel
    >>> pipeline = [KFold(5), PLSRegression(10), RandomForestRegressor(), {"model": MetaModel(Ridge())}]
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge

from .selection import AllPreviousModelsSelector, DiversitySelector, ExplicitModelSelector, SourceModelSelector, TopKByMetricSelector


class BranchScope(StrEnum):
    """The branches that a stack after a `branch` step reads."""

    CURRENT_ONLY = "current_only"
    ALL_BRANCHES = "all_branches"


class TestAggregation(StrEnum):
    """The models of the folds that a stack reads for new rows."""

    __test__ = False

    MEAN = "mean"
    WEIGHTED_MEAN = "weighted_mean"
    BEST_FOLD = "best_fold"


@dataclass
class StackingConfig:
    """Which models a stack can read.

    Args:
        branch_scope: A stack at the end of a branch reads this branch. A stack after the `branch` step reads all of them, and
            needs `BranchScope.ALL_BRANCHES`.
        allow_meta_sources: Whether a stack reads the stacks before it.
        test_aggregation: What the stack reads for new rows. By default, the models fitted on all the training rows. With
            `TestAggregation`, the models of the folds: their mean, their mean weighted by their validation scores, or the best
            one. The `.n4a` file then holds these models too.
    """

    branch_scope: BranchScope = BranchScope.CURRENT_ONLY
    allow_meta_sources: bool = True
    test_aggregation: TestAggregation | None = None

    def __post_init__(self) -> None:
        self.branch_scope = BranchScope(self.branch_scope)
        if self.test_aggregation is not None:
            self.test_aggregation = TestAggregation(self.test_aggregation)


class MetaModel(BaseEstimator):
    """A model that learns from the out-of-fold predictions of the models before it.

    Args:
        model: The model of the stack. By default, `Ridge()`.
        source_models: `"all"`, or the names of the models to read.
        use_proba: A stack of classifiers always reads the probabilities, as the numbers of classes have no order. The value
            ``True`` also refuses a stack of regressors.
        stacking_config: Which branches and stacks it reads.
        selector: A choice of models by their validation score or their class. It replaces `source_models`.
        name: The name of the stack in the results.

    Example:
        >>> MetaModel(Ridge(), source_models=["PLS", "Forest"])
        >>> MetaModel(LogisticRegression(), use_proba=True)
        >>> {"model": MetaModel(Ridge()), "finetune_params": {"model_params": {"alpha": (0.001, 100.0)}}}
    """

    def __init__(
        self, model: Any = None, source_models: str | Sequence[str] = "all", use_proba: bool = False,
        stacking_config: StackingConfig | None = None, selector: SourceModelSelector | None = None, name: str | None = None,
    ) -> None:
        if model is not None and not (hasattr(model, "fit") and hasattr(model, "predict")):
            raise ValueError(f"The model of a stack has `fit` and `predict`, and {type(model).__name__} does not")
        if source_models != "all" and (isinstance(source_models, str) or not all(isinstance(source, str) for source in source_models)):
            raise ValueError("source_models is 'all' or a list of model names")
        self.model = model
        self.source_models = source_models
        self.use_proba = use_proba
        self.stacking_config = stacking_config
        self.selector = selector
        self.name = name

    def recipe_steps(self, before: list[Any], step: Mapping[str, Any]) -> list[Any]:
        """Write this stack in the language of the recipes: a merge of predictions, then the learner.

        Args:
            before: The steps before this one, already written.
            step: The step that holds this operator, with its other keys.

        Returns:
            The steps before, the merge and the model.
        """
        from nirs4all_core._native import stack_merge

        config = self.stacking_config or StackingConfig()
        last = before[-1] if before and isinstance(before[-1], Mapping) else {}
        reuse, merge = stack_merge(last.get("merge"), "branch" in last, config.branch_scope == BranchScope.ALL_BRANCHES,
                                   self._source_entry(config), config.test_aggregation)
        closes = {**last, "merge": merge} if reuse else {"merge": merge}
        if reuse:
            before = before[:-1]
        model = Ridge() if self.model is None else self.model
        return [*before, closes, {"name": self.name or f"MetaModel_{type(model).__name__}", **step, "model": model}]

    def _source_entry(self, config: StackingConfig) -> dict[str, Any]:
        """The models that the merge reads. DAG-ML finds the names and the classes in each pipeline."""
        selector, sources = self.selector, self.source_models
        stacks = {} if config.allow_meta_sources else {"stacks": False}
        entry: dict[str, Any] = {}
        if isinstance(selector, TopKByMetricSelector):
            order = {} if selector.ascending is None else {"ascending": selector.ascending}
            best = {"top_k": selector.k, **order}
            entry["select"] = {"per_class": best} if selector.per_class else best
            entry |= {} if selector.metric == "val_score" else {"metric": selector.metric}
        elif isinstance(selector, DiversitySelector):
            entry["select"] = {"per_class": {"top_k": selector.max_per_class}}
        elif isinstance(selector, ExplicitModelSelector):
            entry["select"] = selector.model_names if selector.strict else {"names": selector.model_names, "strict": False}
        elif isinstance(selector, AllPreviousModelsSelector):
            entry["select"] = {"previous": {"exclude_classes": sorted(selector.exclude_classnames), **stacks}}
        elif selector is not None:
            raise ValueError(f"{type(selector).__name__} has no recipe text; name the models in source_models")
        else:
            entry["select"] = {"previous": stacks} if sources == "all" else list(sources)
        return entry | ({"proba": True} if self.use_proba else {})
