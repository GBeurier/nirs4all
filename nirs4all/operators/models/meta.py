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

    _webapp_meta = {"category": "meta", "tier": "advanced", "tags": ["meta", "stacking", "ensemble", "meta-learning"]}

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
        config = self.stacking_config or StackingConfig()
        closes = before[-1] if before and isinstance(before[-1], Mapping) else {}
        if "branch" in closes and config.branch_scope == BranchScope.CURRENT_ONLY:
            raise ValueError("this MetaModel follows a branch and reads only its own branch; write it at the end of each branch, or give branch_scope=BranchScope.ALL_BRANCHES")
        merged = "prediction" in str(closes.get("merge", ""))
        entry = self._source_entry(before, config)
        if merged and entry != {"select": "all"} and closes["merge"] not in ("predictions", {"predictions": "all"}):
            raise ValueError("this merge already chooses the models; leave source_models, selector and use_proba out of the MetaModel")
        if not (merged and entry == {"select": "all"}):
            before = before[:-1] if merged else before
            before = [*before, {"merge": "predictions" if entry == {"select": "all"} else {"predictions": [entry]}}]
        if config.test_aggregation is not None:
            merge = before[-1]["merge"]
            read = dict(merge) if isinstance(merge, Mapping) else {"predictions": "all"}
            before = [*before[:-1], {**before[-1], "merge": {**read, "test_aggregation": config.test_aggregation.value}}]
        model = Ridge() if self.model is None else self.model
        return [*before, {"name": self.name or f"MetaModel_{type(model).__name__}", **step, "model": model}]

    def _source_entry(self, before: list[Any], config: StackingConfig) -> dict[str, Any]:
        """The models that the merge reads."""
        named, stacked = _named_models(before)
        selector, sources = self.selector, self.source_models
        entry: dict[str, Any] = {}
        if isinstance(selector, TopKByMetricSelector):
            order = {} if selector.ascending is None else {"ascending": selector.ascending}
            per_class = {"diverse_fold_candidates": {"max_per_class": selector.k, "preferred_classes": [], **order}}
            entry["select"] = per_class if selector.per_class else {"fold_candidates_top_k": selector.k, **order}
            entry |= {} if selector.metric == "val_score" else {"metric": selector.metric}
        elif isinstance(selector, DiversitySelector):
            entry["select"] = {"diverse_fold_candidates": {"max_per_class": selector.max_per_class, "preferred_classes": selector.preferred_classes}}
        elif isinstance(selector, ExplicitModelSelector):
            entry["select"] = [name for name in selector.model_names if selector.strict or name in named]
        elif isinstance(selector, AllPreviousModelsSelector):
            entry["select"] = [name for name, model in named.items() if type(model).__name__ not in selector.exclude_classnames]
        elif selector is not None:
            raise ValueError(f"{type(selector).__name__} has no recipe text; name the models in source_models")
        elif sources != "all":
            entry["select"] = list(sources)
        elif stacked:
            # A plain merge reads only the models after the last stack.
            entry["select"] = [name for name in named if config.allow_meta_sources or name not in stacked]
        else:
            entry["select"] = "all"
        return entry | ({"proba": True} if self.use_proba else {})


def _named_models(steps: list[Any]) -> tuple[dict[str, Any], set[str]]:
    """The models of these steps by name, and the names of those that learn from a merge."""
    named: dict[str, Any] = {}
    stacked: set[str] = set()
    after_merge = False
    for step in steps:
        fields = step if isinstance(step, Mapping) else {"model": step}
        branches = fields.get("branch", [])
        for branch in branches.values() if isinstance(branches, Mapping) else branches:
            inner, inner_stacked = _named_models(branch if isinstance(branch, list) else [branch])
            named |= inner
            stacked |= inner_stacked
        model = fields.get("model")
        if hasattr(model, "predict"):
            name = str(fields.get("name") or type(model).__name__)
            named[name] = model
            stacked |= {name} if after_merge else set()
        after_merge = "prediction" in str(fields.get("merge", ""))
    return named, stacked
