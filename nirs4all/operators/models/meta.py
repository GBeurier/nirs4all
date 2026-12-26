"""Meta-model operator for stacking ensemble.

This module provides the MetaModel operator for building stacking ensembles
that use predictions from previously trained models as input features.

The meta-model trains on out-of-fold (OOF) predictions from base models
to prevent data leakage and overfitting.

Example:
    >>> from nirs4all.operators.models import MetaModel
    >>> from sklearn.linear_model import Ridge
    >>>
    >>> pipeline = [
    ...     MinMaxScaler(),
    ...     KFold(n_splits=5),
    ...     PLSRegression(n_components=10),
    ...     RandomForestRegressor(n_estimators=100),
    ...     {"model": MetaModel(model=Ridge(), source_models="all")},
    ... ]
"""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Union

from .base import BaseModelOperator


class CoverageStrategy(Enum):
    """Whether to check the share of training rows that the outer folds validate.

    The meta-model learns from inner out-of-fold predictions, which cover all
    of its training rows. No strategy drops a row or fills a value: the names
    describe an older method and are kept for existing recipes. A splitter
    such as ``ShuffleSplit`` can leave training rows without outer validation.

    Attributes:
        STRICT: Accept such rows without a message (default).
        DROP_INCOMPLETE: Stop the run when the validated share is below
            ``min_coverage_ratio``.
        IMPUTE_ZERO: Same check and same numbers as DROP_INCOMPLETE.
        IMPUTE_MEAN: Same check and same numbers as DROP_INCOMPLETE.
        IMPUTE_FOLD_MEAN: Same check and same numbers as DROP_INCOMPLETE.
    """

    STRICT = "strict"
    DROP_INCOMPLETE = "drop_incomplete"
    IMPUTE_ZERO = "impute_zero"
    IMPUTE_MEAN = "impute_mean"
    IMPUTE_FOLD_MEAN = "impute_fold_mean"

class TestAggregation(Enum):
    """Which base models give the final meta-model its test features.

    The final meta-model always learns from out-of-fold predictions. No
    strategy computes the simple average of the fold models.

    Attributes:
        MEAN: Base models refitted on all training rows (default). The value
            is kept for existing recipes; nothing is averaged.
        WEIGHTED_MEAN: Fold models, averaged with weights from their validation scores.
            With three classes or more, it needs ``use_proba=True`` and base
            models with ``predict_proba``. The run is refused otherwise.
        BEST_FOLD: The fold model with the best validation score.
    """

    MEAN = "mean"
    WEIGHTED_MEAN = "weighted"
    BEST_FOLD = "best"

class BranchScope(Enum):
    """Which branches to include as source models.

    Controls which branches' predictions are used for stacking when
    the pipeline contains branching.

    Attributes:
        CURRENT_ONLY: Only use models from the current branch (default).
        ALL_BRANCHES: Use models from all branches (requires compatible samples).
        SPECIFIED: Use explicit list from source_models parameter.
    """

    CURRENT_ONLY = "current_only"
    ALL_BRANCHES = "all_branches"
    SPECIFIED = "specified"

class StackingLevel(Enum):
    """Level of stacking in multi-level stacking architecture.

    Indicates where this meta-model sits in a stacking hierarchy.
    Used for validation and dependency tracking.

    Attributes:
        AUTO: Automatically detect level based on source models (default).
        LEVEL_1: First meta-level (stacks on base models only).
        LEVEL_2: Second meta-level (can stack on LEVEL_1 meta-models).
        LEVEL_3: Third meta-level (can stack on LEVEL_1 and LEVEL_2).
    """

    AUTO = "auto"
    LEVEL_1 = 1
    LEVEL_2 = 2
    LEVEL_3 = 3

@dataclass
class StackingConfig:
    """Configuration for meta-model training set reconstruction.

    Controls how out-of-fold predictions are collected and processed
    to build the training features for the meta-model.

    Attributes:
        coverage_strategy: Whether to check the share of training rows that the outer folds validate.
        test_aggregation: Which base models give the test features.
        branch_scope: Which branches to include as source models.
        allow_no_cv: If True, allow stacking without cross-validation (with warning).
        min_coverage_ratio: Minimum share of training rows validated by the outer folds.
            Keep 1.0 with STRICT, which does not check it.
        level: Stacking level for multi-level stacking (AUTO, LEVEL_1, LEVEL_2, LEVEL_3).
        allow_meta_sources: If True, allow other MetaModels as source models.
        max_level: Maximum allowed stacking level (for validation).
        relation_profile: If True, enforce relation-aware stacking guardrails.

    Example:
        >>> config = StackingConfig(
        ...     coverage_strategy=CoverageStrategy.DROP_INCOMPLETE,
        ...     test_aggregation=TestAggregation.WEIGHTED_MEAN,
        ...     min_coverage_ratio=0.5,
        ...     level=StackingLevel.AUTO,
        ...     allow_meta_sources=True
        ... )
    """

    coverage_strategy: CoverageStrategy = CoverageStrategy.STRICT
    test_aggregation: TestAggregation = TestAggregation.MEAN
    branch_scope: BranchScope = BranchScope.CURRENT_ONLY
    allow_no_cv: bool = False
    min_coverage_ratio: float = 1.0
    level: StackingLevel = StackingLevel.AUTO
    allow_meta_sources: bool = True
    max_level: int = 3
    relation_profile: bool = False

    def __post_init__(self):
        """Validate configuration after initialization."""
        if not 0.0 <= self.min_coverage_ratio <= 1.0:
            raise ValueError(
                f"min_coverage_ratio must be between 0 and 1, got {self.min_coverage_ratio}"
            )

        if self.max_level < 1 or self.max_level > 10:
            raise ValueError(
                f"max_level must be between 1 and 10, got {self.max_level}"
            )

        # Convert string values to enums if needed
        if isinstance(self.coverage_strategy, str):
            self.coverage_strategy = CoverageStrategy(self.coverage_strategy)
        if isinstance(self.test_aggregation, str):
            self.test_aggregation = TestAggregation(self.test_aggregation)
        if isinstance(self.branch_scope, str):
            self.branch_scope = BranchScope(self.branch_scope)
        if isinstance(self.level, str):
            if self.level == "auto":
                self.level = StackingLevel.AUTO
            else:
                self.level = StackingLevel(int(self.level))
        if isinstance(self.level, int):
            self.level = StackingLevel(self.level)

        self.validate_relation_safety()

    def validate_relation_safety(self) -> None:
        """Refuse silent coverage imputation in relation-aware stacking profiles."""
        if self.relation_profile and self.coverage_strategy == CoverageStrategy.IMPUTE_MEAN:
            raise ValueError(
                "CoverageStrategy.IMPUTE_MEAN is forbidden for relation-aware stacking; "
                "use STRICT, DROP_INCOMPLETE, or an explicitly declared missing-prediction policy."
            )

class MetaModel(BaseModelOperator):
    """Wrapper for meta-model stacking using pipeline predictions.

    Creates a meta-learner that uses predictions from previously trained
    models in the pipeline as input features. Implements stacked generalization
    with proper out-of-fold prediction handling to prevent data leakage.

    The meta-model:
    1. Collects out-of-fold (OOF) predictions from specified source models
    2. Constructs training features from these predictions
    3. Trains on these features using the provided sklearn-compatible model
    4. For test data, aggregates source model predictions across folds

    Multi-Level Stacking (Phase 7):
    MetaModel supports multi-level stacking where meta-models can use predictions
    from other meta-models as sources. This enables hierarchical ensemble architectures:
    - Level 0: Base models (PLS, RF, XGBoost, etc.)
    - Level 1: First meta-models (stack on Level 0)
    - Level 2: Second meta-models (stack on Level 0 + Level 1)
    - Level 3: Third meta-models (stack on all previous levels)

    The level is auto-detected by default but can be explicitly set via
    stacking_config.level. Circular dependencies are automatically prevented.

    Attributes:
        model: Sklearn-compatible model to use as meta-learner.
        source_models: Which models to use as sources ("all" or list of names).
        use_proba: For classification, use probabilities instead of class predictions.
        stacking_config: Configuration for OOF reconstruction and multi-level stacking.
        selector: Optional custom source model selector.
        finetune_space: Optional hyperparameter search space for Optuna finetuning.

    Example:
        >>> # Basic usage - stack all previous models
        >>> MetaModel(model=Ridge())
        >>>
        >>> # Explicit source selection
        >>> MetaModel(
        ...     model=Ridge(),
        ...     source_models=["PLS", "RandomForest", "XGBoost"]
        ... )
        >>>
        >>> # Multi-level stacking
        >>> pipeline = [
        ...     KFold(n_splits=5),
        ...     PLSRegression(n_components=5),         # Level 0
        ...     RandomForestRegressor(),               # Level 0
        ...     {"model": MetaModel(model=Ridge())},   # Level 1 (auto-detected)
        ...     {"model": MetaModel(                   # Level 2 (uses Level 0 + Level 1)
        ...         model=Lasso(),
        ...         stacking_config=StackingConfig(level=StackingLevel.LEVEL_2)
        ...     )},
        ... ]
        >>>
        >>> # With probability features for classification
        >>> MetaModel(
        ...     model=LogisticRegression(),
        ...     use_proba=True
        ... )
        >>>
        >>> # With Optuna hyperparameter tuning
        >>> MetaModel(
        ...     model=Ridge(),
        ...     finetune_space={"model__alpha": (0.001, 100.0)}
        ... )

    Notes:
        - Source models must be from earlier steps in the pipeline
        - In branched pipelines, only models from the current branch are used by default
        - For sample_partitioner branches, stacking is done within each partition
        - Multi-level stacking supports up to 3 levels by default (configurable)
        - Circular dependencies are automatically detected and prevented
    """

    _webapp_meta = {
        "category": "meta",
        "tier": "advanced",
        "tags": ["meta", "stacking", "ensemble", "meta-learning"],
    }

    def __init__(
        self,
        model: Any = None,
        source_models: str | list[str] = "all",
        use_proba: bool = False,
        stacking_config: StackingConfig | None = None,
        selector: Any | None = None,
        name: str | None = None,
        finetune_space: dict[str, Any] | None = None,
    ):
        """Initialize MetaModel operator.

        Args:
            model: Sklearn-compatible model to use as meta-learner.
                Must implement fit() and predict() methods.
            source_models: Specifies which models to use as sources:
                - "all": Use all previous models in the pipeline (default)
                - List[str]: Explicit list of model names to use
            use_proba: For classification tasks, if True use class probabilities
                as features instead of class predictions. For binary classification,
                uses the probability of the second class. For multiclass, uses
                the probabilities of all classes. Default False.
            stacking_config: Configuration for OOF reconstruction and multi-level
                stacking. If None, uses default StackingConfig.
            selector: Optional SourceModelSelector instance for custom selection.
                If provided, overrides source_models parameter.
            name: Optional name for the meta-model. If None, uses model class name.
            finetune_space: Optional hyperparameter search space for Optuna.
                Keys should use 'model__param' format for meta-learner params.
                Example: {"model__alpha": (0.001, 100.0)}

        Raises:
            ValueError: If model doesn't have required fit/predict methods.
            ValueError: If source_models is not "all" or a list of strings.
        """
        # Default to Ridge regression when no meta-learner is supplied
        if model is None:
            from sklearn.linear_model import Ridge
            model = Ridge()

        # Validate model has required methods
        if not hasattr(model, 'fit') or not hasattr(model, 'predict'):
            raise ValueError(
                f"Model must have fit() and predict() methods, "
                f"got {type(model).__name__}"
            )

        # Validate source_models
        if source_models != "all" and not isinstance(source_models, list):
            raise ValueError(
                f"source_models must be 'all' or a list of model names, "
                f"got {type(source_models).__name__}"
            )

        if isinstance(source_models, list) and not all(isinstance(s, str) for s in source_models):
            raise ValueError("All source_models entries must be strings")

        self.model = model
        self.source_models = source_models
        self.use_proba = use_proba
        self.stacking_config = stacking_config or StackingConfig()
        self.selector = selector
        self._name = name
        self.finetune_space = finetune_space

        # Track detected level (will be set during execution)
        self._detected_level: int | None = None

    def get_controller_type(self) -> str:
        """Return the type of controller that handles this operator.

        Returns:
            str: "meta" to indicate MetaModelController should handle this.
        """
        return "meta"

    @property
    def level(self) -> int:
        """Get the stacking level of this meta-model.

        Returns the detected level if AUTO, otherwise the configured level.

        Returns:
            int: Stacking level (1, 2, or 3).
        """
        if self.stacking_config.level == StackingLevel.AUTO:
            return self._detected_level or 1
        return int(self.stacking_config.level.value)

    # Keys in finetune_space that are control parameters, not model hyperparameters
    _FINETUNE_CONTROL_KEYS = frozenset({
        'n_trials', 'approach', 'eval_mode', 'sampler', 'train_params',
        'verbose', 'pruner', 'seed', 'storage', 'study_name', 'resume',
        'direction', 'force_params', 'phases', 'metric',
    })

    def get_finetune_params(self) -> dict[str, Any] | None:
        """Get finetuning parameters for Optuna optimization.

        Separates control keys (n_trials, sampler, approach, etc.) from
        model hyperparameter specs, returning them in the format expected
        by OptunaManager.

        Returns:
            Dict with finetune configuration or None if no finetuning configured.
        """
        if not self.finetune_space:
            return None

        # Separate control keys from model hyperparameter specs
        control = {}
        model_params = {}
        for key, value in self.finetune_space.items():
            if key in self._FINETUNE_CONTROL_KEYS:
                control[key] = value
            else:
                model_params[key] = value

        result = {
            'model_params': model_params,
            'n_trials': control.get('n_trials', 50),
            'approach': control.get('approach', 'grouped'),
            'eval_mode': control.get('eval_mode', 'mean'),
            'verbose': control.get('verbose', 0),
        }
        # Forward any additional control keys
        for key in ('sampler', 'pruner', 'seed', 'storage', 'study_name',
                     'resume', 'direction', 'force_params', 'train_params', 'phases', 'metric'):
            if key in control:
                result[key] = control[key]

        return result

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get parameters for this operator.

        Parameters:
            deep: If True, returns nested parameters from the model.

        Returns:
            dict: Parameter names mapped to their values.
        """
        params = {
            'model': self.model,
            'source_models': self.source_models,
            'use_proba': self.use_proba,
            'stacking_config': self.stacking_config,
            'selector': self.selector,
            'name': self._name,
            'finetune_space': self.finetune_space,
        }

        if deep and hasattr(self.model, 'get_params'):
            model_params = self.model.get_params(deep=True)
            for key, value in model_params.items():
                params[f'model__{key}'] = value

        return params

    def set_params(self, **params) -> 'MetaModel':
        """Set the parameters of this operator.

        Parameters:
            **params: Operator parameters. Supports nested parameters
                for the model using 'model__param_name' syntax.

        Returns:
            self: MetaModel instance.
        """
        # Separate model params from operator params
        model_params = {}
        operator_params = {}

        for key, value in params.items():
            if key.startswith('model__'):
                model_params[key[7:]] = value  # Strip 'model__' prefix
            else:
                operator_params[key] = value

        # Set operator params
        for key, value in operator_params.items():
            if key == 'name':
                self._name = value
            elif key in self.get_params(deep=False):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")

        # Set model params
        if model_params and hasattr(self.model, 'set_params'):
            self.model.set_params(**model_params)

        return self

    @property
    def name(self) -> str:
        """Get the display name for this meta-model.

        Returns:
            str: User-provided name or 'MetaModel_<model_class>'.
        """
        if self._name:
            return self._name
        return f"MetaModel_{type(self.model).__name__}"

    def recipe_steps(self, before: list[Any], step: Mapping[str, Any]) -> list[Any]:
        """Write this stack in the language of the recipes: a merge of predictions, then the learner.

        Args:
            before: The steps before this one, already written.
            step: The step that holds this operator, with its other keys.

        Returns:
            The steps before, the merge and the model.
        """
        config = self.stacking_config
        closes = before[-1] if before and isinstance(before[-1], Mapping) else {}
        if "branch" in closes and config.branch_scope == BranchScope.CURRENT_ONLY:
            raise ValueError("this MetaModel follows a branch and reads only its own branch; write it at the end of each branch, or give branch_scope=BranchScope.ALL_BRANCHES")
        if config.test_aggregation != TestAggregation.MEAN:
            raise ValueError("the saved stack predicts new samples with the base models fitted on all training rows, and its test scores must describe those models; leave test_aggregation out")
        if config.coverage_strategy != CoverageStrategy.STRICT:
            warnings.warn(f"coverage_strategy={config.coverage_strategy.name} changes nothing: the inner folds of a stack predict each of its training rows", stacklevel=2)
        merged = "prediction" in str(closes.get("merge", ""))
        entry = self._source_entry(before)
        if merged and entry != {"select": "all"} and closes["merge"] not in ("predictions", {"predictions": "all"}):
            raise ValueError("this merge already chooses the models; leave source_models, selector and use_proba out of the MetaModel")
        if not (merged and entry == {"select": "all"}):
            before = before[:-1] if merged else before
            before = [*before, {"merge": "predictions" if entry == {"select": "all"} else {"predictions": [entry]}}]
        written = {"name": self.name, **step, "model": self.model}
        if self.finetune_space:
            finetune = self.get_finetune_params() or {}
            space = {key.removeprefix("model__"): values for key, values in finetune["model_params"].items()}
            written["finetune_params"] = {**finetune, "model_params": space}
        return [*before, written]

    def _source_entry(self, before: list[Any]) -> dict[str, Any]:
        """The models that the merge reads."""
        from .selection import AllPreviousModelsSelector, DiversitySelector, ExplicitModelSelector, TopKByMetricSelector

        named, stacked = _named_models(before)
        selector, sources = self.selector, self.source_models
        entry: dict[str, Any] = {}
        if type(selector) is TopKByMetricSelector:
            order = {} if selector.ascending is None else {"ascending": selector.ascending}
            per_class = {"diverse_fold_candidates": {"max_per_class": selector.k, "preferred_classes": [], **order}}
            entry["select"] = per_class if selector.per_class else {"fold_candidates_top_k": selector.k, **order}
            entry |= {} if selector.metric == "val_score" else {"metric": selector.metric}
        elif type(selector) is DiversitySelector:
            entry["select"] = {"diverse_fold_candidates": {"max_per_class": selector.max_per_class, "preferred_classes": list(selector.preferred_classes)}}
        elif type(selector) is ExplicitModelSelector:
            entry["select"] = [name for name in selector.model_names if selector.strict or name in named]
        elif type(selector) is AllPreviousModelsSelector and not selector.include_averaged:
            entry["select"] = [name for name, model in named.items() if type(model).__name__ not in selector.exclude_classnames]
        elif selector is not None:
            raise ValueError(f"{type(selector).__name__} has no recipe text; name the models in source_models")
        elif sources != "all":
            entry["select"] = list(sources)
        elif stacked:
            # A plain merge reads only the models after the last stack.
            entry["select"] = [name for name in named if self.stacking_config.allow_meta_sources or name not in stacked]
        else:
            entry["select"] = "all"
        return entry | ({"proba": True} if self.use_proba else {})

    def __repr__(self) -> str:
        """Return string representation."""
        source_str = (
            self.source_models if isinstance(self.source_models, str)
            else f"[{', '.join(self.source_models[:3])}{'...' if len(self.source_models) > 3 else ''}]"
        )
        return (
            f"MetaModel(model={type(self.model).__name__}, "
            f"source_models={source_str}, "
            f"use_proba={self.use_proba})"
        )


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
