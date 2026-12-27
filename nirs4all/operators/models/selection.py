"""Which models a stack reads. DAG-ML makes the choice inside the folds; these objects hold it for a :class:`MetaModel`."""

from __future__ import annotations

from collections.abc import Collection, Sequence


class SourceModelSelector:
    """What the selectors have in common, for a type annotation."""


class AllPreviousModelsSelector(SourceModelSelector):
    """All the models before the stack.

    Args:
        exclude_classnames: The classes to leave out, such as `{"Ridge"}`.
    """

    def __init__(self, exclude_classnames: Collection[str] = ()) -> None:
        self.exclude_classnames = set(exclude_classnames)


class ExplicitModelSelector(SourceModelSelector):
    """The models with these names.

    Args:
        model_names: The names of the models.
        strict: Whether a name that no model has is an error. Without it, the name is left out.
    """

    def __init__(self, model_names: Sequence[str], strict: bool = True) -> None:
        if not model_names:
            raise ValueError("model_names names one model or more")
        self.model_names = list(model_names)
        self.strict = strict


class TopKByMetricSelector(SourceModelSelector):
    """The best models of the validation rows.

    Args:
        k: How many scores. Each model has one for each inner fold, so a model with the two best scores fills `k=2` alone.
        metric: The metric that ranks them, or `val_score` for the metric of the run.
        ascending: Whether a lower value is better. By default, the metric says it.
        per_class: Whether `k` counts for each class of models.
    """

    def __init__(self, k: int, metric: str = "val_score", ascending: bool | None = None, per_class: bool = False) -> None:
        if k < 1:
            raise ValueError(f"k is at least 1, not {k}")
        self.k = k
        self.metric = metric
        self.ascending = ascending
        self.per_class = per_class


class DiversitySelector(SourceModelSelector):
    """The best models of each class of models.

    Args:
        max_per_class: How many scores of one class. Each model has one for each inner fold.
        preferred_classes: The classes that come first.
    """

    def __init__(self, max_per_class: int = 1, preferred_classes: Sequence[str] = ()) -> None:
        if max_per_class < 1:
            raise ValueError(f"max_per_class is at least 1, not {max_per_class}")
        self.max_per_class = max_per_class
        self.preferred_classes = list(preferred_classes)
