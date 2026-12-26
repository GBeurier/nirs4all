"""The tasks of a target."""

from __future__ import annotations

from enum import StrEnum


class TaskType(StrEnum):
    """What a model predicts."""

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"

    @property
    def is_classification(self) -> bool:
        """Whether the target is a class."""
        return self is not TaskType.REGRESSION

    @property
    def is_regression(self) -> bool:
        """Whether the target is an amount."""
        return self is TaskType.REGRESSION


# The names that a user can give.
TASK_NAMES: dict[str, str] = {
    "regression": "regression",
    "reg": "regression",
    "binary": "binary_classification",
    "binary_classification": "binary_classification",
    "multiclass": "multiclass_classification",
    "multiclass_classification": "multiclass_classification",
    "classification": "_any_classification",
    "clf": "_any_classification",
}
