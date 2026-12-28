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


IO_TASKS = {"regression": TaskType.REGRESSION, "binary": TaskType.BINARY_CLASSIFICATION, "multiclass": TaskType.MULTICLASS_CLASSIFICATION}
