"""Task of a target. IO owns the rule."""

import numpy as np

from nirs4all.core.task_type import _TASK_TYPE_ALIASES, TaskType


def detect_task_type(y: np.ndarray) -> TaskType:
    """Return the task that IO detects from the target values.

    Raises:
        ValueError: If no target has a value.
    """
    from nirs4all_io import detect_target_task

    task, confidence = detect_target_task(y)
    if not confidence:
        hint = "" if np.size(y) else ". The dataset has no target: declare train_y, or target_column for a column of the feature file"
        raise ValueError(f"Target array contains only NaN or empty values{hint}")
    return TaskType(_TASK_TYPE_ALIASES[task])
