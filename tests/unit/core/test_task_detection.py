"""The task that IO detects, as the SDK names it. The rule has its tests in IO."""

import numpy as np
import pytest

from nirs4all.core.task_detection import detect_task_type
from nirs4all.core.task_type import TaskType


@pytest.mark.parametrize("targets, expected", [
    ([0.0, 1.0, np.nan, 0.0], TaskType.BINARY_CLASSIFICATION),
    ([[0], [1], [2]], TaskType.MULTICLASS_CLASSIFICATION),
    ([0.5, 1.5, 2.5], TaskType.REGRESSION),
    (["Tauro", "Renzo", "Tauro"], TaskType.BINARY_CLASSIFICATION),
])
def test_the_task_of_io_has_the_name_of_the_sdk(targets, expected):
    assert detect_task_type(np.asarray(targets)) is expected


def test_targets_without_a_value_are_refused():
    with pytest.raises(ValueError, match="NaN"):
        detect_task_type(np.array([np.nan, np.nan]))
    with pytest.raises(ValueError, match="declare train_y"):
        detect_task_type(np.array([]))
