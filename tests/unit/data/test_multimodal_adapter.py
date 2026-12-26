"""Typed IO sources retain identities and ranks at the DAG host boundary."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, RaggedSeriesBatch, RaggedSeriesSource, TensorSource
from sklearn.model_selection import GroupKFold

from nirs4all.core.task_type import TaskType
from nirs4all.data.targets import Targets


@pytest.mark.parametrize("indices", [[], [0, 0], [-1], [8], [0.5], [[0]], [True]])
def test_target_fit_indices_reject_invalid_subset(indices: Any) -> None:
    targets = Targets()
    with pytest.raises(ValueError, match="fit_indices"):
        targets.add_targets(np.arange(8), fit_indices=indices)
    assert targets.num_processings == 0


def test_target_fit_indices_are_initialization_only_and_infer_task_from_train() -> None:
    targets = Targets()
    # Appending with a new fitting subset must never replace the initial encoder.
    targets.add_targets(np.array([0., 1., 0., 1.]), fit_indices=[0, 1, 2])
    assert targets.task_type is not None and targets.task_type.is_classification
    with pytest.raises(ValueError, match="initializing"):
        targets.add_targets([0.], fit_indices=[0])
    regression = Targets()
    regression.add_targets(np.array([0.25, 0., 0.75, 1.]), fit_indices=[0, 2])
    assert regression.task_type == TaskType.REGRESSION
    np.testing.assert_array_equal(regression.get_targets().ravel(), [0.25, 0., 0.75, 1.])


@pytest.mark.parametrize("class_count,explicit", [(60, False), (101, True)])
def test_numeric_class_axis_preserves_int64_above_heuristic_threshold(class_count: int, explicit: bool) -> None:
    labels = np.iinfo(np.int64).max - np.arange(class_count, dtype=np.int64)
    targets = Targets()
    if explicit:
        targets.set_task_type(TaskType.MULTICLASS_CLASSIFICATION)
    targets.add_targets(labels, fit_indices=np.arange(class_count))
    encoded = targets.get_targets()
    assert len(np.unique(encoded)) == class_count
    assert targets.task_type is not None and targets.task_type.is_classification
