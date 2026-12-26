"""Declared positional validation survives typed configuration projection."""

import numpy as np

from nirs4all.data.config import DatasetConfigs


def test_embedded_validation_targets_are_removed_from_the_feature_matrix():
    x = np.arange(64, dtype=np.float32).reshape(16, 4)
    config = DatasetConfigs({"train_x": x[:12, :3], "train_y": x[:12, 3], "val_x": x[12:], "val_y_filter": [3]}, task_type="regression")
    dataset = config.get_dataset_at(0)
    np.testing.assert_array_equal(dataset.x({"partition": "val"}, layout="2d"), x[12:, :3])
    np.testing.assert_array_equal(dataset.y({"partition": "val"}).ravel(), x[12:, 3])
