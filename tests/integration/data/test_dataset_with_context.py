"""
Tests for dataset working with both dict and DataSelector.

This module verifies backward compatibility during context migration.
"""

import numpy as np
import pytest

from nirs4all.data.dataset import SpectroDataset


class TestDatasetWithSelector:
    """Tests for dataset.x() and dataset.y() with both formats."""

    def test_x_with_dict_selector(self):
        """Test dataset.x() works with dict selector (legacy)."""
        dataset = SpectroDataset("test")

        # Add data
        X = np.random.rand(100, 50)
        dataset.add_samples(X, {"partition": "train"})

        # Get data with dict selector
        X_train = dataset.x({"partition": "train"})

        assert X_train.shape == (100, 50)
        # Check data is close (allow floating point precision differences)
        np.testing.assert_allclose(X_train, X, rtol=1e-5)


    def test_x_with_none_selector(self):
        """Test dataset.x() works with None selector."""
        dataset = SpectroDataset("test")

        # Add data
        X = np.random.rand(100, 50)
        dataset.add_samples(X, {"partition": "train"})

        # Get all data with None selector
        X_all = dataset.x(None)

        assert X_all.shape == (100, 50)

    def test_y_with_dict_selector(self):
        """Test dataset.y() works with dict selector (legacy)."""
        dataset = SpectroDataset("test")

        # Add data
        X = np.random.rand(100, 50)
        y = np.array([0, 1] * 50)
        dataset.add_samples(X, {"partition": "train"})
        dataset.add_targets(y)

        # Get targets with dict selector
        y_train = dataset.y({"partition": "train"})

        assert len(y_train) == 100
        # Flatten if needed and check values
        y_train_flat = y_train.ravel()
        np.testing.assert_array_equal(y_train_flat, y)


    def test_augment_samples_with_dict_selector(self):
        """Test augment_samples works with dict selector."""
        dataset = SpectroDataset("test")

        # Add base data
        X = np.random.rand(100, 50)
        dataset.add_samples(X, {"partition": "train"})

        # Augment with dict selector
        X_aug = np.random.rand(100, 50)
        aug_ids = dataset.augment_samples(
            X_aug,
            ["raw", "noise"],
            "aug_v1",
            {"partition": "train"},
            count=1
        )

        assert len(aug_ids) == 100
