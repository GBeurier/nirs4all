"""
Integration tests for sample exclusion infrastructure.

Tests the end-to-end functionality of sample exclusion including:
- Filter components (YOutlierFilter, CompositeFilter)
- Indexer exclusion tracking (mark_excluded, reset_exclusions)
- Cascade to augmented samples

Note: These tests verify the underlying infrastructure used by
the ExcludeController (`exclude` keyword) in pipelines.
"""

import numpy as np
import pytest
from n4m import roles

from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.filters.base import CompositeFilter


class TestExclusionIntegration:
    """Integration tests for sample exclusion functionality."""

    @pytest.fixture
    def dataset_with_outliers(self):
        """Create a dataset with known outliers for testing."""
        np.random.seed(42)

        # Create normal samples
        n_normal = 50
        X_normal = np.random.rand(n_normal, 100)
        y_normal = np.random.normal(50, 10, n_normal)

        # Add some outliers
        n_outliers = 5
        X_outliers = np.random.rand(n_outliers, 100)
        y_outliers = np.array([200, -100, 250, -150, 300])  # Extreme values

        X = np.vstack([X_normal, X_outliers])
        y = np.concatenate([y_normal, y_outliers])

        dataset = SpectroDataset("test_outliers")
        dataset.add_samples(X, {"partition": "train"})
        dataset.add_targets(y)

        return dataset, n_normal, n_outliers


    def test_reset_exclusions(self, dataset_with_outliers):
        """Test that exclusions can be reset."""
        dataset, n_normal, n_outliers = dataset_with_outliers

        # Mark some as excluded
        dataset._indexer.mark_excluded([0, 1, 2], reason="test")

        # Verify exclusion
        summary_before = dataset._indexer.get_exclusion_summary()
        assert summary_before["total_excluded"] == 3

        # Reset
        n_reset = dataset._indexer.reset_exclusions()
        assert n_reset == 3

        # Verify reset
        summary_after = dataset._indexer.get_exclusion_summary()
        assert summary_after["total_excluded"] == 0


class TestExclusionWithAugmentation:
    """Tests for exclusion with augmented samples."""

    @pytest.fixture
    def dataset_with_augmented(self):
        """Create dataset with base and augmented samples."""
        np.random.seed(42)

        # Base samples
        X = np.random.rand(20, 100)
        y = np.concatenate([
            np.random.normal(50, 5, 18),
            [200, -100]  # 2 outliers at indices 18, 19
        ])

        dataset = SpectroDataset("test_augmented")
        dataset.add_samples(X, {"partition": "train"})
        dataset.add_targets(y)

        # Add augmented samples for outliers using add_samples_batch
        # This simulates having augmented versions of outlier samples
        X_aug = np.random.rand(4, 1, 100)  # 4 augmented samples, 1 processing, 100 features
        indexes_list = [
            {"partition": "train", "origin": 18, "augmentation": "noise"},
            {"partition": "train", "origin": 18, "augmentation": "noise"},
            {"partition": "train", "origin": 19, "augmentation": "noise"},
            {"partition": "train", "origin": 19, "augmentation": "noise"},
        ]
        dataset.add_samples_batch(X_aug, indexes_list)

        return dataset

    def test_cascade_excludes_augmented_samples(self, dataset_with_augmented):
        """Test that excluding base samples cascades to their augmentations."""
        dataset = dataset_with_augmented

        # Get count before exclusion
        selector = {"partition": "train"}
        count_before = len(dataset._indexer.x_indices(selector, include_excluded=False))

        # Mark outlier base samples (18, 19) as excluded with cascade
        n_excluded = dataset._indexer.mark_excluded([18, 19], reason="outlier", cascade_to_augmented=True)

        # Should exclude base samples + their augmentations
        # 2 base + 4 augmented = 6
        assert n_excluded == 6

        count_after = len(dataset._indexer.x_indices(selector, include_excluded=False))
        assert count_after == count_before - 6

    def test_no_cascade_option(self, dataset_with_augmented):
        """Test excluding without cascading to augmented samples."""
        dataset = dataset_with_augmented

        # Mark base sample without cascade
        n_excluded = dataset._indexer.mark_excluded([18], reason="outlier", cascade_to_augmented=False)

        # Should only exclude the base sample
        assert n_excluded == 1

    def test_exclusion_summary_tracks_augmented(self, dataset_with_augmented):
        """Test that exclusion summary correctly tracks augmented samples."""
        dataset = dataset_with_augmented

        dataset._indexer.mark_excluded([18, 19], reason="test_outlier", cascade_to_augmented=True)

        summary = dataset._indexer.get_exclusion_summary()
        assert summary["total_excluded"] == 6
        assert "test_outlier" in summary["by_reason"]
