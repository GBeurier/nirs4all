"""Merges of features: two models after one merge, and the refusals. `test_ported_branch_merges.py` has the values of each merge."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit

import nirs4all
from nirs4all.data.dataset import SpectroDataset


def create_test_dataset(n_samples: int = 100, n_features: int = 50, seed: int = 42) -> SpectroDataset:
    """Create a synthetic dataset for integration testing."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, n_features)
    y = np.sum(X[:, :5], axis=1) + np.random.randn(n_samples) * 0.1

    # Split into train/test (80/20)
    n_train = int(n_samples * 0.8)

    dataset = SpectroDataset(name="test_merge_features")
    dataset.add_samples(X[:n_train], indexes={"partition": "train"})
    dataset.add_targets(y[:n_train])
    dataset.add_samples(X[n_train:], indexes={"partition": "test"})
    dataset.add_targets(y[n_train:])

    return dataset

class TestMergeModelIntegration:
    """Test merge followed by model training."""

    def test_merge_then_multiple_models(self):
        """Test feature merge followed by multiple models."""
        dataset = create_test_dataset(n_samples=100, n_features=50)

        pipeline = [
            ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
            {"branch": [
                [roles.SNV()],
                [roles.MSC()],
            ]},
            {"merge": "features"},
            {"model": Ridge(alpha=1.0)},
            {"model": PLSRegression(n_components=5)},
        ]

        result = nirs4all.run(pipeline, dataset, verbose=0)

        assert result is not None
        # Should have predictions from both models
        assert result.num_predictions >= 2

class TestMergeEdgeCases:
    """Test edge cases and error handling."""

    def test_merge_without_branch_raises(self):
        """Test that merge without preceding branch raises error."""
        dataset = create_test_dataset(n_samples=100, n_features=50)

        pipeline = [
            ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
            roles.SNV(),
            {"merge": "features"},  # No branch before this!
            {"model": Ridge(alpha=1.0)}
        ]


        with pytest.raises(ValueError):
            nirs4all.run(pipeline, dataset, verbose=0)

    def test_merge_invalid_branch_index(self):
        """Test that invalid branch index raises error."""
        dataset = create_test_dataset(n_samples=100, n_features=50)

        pipeline = [
            ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
            {"branch": [
                [roles.SNV()],
                [roles.MSC()],
            ]},
            {"merge": {"features": [0, 5]}},  # Branch 5 doesn't exist
            {"model": Ridge(alpha=1.0)}
        ]


        with pytest.raises(ValueError):
            nirs4all.run(pipeline, dataset, verbose=0)
