"""Refusal of a prediction merge when neither branch has a model. `test_ported_branch_merges.py` has the values of each merge."""

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset


def create_test_dataset(n_samples: int = 100, n_features: int = 50, seed: int = 42) -> SpectroDataset:
    """Create a synthetic dataset for integration testing."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, n_features)
    y = np.sum(X[:, :5], axis=1) + np.random.randn(n_samples) * 0.1

    # Split into train/test (80/20)
    n_train = int(n_samples * 0.8)

    dataset = SpectroDataset(name="test_merge_predictions")
    dataset.add_samples(X[:n_train], indexes={"partition": "train"})
    dataset.add_targets(y[:n_train])
    dataset.add_samples(X[n_train:], indexes={"partition": "test"})
    dataset.add_targets(y[n_train:])

    return dataset


class TestPredictionMergeErrors:
    """Test error handling for prediction merge."""

    def test_merge_predictions_without_models_raises(self):
        """Test that merging predictions from branch without models raises error."""
        dataset = create_test_dataset(n_samples=100, n_features=50)

        pipeline = [
            KFold(n_splits=3, shuffle=True, random_state=42),
            {"branch": [
                [roles.SNV()],  # No model!
                [roles.MSC()],  # No model!
            ]},
            {"merge": "predictions"},  # Will fail - no models in branches
            {"model": Ridge(alpha=1.0)}
        ]


        # Should raise an error about missing predictions
        with pytest.raises(ValueError):
            nirs4all.run(pipeline, dataset, verbose=0)
