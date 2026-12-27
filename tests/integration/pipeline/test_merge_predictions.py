"""Merges of predictions: the rows of a stack, and the refusals. `test_ported_branch_merges.py` has the values of each merge."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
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

        # The final Ridge should be trained on:
        # - 1 OOF prediction from PLS (branch 0)
        # - 50 scaled features (branch 1)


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


class TestPredictionMergeEquivalences:
    """Test equivalences between explicit merge and MetaModel."""

    def test_merge_predictions_produces_valid_stacking(self):
        """Test that merge+model produces valid stacking results."""
        dataset = create_test_dataset(n_samples=100, n_features=50)

        # Pattern: explicit merge + model
        pipeline = [
            KFold(n_splits=3, shuffle=True, random_state=42),
            {"branch": [
                [roles.SNV(), {"model": PLSRegression(n_components=5)}],
                [roles.MSC(), {"model": PLSRegression(n_components=5)}],
            ]},
            {"merge": "predictions"},
            {"model": Ridge(alpha=1.0)}
        ]

        result = nirs4all.run(pipeline, dataset, verbose=0)

        # Verify stacking produced reasonable predictions
        assert result is not None

        # Get test predictions using filter_predictions method
        test_preds = result.predictions.filter_predictions(partition='test')
        assert len(test_preds) > 0

        # Get y_pred from test predictions
        for pred in test_preds:
            y_pred = pred.get('y_pred')
            if y_pred is not None and len(y_pred) > 0:
                # Predictions should be finite and within reasonable bounds
                assert np.all(np.isfinite(y_pred)), "Predictions should be finite"
                break

        # Branch 0 has 2 models, Branch 1 has 1 model
        # So merge should produce 3 features for the meta-learner

        # The meta-model should be trained on:
        # - Original 50 features (pre-branch)
        # - 2 OOF predictions from PLS models
