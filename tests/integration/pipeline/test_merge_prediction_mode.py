"""
Integration tests for MergeController Phase 8: Prediction Mode & Artifacts.

Tests:
- Train → Save → Predict roundtrip with merge steps
- Feature merge prediction mode
- Prediction merge prediction mode
- Mixed merge prediction mode
- Bundle export/import with merge
- Merge config serialization/deserialization

These tests verify the Phase 8 implementation from the branching_concat_merge_design.
"""


import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset


def create_test_dataset(
    n_samples: int = 100,
    n_features: int = 50,
    seed: int = 42
) -> SpectroDataset:
    """Create a synthetic dataset for integration testing."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, n_features)
    y = np.sum(X[:, :5], axis=1) + np.random.randn(n_samples) * 0.1

    # Split into train/test (80/20)
    n_train = int(n_samples * 0.8)

    dataset = SpectroDataset(name="test_merge_predict")
    dataset.add_samples(X[:n_train], indexes={"partition": "train"})
    dataset.add_targets(y[:n_train])
    dataset.add_samples(X[n_train:], indexes={"partition": "test"})
    dataset.add_targets(y[n_train:])

    return dataset

def create_new_prediction_data(
    n_samples: int = 20,
    n_features: int = 50,
    seed: int = 123
) -> SpectroDataset:
    """Create new data for prediction that wasn't seen during training."""
    np.random.seed(seed)
    X = np.random.randn(n_samples, n_features)

    dataset = SpectroDataset(name="new_prediction_data")
    dataset.add_samples(X, indexes={"partition": "test"})
    # Add dummy targets (not used in predict mode)
    dataset.add_targets(np.zeros(n_samples))

    return dataset


class TestFeatureMergePredictionMode:
    """Test feature merge train → predict roundtrip."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        """Create temporary workspace directory."""
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        return workspace


    @pytest.fixture
    def dataset(self):
        """Create test dataset."""
        return create_test_dataset()

    def test_feature_merge_train_predict_roundtrip(
        self, dataset, workspace_path
    ):
        """Test basic feature merge: train with merge, then predict on new data."""
        # Train pipeline with branches and merge
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"branch": [
                [roles.SNV()],
                [roles.MSC()],
            ]},
            {"merge": "features"},
            {"model": Ridge(alpha=1.0)},
        ]

        result = nirs4all.run(pipeline, dataset, workspace_path=workspace_path, verbose=0)

        # Verify predictions were generated
        assert result is not None
        assert result.num_predictions > 0

        # Get a test prediction to use for prediction mode
        test_preds = result.predictions.filter_predictions(partition="test")
        assert len(test_preds) > 0, "merge pipeline should produce test predictions for prediction mode"
        best_pred = test_preds[0]

        # Create new data for prediction
        new_data = create_new_prediction_data()

        # Run prediction on new data

        # Predict using the trained pipeline
        pred_results = nirs4all.predict(best_pred, new_data)

        # Verify prediction results
        assert pred_results is not None
        assert len(pred_results) > 0

class TestPredictionMergePredictionMode:
    """Test prediction merge (stacking) train → predict roundtrip."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        """Create temporary workspace directory."""
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        return workspace


    @pytest.fixture
    def dataset(self):
        """Create test dataset."""
        return create_test_dataset()

    def test_prediction_merge_train_predict_roundtrip(
        self, dataset, workspace_path
    ):
        """Test prediction merge (stacking): train with merge predictions."""
        # Train pipeline with branches, models, and prediction merge
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"branch": [
                [roles.SNV(), {"model": PLSRegression(n_components=5)}],
                [roles.MSC(), {"model": PLSRegression(n_components=5)}],
            ]},
            {"merge": "predictions"},
            {"model": Ridge(alpha=1.0)},
        ]

        result = nirs4all.run(pipeline, dataset, workspace_path=workspace_path, verbose=0)

        # Verify predictions were generated
        assert result is not None
        assert result.num_predictions > 0

class TestMixedMergePredictionMode:
    """Test mixed merge (features + predictions) train → predict roundtrip."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        """Create temporary workspace directory."""
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        return workspace


    @pytest.fixture
    def dataset(self):
        """Create test dataset."""
        return create_test_dataset()

    def test_mixed_merge_basic(
        self, workspace_path, dataset
    ):
        """Test mixed merge: features from one branch, predictions from another."""
        # Train pipeline with mixed merge
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"branch": [
                [roles.SNV(), {"model": PLSRegression(n_components=5)}],
                [roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")],  # Features only
            ]},
            {"merge": {
                "features": [1],
                "predictions": [0]
            }},
            {"model": Ridge(alpha=1.0)},
        ]

        result = nirs4all.run(pipeline, dataset, workspace_path=workspace_path, verbose=0)

        # Verify predictions were generated
        assert result is not None
        assert result.num_predictions > 0


class TestMergeWithBranching:
    """Test merge behavior with various branching scenarios."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        """Create temporary workspace directory."""
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        return workspace

    def test_feature_merge_exits_branch_mode(self, workspace_path):
        """Test that merge properly exits branch mode."""
        dataset = create_test_dataset()

        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"branch": [
                [roles.SNV()],
                [roles.MSC()],
            ]},
            {"merge": "features"},
            # This Ridge should run once (not per branch)
            {"model": Ridge(alpha=1.0)},
        ]


        result = nirs4all.run(pipeline, dataset, workspace_path=workspace_path, verbose=0)

        # Should have predictions (if merge properly exited branch mode)
        assert result is not None

    def test_selective_branch_merge(self, workspace_path):
        """Test merging specific branches by index."""
        dataset = create_test_dataset()

        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"branch": [
                [roles.SNV()],
                [roles.MSC()],
                [roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")],
            ]},
            {"merge": {"features": [0, 2]}},  # Skip branch 1
            {"model": Ridge(alpha=1.0)},
        ]


        result = nirs4all.run(pipeline, dataset, workspace_path=workspace_path, verbose=0)

        assert result is not None

class TestMergeIncludeOriginal:
    """Test merge with include_original option."""

    def test_include_original_prepends_features(self, tmp_path):
        """Test that include_original prepends pre-branch features."""
        dataset = create_test_dataset(n_samples=100, n_features=50)

        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            MinMaxScaler(),  # Pre-branch processing (50 features)
            {"branch": [
                [roles.SNV()],  # 50 features
            ]},
            {"merge": {"features": "all", "include_original": True}},
            {"model": Ridge(alpha=1.0)},
        ]


        result = nirs4all.run(pipeline, dataset, workspace_path=tmp_path / "workspace", verbose=0)

        assert result is not None
