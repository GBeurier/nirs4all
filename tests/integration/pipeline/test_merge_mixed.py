"""A merge of predictions refuses a branch without a model. `test_ported_branch_merges.py` has the values of each merge."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset

# Mark all tests in this module as sklearn-only (no deep learning dependencies)
pytestmark = pytest.mark.sklearn


def create_test_dataset(n_samples: int = 100, n_features: int = 50, seed: int = 42) -> SpectroDataset:
    """Create a synthetic dataset for integration testing.

    Uses a local RNG (np.random.default_rng) instead of np.random.seed to
    avoid global random state pollution across parallel xdist workers.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features))
    y = np.sum(X[:, :5], axis=1) + rng.standard_normal(n_samples) * 0.1

    # Split into train/test (80/20)
    n_train = int(n_samples * 0.8)

    dataset = SpectroDataset(name="test_merge_mixed")
    dataset.add_samples(X[:n_train], indexes={"partition": "train"})
    dataset.add_targets(y[:n_train])
    dataset.add_samples(X[n_train:], indexes={"partition": "test"})
    dataset.add_targets(y[n_train:])

    return dataset

class TestAsymmetricBranches:
    """Test asymmetric branch scenarios (models in some, not others)."""

    def test_asymmetric_error_without_mixed_merge(self, tmp_path):
        """Test that requesting predictions from branch without models raises informative error."""
        dataset = create_test_dataset(n_samples=100, n_features=50)

        pipeline = [
            KFold(n_splits=3, shuffle=True, random_state=42),
            {"branch": [
                [roles.SNV(), {"model": PLSRegression(n_components=5)}],  # Branch 0: has model
                [roles.MSC(), StandardScaler()],                  # Branch 1: NO model
            ]},
            {"merge": "predictions"},  # Will fail - branch 1 has no model
            {"model": Ridge(alpha=1.0)}
        ]


        # Should raise an error about missing predictions with resolution suggestion
        with pytest.raises(ValueError) as exc_info:
            nirs4all.run(pipeline, dataset, workspace_path=tmp_path / "workspace", verbose=0)

        assert "has no model" in str(exc_info.value)
