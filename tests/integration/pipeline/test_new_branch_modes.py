"""
Integration tests for new unified branch modes (Phase 4).

Tests the new separation branch syntax:
- Mode detection (duplication vs separation)
- by_metadata separation branches (basic)
- Legacy pattern error handling

Note: Full separation branch testing with merge will be in Phase 5.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset


def create_simple_dataset() -> SpectroDataset:
    """Create a simple single-source test dataset."""
    np.random.seed(42)

    n_samples = 100
    n_features = 50

    X = np.random.randn(n_samples, n_features)
    y = np.sum(X[:, :5], axis=1) + np.random.randn(n_samples) * 0.1

    dataset = SpectroDataset(name="simple_test")
    dataset.add_samples(X[:80], indexes={"partition": "train"})
    dataset.add_samples(X[80:], indexes={"partition": "test"})
    dataset.add_targets(y[:80])
    dataset.add_targets(y[80:])

    return dataset


class TestDuplicationBranchesStillWork:
    """Test that existing duplication branch syntax still works."""

    @pytest.fixture
    def workspace_path(self, tmp_path):
        workspace = tmp_path / "workspace"
        workspace.mkdir(parents=True)
        return workspace


    @pytest.fixture
    def dataset(self):
        return create_simple_dataset()

    def test_list_syntax_duplication_branch(self, workspace_path, dataset):
        """Test list syntax duplication branch still works."""
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"branch": [
                [StandardScaler()],
                [MinMaxScaler()],
            ]},
            {"model": Ridge(alpha=1.0)},
        ]

        result = nirs4all.run(pipeline, dataset, workspace_path=workspace_path, verbose=0)

        assert result is not None
        assert result.num_predictions > 0

    def test_named_dict_syntax_duplication_branch(self, workspace_path, dataset):
        """Test named dict syntax duplication branch still works."""
        pipeline = [
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"branch": {
                "standard": [StandardScaler()],
                "minmax": [MinMaxScaler()],
            }},
            {"model": Ridge(alpha=1.0)},
        ]

        result = nirs4all.run(pipeline, dataset, workspace_path=workspace_path, verbose=0)

        assert result is not None
        assert result.num_predictions > 0


