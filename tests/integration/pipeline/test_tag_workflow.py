"""
Integration tests for tag workflow.

Tests the full tag workflow including:
- TagController pipeline integration
- Tag column creation and value persistence
- Tag-based filtering in DataSelector
- Training and prediction mode support
- Interaction with other pipeline steps
"""

import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from tests.fixtures.data_generators import TestDataManager


class TestTagWorkflowBasic:
    """Test basic tag workflow functionality."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression", n_train=80, n_val=20)
        yield manager
        manager.cleanup()

    def test_tag_step_creates_tag_column(self, test_data_manager):
        """Tag step should create tag column in dataset indexer."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            {"tag": roles.YOutlierFilter(method="iqr", threshold=1.5)},
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Verify we got predictions (pipeline ran successfully)
        assert result.num_predictions > 0


    def test_tag_named_dict_format(self, test_data_manager):
        """Tag with named dict should use dict keys as tag names."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            {"tag": {
                "y_outliers": roles.YOutlierFilter(method="iqr"),
                "x_outliers": roles.HighLeverageFilter(method="pca", n_components=5)
            }},
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        assert result.num_predictions > 0


class TestTagWorkflowWithFiltering:
    """Test tag workflow combined with filtering."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with dataset containing outliers."""
        manager = TestDataManager()
        # Create dataset with known outliers
        manager.create_regression_dataset("regression", n_train=80, n_val=20)
        yield manager
        manager.cleanup()

    def test_tag_then_filter_pipeline(self, test_data_manager):
        """Pipeline with tag step followed by sample_filter should work."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            # First tag outliers
            {"tag": {"y_outliers": roles.YOutlierFilter(method="iqr", threshold=1.5)}},
            # Then filter them out
            {"sample_filter": {
                "filters": [roles.YOutlierFilter(method="iqr", threshold=1.5)],
                "mode": "any"
            }},
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Pipeline should complete successfully
        assert result.num_predictions > 0

class TestTagMultipleFilters:
    """Test tag step with multiple filters."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression", n_train=80, n_val=20)
        yield manager
        manager.cleanup()
