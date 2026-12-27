"""
Integration tests for tag workflow.

Tests the full tag workflow including:
- TagController pipeline integration
- Names of the tags in the report of the model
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


def _tags(result):
    """The names of the tags of the final model. The steps of its report have them."""
    return {step["name"] for step in result.report()[0]["steps"] if ":filters." in step["operator"]}


class TestTagWorkflowBasic:
    """Test basic tag workflow functionality."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression", n_train=80, n_val=20)
        yield manager
        manager.cleanup()

    def test_tag_step_marks_rows_and_keeps_them(self, test_data_manager):
        """A tag has the name of its filter, and the model learns from the same rows as without it."""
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

        assert _tags(result) == {"y_outlier"}
        assert result.cv_best_score == nirs4all.run(pipeline[1:], dataset_config, verbose=0).cv_best_score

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

        assert _tags(result) == {"y_outliers", "x_outliers"}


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

        assert "y_outliers" in _tags(result)
        assert result.cv_best_score == nirs4all.run(pipeline[1:], dataset_config, verbose=0).cv_best_score

class TestTagMultipleFilters:
    """Test tag step with multiple filters."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression", n_train=80, n_val=20)
        yield manager
        manager.cleanup()
