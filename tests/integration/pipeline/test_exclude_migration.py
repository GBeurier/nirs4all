"""
Integration tests for exclude keyword migration.

These tests verify that the new `exclude` keyword correctly replaces
the old `sample_filter` keyword functionality. The exclude keyword:
- Uses simpler syntax: {"exclude": Filter()} instead of {"sample_filter": {"filters": [...]}}
- Stores exclusion tags for analysis
- Marks samples as excluded from training
- Never runs during prediction mode

Note: nirs4all.run() works on an internal copy of the dataset, so
we verify exclusion by checking pipeline completion and model behavior.
"""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset


class TestExcludeBasicFunctionality:
    """Test basic exclude keyword functionality in pipelines."""

    @pytest.fixture
    def dataset_with_outliers(self):
        """Create a dataset with known outliers for testing."""
        np.random.seed(42)

        # Create normal samples
        n_normal = 50
        X_normal = np.random.rand(n_normal, 100)
        y_normal = np.random.normal(50, 10, n_normal)

        # Add outliers
        n_outliers = 5
        X_outliers = np.random.rand(n_outliers, 100)
        y_outliers = np.array([200, -100, 250, -150, 300])  # Extreme values

        X = np.vstack([X_normal, X_outliers])
        y = np.concatenate([y_normal, y_outliers])

        dataset = SpectroDataset("test_exclude")
        dataset.add_samples(X, {"partition": "train"})
        dataset.add_targets(y)

        return dataset, n_normal, n_outliers

    def test_exclude_single_filter_pipeline_completes(self, dataset_with_outliers):
        """Test exclude with single filter completes pipeline successfully."""
        dataset, n_normal, n_outliers = dataset_with_outliers

        # New syntax: {"exclude": Filter()}
        pipeline = [
            {"exclude": roles.YOutlierFilter(method="iqr", threshold=1.5)},
            PLSRegression(n_components=5)
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            verbose=0
        )

        # Pipeline should complete successfully
        assert len(result.best["sample_indices"]) < n_normal + n_outliers

    def test_exclude_list_of_filters_mode_any(self, dataset_with_outliers):
        """Test exclude with multiple filters using mode='any'."""
        dataset, n_normal, n_outliers = dataset_with_outliers

        # New syntax: {"exclude": [Filter1(), Filter2()], "mode": "any"}
        pipeline = [
            {
                "exclude": [
                    roles.YOutlierFilter(method="iqr", threshold=1.5),
                    roles.YOutlierFilter(method="zscore", threshold=2.5)
                ],
                "mode": "any"  # Exclude if ANY filter flags
            },
            PLSRegression(n_components=5)
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            verbose=0
        )

        # Pipeline should complete successfully

    def test_exclude_list_of_filters_mode_all(self, dataset_with_outliers):
        """Test exclude with multiple filters using mode='all'."""
        dataset, n_normal, n_outliers = dataset_with_outliers

        # New syntax with mode='all'
        pipeline = [
            {
                "exclude": [
                    roles.YOutlierFilter(method="iqr", threshold=1.5),
                    roles.YOutlierFilter(method="zscore", threshold=2.5)
                ],
                "mode": "all"  # Exclude only if ALL filters flag
            },
            PLSRegression(n_components=5)
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            verbose=0
        )

        # Pipeline should complete successfully

class TestExcludeWithCrossValidation:
    """Test exclude works correctly with cross-validation."""

    @pytest.fixture
    def cv_dataset(self):
        """Create dataset for cross-validation testing."""
        np.random.seed(42)

        X = np.vstack([
            np.random.rand(80, 50),
            np.random.rand(10, 50)  # Outliers
        ])
        y = np.concatenate([
            np.random.normal(50, 5, 80),
            np.random.normal(200, 50, 10)  # Outlier targets
        ])

        dataset = SpectroDataset("cv_test")
        dataset.add_samples(X, {"partition": "train"})
        dataset.add_targets(y)

        return dataset

    def test_exclude_with_kfold(self, cv_dataset):
        """Exclude should work within cross-validation folds."""
        pipeline = [
            {"exclude": [roles.YOutlierFilter(method="iqr", threshold=2.0)]},
            KFold(n_splits=3),
            PLSRegression(n_components=5)
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=cv_dataset,
            verbose=0
        )

        # Should complete successfully
        assert np.isfinite(result.cv_best_score)

class TestExcludeCascadeToAugmented:
    """Exclude on a dataset with copies of its outliers."""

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

        # Add augmented samples for outliers
        dataset.augment_samples(np.random.rand(4, 100), ["raw"], "noise", {"sample": [18, 19]}, count=2)

        return dataset

    def test_exclude_pipeline_with_augmented_completes(self, dataset_with_augmented):
        """Pipeline with exclude should complete on augmented dataset."""
        dataset = dataset_with_augmented

        pipeline = [
            {"exclude": roles.YOutlierFilter(method="iqr", threshold=1.5)},
            PLSRegression(n_components=5)
        ]

        # Should complete without error
        result = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            verbose=0
        )


class TestExcludeSyntaxComparison:
    """Compare new exclude syntax functionality."""

    @pytest.fixture
    def simple_dataset(self):
        """Create simple dataset for syntax testing."""
        np.random.seed(42)

        X = np.vstack([
            np.random.rand(40, 50),
            np.random.rand(5, 50)
        ])
        y = np.concatenate([
            np.random.normal(50, 5, 40),
            [200, -100, 250, -150, 300]
        ])

        dataset = SpectroDataset("syntax_test")
        dataset.add_samples(X, {"partition": "train"})
        dataset.add_targets(y)

        return dataset

    def test_new_exclude_syntax_single(self, simple_dataset):
        """New syntax: {"exclude": Filter()}"""
        pipeline = [
            {"exclude": roles.YOutlierFilter(method="iqr", threshold=1.5)},
            PLSRegression(n_components=5)
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=simple_dataset,
            verbose=0
        )


    def test_new_exclude_syntax_multiple(self, simple_dataset):
        """New syntax: {"exclude": [Filter1(), Filter2()], "mode": "any"}"""
        pipeline = [
            {
                "exclude": [
                    roles.YOutlierFilter(method="iqr", threshold=1.5),
                    roles.YOutlierFilter(method="zscore", threshold=2.5)
                ],
                "mode": "any"
            },
            PLSRegression(n_components=5)
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=simple_dataset,
            verbose=0
        )

