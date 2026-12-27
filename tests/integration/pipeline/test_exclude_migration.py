"""
Integration tests for exclude keyword migration.

These tests verify that the new `exclude` keyword correctly replaces
the old `sample_filter` keyword functionality. The exclude keyword:
- Uses simpler syntax: {"exclude": Filter()} instead of {"sample_filter": {"filters": [...]}}
- Stores exclusion tags for analysis
- Marks samples as excluded from training
- Never runs during prediction mode

The rows that a filter keeps are computed here with NumPy, and the model on them with scikit-learn.
"""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset


def _within_iqr(y, threshold):
    low, high = np.quantile(y, [0.25, 0.75])
    return (y >= low - threshold * (high - low)) & (y <= high + threshold * (high - low))


def _within_deviations(y, threshold):
    return np.abs(y - y.mean()) <= threshold * y.std()


def _xy(dataset):
    selector = {"partition": "train"}
    return dataset.x(selector, layout="2d", include_augmented=False), np.ravel(dataset.y(selector, include_augmented=False))


def _assert_fitted_on(result, dataset, kept):
    x, y = _xy(dataset)
    rows = np.asarray(result.final["sample_indices"])
    assert set(rows) == set(np.flatnonzero(kept))
    expected = PLSRegression(n_components=5).fit(x[kept], y[kept]).predict(x[rows])
    np.testing.assert_allclose(np.ravel(result.final["y_pred"]), np.ravel(expected), rtol=1e-9)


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

        kept = _within_iqr(_xy(dataset)[1], 1.5)
        assert not kept[n_normal:].any()
        _assert_fitted_on(result, dataset, kept)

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

        y = _xy(dataset)[1]
        first, second = _within_iqr(y, 1.5), _within_deviations(y, 2.5)
        assert (first != second).any()
        _assert_fitted_on(result, dataset, first & second)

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

        y = _xy(dataset)[1]
        first, second = _within_iqr(y, 1.5), _within_deviations(y, 2.5)
        assert (first != second).any()
        _assert_fitted_on(result, dataset, first | second)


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

        x, y = _xy(cv_dataset)
        for fold, (train, validation) in enumerate(KFold(n_splits=3).split(x)):
            kept = train[_within_iqr(y[train], 2.0)]
            (row,) = result.filter(partition="val", fold_id=f"fold{fold}")
            assert list(row["sample_indices"]) == list(validation)
            expected = PLSRegression(n_components=5).fit(x[kept], y[kept]).predict(x[validation])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), np.ravel(expected), rtol=1e-9)
        _assert_fitted_on(result, cv_dataset, _within_iqr(y, 2.0))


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
        # The noise copies of the outliers leave with them.
        _assert_fitted_on(result, dataset, np.arange(20) < 18)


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
        _assert_fitted_on(result, simple_dataset, _within_iqr(_xy(simple_dataset)[1], 1.5))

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
        y = _xy(simple_dataset)[1]
        _assert_fitted_on(result, simple_dataset, _within_iqr(y, 1.5) & _within_deviations(y, 2.5))
