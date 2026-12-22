"""
Complete integration test suite for nirs4all functionality.

This test suite validates the entire nirs4all pipeline based on the Q examples,
testing regression, classification, preprocessing, predictions, and multi-dataset scenarios.
"""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import RepeatedKFold, ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.predictions import Predictions
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.pipeline import PipelineConfigs
from nirs4all.visualization.predictions import PredictionAnalyzer
from nirs4all.workspace.store import WorkspaceStore
from tests._legacy_runner import PipelineRunner
from tests.fixtures.data_generators import TestDataManager


class TestNirs4allIntegration:
    """Comprehensive integration tests for nirs4all functionality."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with all datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression", n_train=40, n_val=12)
        manager.create_classification_dataset("classification", n_train=45, n_val=15)
        manager.create_multi_target_dataset("multi_target", n_train=36, n_val=12)
        manager.create_regression_dataset("regression_2", n_train=36, n_val=12)
        manager.create_regression_dataset("regression_3", n_train=36, n_val=12)
        yield manager
        manager.cleanup()

    def test_q1_style_regression_pipeline(self, test_data_manager):
        """Test Q1-style regression pipeline with feature augmentation."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Q1-style pipeline with preprocessing and multiple models
        list_of_preprocessors = [roles.Detrend, FirstDerivative, Gaussian, StandardNormalVariate]

        pipeline = [
            MinMaxScaler(),
            {"y_processing": MinMaxScaler()},
            {"feature_augmentation": {"_or_": list_of_preprocessors, "pick": 1, "count": 2}},
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": {"_or_": [PLSRegression(n_components=4), PLSRegression(n_components=7)]}},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_q1_regression")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Verify predictions were generated
        assert predictions.num_predictions > 0

        # Test top functionality
        top_models = predictions.top(
            n=2, rank_metric="rmse", score_scope="refit", partition="test", display_metrics=["rmse"],
        )
        assert top_models
        for row in top_models:
            residuals = np.asarray(row["y_pred"]).ravel() - np.asarray(row["y_true"]).ravel()
            assert row["rmse"] == pytest.approx(np.sqrt(np.mean(np.square(residuals))), abs=1e-8)
        assert len(top_models) <= 2

        # Verify metrics are reasonable for regression
        for pred in top_models:
            assert 'rmse' in pred
            # assert 'r2' in pred
            # assert 'mae' in pred
            assert np.isfinite(pred['rmse'])
            assert pred['rmse'] > 0  # RMSE should be positive

        # Test PredictionAnalyzer
        analyzer = PredictionAnalyzer(predictions)
        assert analyzer is not None

    def test_q2_style_multiple_models(self, test_data_manager):
        """Test Q2-style pipeline with multiple sklearn models."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            MinMaxScaler(feature_range=(0.1, 0.8)),
            roles.MSC(),
            ShuffleSplit(n_splits=1, random_state=42),
            {"y_processing": MinMaxScaler()},
            {"model": PLSRegression(6)},
            {"model": RandomForestRegressor(n_estimators=3, random_state=42)},
            {"model": ElasticNet(random_state=42)},
            {"model": GradientBoostingRegressor(n_estimators=3, random_state=42)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_q2_models")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Should have predictions from multiple models
        assert predictions.num_predictions >= 4

        # Test that different models produce different results
        all_preds = predictions.to_dicts()
        model_names = {pred['model_name'] for pred in all_preds}
        assert len(model_names) >= 4

    def test_preprocessing_transformations(self, test_data_manager):
        """Test various preprocessing transformations."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Test individual transformations
        transformations = [
            roles.Detrend(),
            FirstDerivative(),
            Gaussian(),
            StandardNormalVariate(),
            SavitzkyGolay(),
        ]

        for transform in transformations:
            pipeline = [
                transform,
                ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
                {"model": PLSRegression(n_components=3)},
            ]

            pipeline_config = PipelineConfigs(pipeline, f"test_{transform.__class__.__name__}")
            dataset_config = DatasetConfigs(dataset_folder)

            with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
                predictions = result.predictions

            assert predictions.num_predictions > 0, f"No predictions for {transform.__class__.__name__}"

            # Verify preprocessing was applied
            best_pred = predictions.get_best(ascending=True)
            assert 'preprocessings' in best_pred

    def test_q7_style_classification_from_regression(self, test_data_manager):
        """Test Q7-style classification by converting regression targets."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Convert regression to classification using RangeDiscretizer
        pipeline = [
            StandardScaler(),
            {"feature_augmentation": [Gaussian, StandardNormalVariate]},
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"y_processing": roles.RangeDiscretizer(edges=[15, 25, 35, 45])},  # Convert continuous to categories
            {"model": RandomForestClassifier(max_depth=5, random_state=42)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_q7_classification")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        assert predictions.num_predictions > 0

        # Verify classification metrics are used
        best_pred = predictions.get_best(ascending=False)  # Higher accuracy is better
        print(best_pred)
        # assert 'accuracy' in best_pred
        assert 0 <= best_pred['val_score'] <= 1  # Validation score should be between 0 and 1

    def test_native_classification_data(self, test_data_manager):
        """Test classification pipeline with native classification data."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            MinMaxScaler(),
            {"feature_augmentation": [roles.Detrend, Gaussian]},
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": RandomForestClassifier(max_depth=5, random_state=42)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_native_classification")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        assert predictions.num_predictions > 0

        # Verify classification metrics
        best_pred = predictions.get_best(ascending=False)
        assert 'val_score' in best_pred
        assert 0 <= best_pred['val_score'] <= 1  # Validation score should be between 0 and 1
        unique_pred_values = np.unique(best_pred['y_pred'])
        assert len(unique_pred_values) <= 10  # Should be a small number for classification

    def test_q3_style_multi_dataset(self, test_data_manager, tmp_path):
        """Test Q3-style pipeline with multiple datasets."""
        temp_dir = test_data_manager.get_temp_directory()
        dataset_paths = [
            str(temp_dir / "regression"),
            str(temp_dir / "regression_2"),
            str(temp_dir / "regression_3")
        ]

        pipeline = [
            MinMaxScaler(feature_range=(0.1, 0.8)),
            {"feature_augmentation": [
                roles.MSC(),
                Gaussian(),
            ]},
            ShuffleSplit(n_splits=1, random_state=42),
            {"y_processing": MinMaxScaler()},
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_q3_multi")
        dataset_config = DatasetConfigs(dataset_paths)

        project = tmp_path / "workspace"
        with nirs4all.run(
            pipeline_config, dataset_config, workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions
            datasets_predictions = result.per_dataset

        datasets = {data.name: data for data in dataset_config.get_datasets()}
        assert len(datasets_predictions) == 3
        assert set(datasets_predictions) == set(datasets)
        assert predictions.num_predictions > 0

        # The public batch summary is metadata. Read each dataset's own predictions and compare physical rows.
        with WorkspaceStore.open_readonly(project) as workspace:
            native_runs = set()
            for name, data in datasets.items():
                live = predictions.filter_predictions(dataset_name=name, partition="test", fold_id="final", load_arrays=True)
                assert live
                stored = {
                    row["prediction_id"]: row for row in workspace.iter_prediction_records(dataset_name=name)
                    if (row["partition"], row["fold_id"]) == ("test", "final")
                }
                assert set(stored) == {row["id"] for row in live}
                for row in live:
                    cold = stored[row["id"]]
                    native_runs.add(cold["native_run_id"])
                    indices = np.asarray(cold["sample_indices"])
                    np.testing.assert_array_equal(np.sort(indices), data.index_column("sample", {"partition": "test"}))
                    np.testing.assert_array_equal(cold["y_true"].ravel(), data.y({}).ravel()[indices])
                    assert cold["sample_ids"] == row["metadata"]["physical_sample_id"]
                    assert len(set(cold["sample_ids"])) == len(indices)
                    np.testing.assert_array_equal(cold["y_pred"], row["y_pred"])
                    assert np.isfinite(cold["y_pred"]).all()
            assert len(native_runs) == 3

    def test_y_processing_variations(self, test_data_manager):
        """Test different y-processing options."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        y_processors = [
            MinMaxScaler(),
            StandardScaler(),
        ]

        for y_proc in y_processors:
            pipeline = [
                MinMaxScaler(),
                ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
                {"y_processing": y_proc},
                {"model": PLSRegression(n_components=3)},
            ]

            pipeline_config = PipelineConfigs(pipeline, f"test_y_proc_{y_proc.__class__.__name__}")
            dataset_config = DatasetConfigs(dataset_folder)

            with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
                predictions = result.predictions

            assert predictions.num_predictions > 0

    def test_cross_validation_strategies(self, test_data_manager):
        """Test different cross-validation strategies."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        cv_strategies = [
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),
        ]

        for cv in cv_strategies:
            pipeline = [
                MinMaxScaler(),
                cv,
                {"model": PLSRegression(n_components=3)},
            ]

            pipeline_config = PipelineConfigs(pipeline, f"test_cv_{cv.__class__.__name__}")
            dataset_config = DatasetConfigs(dataset_folder)

            with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
                predictions = result.predictions

            assert predictions.num_predictions > 0
            data = dataset_config.get_dataset_at(0)
            x = data.x({"partition": "train"})
            y = data.y({"partition": "train"}).ravel()
            training_ids = np.asarray(data.index_column("sample", {"partition": "train"}))
            validation = predictions.filter_predictions(partition="val", load_arrays=True)
            for fold, (fit_positions, val_positions) in enumerate(cv.split(x, y)):
                row, = (entry for entry in validation if str(entry["fold_id"]) == str(fold))
                positions = np.asarray(row["sample_indices"])
                np.testing.assert_array_equal(np.sort(positions), np.sort(training_ids[val_positions]))
                assert len(set(row["metadata"]["physical_sample_id"])) == len(val_positions)
                oracle_positions = {key: i for i, key in enumerate(training_ids[val_positions])}
                held = [oracle_positions[key] for key in positions]
                scaler = MinMaxScaler().fit(x[fit_positions])
                oracle = PLSRegression(n_components=3).fit(scaler.transform(x[fit_positions]), y[fit_positions])
                np.testing.assert_array_equal(np.ravel(row["y_true"]), y[val_positions][held])
                np.testing.assert_allclose(
                    np.ravel(row["y_pred"]), np.ravel(oracle.predict(scaler.transform(x[val_positions])))[held],
                    rtol=0, atol=1e-8,
                )

    def test_chart_operations_compatibility(self, test_data_manager):
        """Test that chart operations don't break the pipeline."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            "chart_2d",
            MinMaxScaler(),
            "chart_3d",
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=3)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_charts")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Should work despite chart operations
        assert predictions.num_predictions > 0

    def test_minimal_pipeline_configurations(self, test_data_manager):
        """Test minimal working pipeline configurations."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Ultra minimal
        minimal_pipeline = [
            {"model": PLSRegression(n_components=3)},
        ]

        pipeline_config = PipelineConfigs(minimal_pipeline, "test_minimal")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        assert predictions.num_predictions > 0

    def test_complex_feature_augmentation(self, test_data_manager):
        """Test complex feature augmentation scenarios."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            MinMaxScaler(),
            {"feature_augmentation": {
                "_or_": [roles.Detrend, FirstDerivative, Gaussian, StandardNormalVariate],
                "pick": (1, 2),
                "count": 2
            }},
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_complex_augmentation")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Should have multiple predictions from different augmentations
        assert predictions.num_predictions >= 2

        # Verify different preprocessing combinations
        all_preds = predictions.to_dicts()
        preprocessing_sets = {str(pred['preprocessings']) for pred in all_preds}
        assert len(preprocessing_sets) > 1

    def test_predictions_analysis_functionality(self, test_data_manager):
        """Test prediction analysis and reporting functionality."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            MinMaxScaler(),
            {"feature_augmentation": {"_or_": [Gaussian, StandardNormalVariate], "pick": 1, "count": 2}},
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": {"_or_": [PLSRegression(n_components=5), RandomForestRegressor(n_estimators=3, random_state=42)]}},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_analysis")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Test Predictions functionality
        assert predictions.num_predictions > 0

        # Test top
        top_3 = predictions.top(n=3, rank_metric='rmse', display_metrics=['rmse', 'r2'])
        assert len(top_3) <= 6

        # Test get_best
        best = predictions.get_best(ascending=True)
        assert best is not None

        # Test string formatting
        for pred in top_3:
            short_str = Predictions.pred_short_string(pred, metrics=['rmse', 'r2'])
            assert isinstance(short_str, str)
            assert len(short_str) > 0

        # Test PredictionAnalyzer creation
        analyzer = PredictionAnalyzer(predictions)
        assert analyzer is not None

    @pytest.mark.sklearn
    def test_comprehensive_sklearn_models(self, test_data_manager):
        """Test comprehensive sklearn model coverage."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        sklearn_models = [
            PLSRegression(n_components=3),
            RandomForestRegressor(n_estimators=3, random_state=42),
            ElasticNet(alpha=0.5, random_state=42),
            GradientBoostingRegressor(n_estimators=3, random_state=42),
            SVR(kernel='linear', C=1.0),  # Use linear kernel for speed
        ]

        for model in sklearn_models:
            pipeline = [
                MinMaxScaler(),
                ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
                {"model": model},
            ]

            pipeline_config = PipelineConfigs(pipeline, f"test_{model.__class__.__name__}")
            dataset_config = DatasetConfigs(dataset_folder)

            with nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
                predictions = result.predictions

            assert predictions.num_predictions > 0, f"No predictions for {model.__class__.__name__}"

            # Verify model produces reasonable results
            best_pred = predictions.get_best(ascending=True)
            assert np.isfinite(best_pred['test_score']), f"Invalid RMSE for {model.__class__.__name__}"

    def test_error_handling_robustness(self, test_data_manager):
        """Test error handling and robustness."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Test with potentially problematic configurations
        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=3)},
            {"model": PLSRegression(n_components=5)},  # Multiple models should work
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_error_handling")
        dataset_config = DatasetConfigs(dataset_folder)

        runner = PipelineRunner(save_artifacts=False, save_charts=False, verbose=0, continue_on_error=True)
        predictions, _ = runner.run(pipeline_config, dataset_config)

        # Should handle multiple models gracefully
        assert predictions.num_predictions >= 1

    def test_data_shape_validation(self, test_data_manager):
        """Test that the synthetic data has expected properties."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Load the data directly to verify properties
        from nirs4all.data.loaders import load_csv

        X_df, _, _, _, _ = load_csv(str(Path(dataset_folder) / "Xcal.csv.gz"), delimiter=';', has_header=False)
        y_df, _, _, _, _ = load_csv(str(Path(dataset_folder) / "Ycal.csv.gz"), delimiter=';', has_header=False)

        # Verify shapes
        assert X_df.shape[0] == y_df.shape[0]  # Same number of samples
        assert X_df.shape[1] > 1  # Multiple features
        assert y_df.shape[1] == 1  # Single target

        # Verify data ranges are reasonable
        X_array = X_df.to_numpy()
        y_array = y_df.to_numpy()

        assert not np.isnan(X_array).any()  # No NaN values
        assert not np.isnan(y_array).any()  # No NaN values
        assert np.isfinite(X_array).all()   # All finite values
        assert np.isfinite(y_array).all()   # All finite values
