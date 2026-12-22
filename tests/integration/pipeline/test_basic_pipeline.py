"""
Integration tests for basic nirs4all pipeline functionality.

Tests basic sklearn models training based on Q1/Q2 examples using synthetic data.
"""


import matplotlib.pyplot as plt
import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import ShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.predictions import Predictions
from nirs4all.operators.transforms import StandardNormalVariate
from nirs4all.pipeline import PipelineConfigs
from nirs4all.visualization.predictions import PredictionAnalyzer
from tests.fixtures.data_generators import TestDataManager


def _assert_pls_refit(result, dataset_config, n_components, *, scale_x=False, scale_y=False):
    data = dataset_config.get_dataset_at(0)
    train_x, test_x = (data.x({"partition": part}) for part in ("train", "test"))
    train_y, test_y = (data.y({"partition": part}).ravel() for part in ("train", "test"))
    if scale_x:
        scaler = MinMaxScaler().fit(train_x)
        train_x, test_x = scaler.transform(train_x), scaler.transform(test_x)
    target = StandardScaler().fit(train_y[:, None]) if scale_y else None
    fit_y = train_y if target is None else target.transform(train_y[:, None]).ravel()
    expected = PLSRegression(n_components=n_components).fit(train_x, fit_y).predict(test_x).reshape(-1, 1)
    if target is not None:
        expected = target.inverse_transform(expected)
    final = result.final
    assert (final["partition"], final["fold_id"]) == ("test", "final")
    np.testing.assert_array_equal(final["sample_indices"], data.index_column("sample", {"partition": "test"}))
    assert len(set(final["metadata"]["physical_sample_id"])) == len(test_y)
    np.testing.assert_array_equal(np.asarray(final["y_true"]).ravel(), test_y)
    np.testing.assert_allclose(np.asarray(final["y_pred"]).ravel(), expected.ravel(), rtol=0, atol=1e-8)


class TestBasicPipelineIntegration:
    """Test basic pipeline functionality with sklearn models."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression")
        yield manager
        manager.cleanup()

    def test_simple_pls_pipeline(self, test_data_manager):
        """Test simple PLS regression pipeline (Q1 style)."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_simple_pls")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
            _assert_pls_refit(result, dataset_config, 5, scale_x=True)
            predictions, predictions_per_datasets = result.predictions, result.per_dataset

        # Verify we got predictions
        assert predictions.num_predictions > 0
        assert len(predictions_per_datasets) > 0

        # Verify metrics exist
        best_pred = predictions.get_best(ascending=True)  # Lower RMSE is better
        assert 'val_score' in best_pred
        assert 'test_score' in best_pred

        # Verify predictions are reasonable (not NaN/Inf)
        assert np.isfinite(best_pred['val_score'])
        assert np.isfinite(best_pred['test_score'])

    def test_multiple_models_pipeline(self, test_data_manager):
        """Test pipeline with multiple models (Q2 style)."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            MinMaxScaler(feature_range=(0.1, 0.8)),
            roles.MSC(),
            ShuffleSplit(n_splits=2, random_state=42),
            {"y_processing": MinMaxScaler()},
            {"model": PLSRegression(n_components=10)},
            {"model": PLSRegression(n_components=15)},
            {"model": RandomForestRegressor(n_estimators=10, random_state=42)},
            {"model": ElasticNet(random_state=42)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_multiple_models")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Should have predictions from multiple models
        assert predictions.num_predictions >= 4

        # Test top functionality
        top_3 = predictions.top(n=3, rank_metric='rmse', display_partition='val', display_metrics=['rmse'], score_scope='cv')
        assert len(top_3) == 3

        # Verify each model has different performance
        rmse_values = [pred['rmse'] for pred in top_3]
        assert all(value is not None and np.isfinite(value) for value in rmse_values)
        assert len(set(rmse_values)) > 1  # Should have different RMSE values

    def test_preprocessing_pipeline(self, test_data_manager):
        """Test pipeline with preprocessing transformations."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Test various preprocessing steps
        pipeline = [
            StandardScaler(),
            roles.Detrend(),
            Gaussian(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=8)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_preprocessing")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        assert predictions.num_predictions > 0

        # Verify preprocessing information is stored
        best_pred = predictions.get_best(ascending=True)
        assert 'preprocessings' in best_pred
        # Should contain some preprocessing steps
        assert len(best_pred['preprocessings']) > 0

    def test_feature_augmentation_basic(self, test_data_manager):
        """Test basic feature augmentation functionality."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        list_of_preprocessors = [
            roles.Detrend, FirstDerivative, Gaussian, StandardNormalVariate
        ]

        pipeline = [
            MinMaxScaler(),
            {"feature_augmentation": {
                "_or_": list_of_preprocessors,
                "pick": 1,
                "count": 3
            }},
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_feature_augmentation")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", random_state=42, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Should have multiple predictions from different augmentations
        assert predictions.num_predictions >= 3

        # Each prediction should have different preprocessing
        pd_predictions = predictions.to_pandas()
        n_unique_preprocessings = pd_predictions['preprocessings'].nunique()
        assert n_unique_preprocessings == 3

    def test_y_processing(self, test_data_manager):
        """Test y-axis preprocessing functionality."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"y_processing": StandardScaler()},
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_y_processing")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
            _assert_pls_refit(result, dataset_config, 5, scale_x=True, scale_y=True)
            predictions = result.predictions

        assert predictions.num_predictions > 0

        # Y-processing should be documented
        best_pred = predictions.get_best(ascending=True)
        # Check if y_processing information is available
        assert 'y_pred' in best_pred
        assert np.isfinite(best_pred['y_pred']).all()

    @pytest.mark.sklearn
    def test_various_sklearn_models(self, test_data_manager):
        """Test various sklearn models work with the pipeline."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        models_to_test = [
            PLSRegression(n_components=5),
            RandomForestRegressor(n_estimators=5, random_state=42),
            ElasticNet(alpha=1.0, random_state=42),
            GradientBoostingRegressor(n_estimators=5, random_state=42),
            # Note: SVR and MLPRegressor can be slow, so using minimal configs
            SVR(kernel='linear', C=1.0),
            MLPRegressor(hidden_layer_sizes=(10,), max_iter=100, random_state=42),
        ]

        for model in models_to_test:
            pipeline = [
                MinMaxScaler(),
                ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
                {"model": model},
            ]

            pipeline_config = PipelineConfigs(pipeline, f"test_{model.__class__.__name__}")
            dataset_config = DatasetConfigs(dataset_folder)

            with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
                predictions = result.predictions

            assert predictions.num_predictions > 0, f"No predictions for {model.__class__.__name__}"

            # Check that prediction is reasonable
            best_pred = predictions.get_best(ascending=True)
            assert np.isfinite(best_pred['val_score']), f"Invalid RMSE for {model.__class__.__name__}"

    def test_prediction_analyzer_basic(self, test_data_manager):
        """Test basic functionality of PredictionAnalyzer."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
            {"model": PLSRegression(n_components=10)},
            {"model": RandomForestRegressor(n_estimators=5, random_state=42)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_analyzer")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Test PredictionAnalyzer creation
        analyzer = PredictionAnalyzer(predictions)
        assert analyzer is not None

        # Test top functionality
        top_models = predictions.top(n=2, rank_metric='rmse')
        assert len(top_models) == 2

        # Test prediction string formatting
        for pred in top_models:
            short_str = Predictions.pred_short_string(pred, metrics=['rmse'])
            assert isinstance(short_str, str)
            assert len(short_str) > 0

    def test_error_handling_invalid_model(self, test_data_manager):
        """Test that invalid models are handled gracefully."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # This should handle the case where a model configuration is invalid
        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": "invalid_model_string"},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_invalid_model")
        dataset_config = DatasetConfigs(dataset_folder)

        with pytest.raises(ValueError, match="invalid_model_string"):
            nirs4all.run(pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0)

    def test_minimal_pipeline(self, test_data_manager):
        """Test minimal working pipeline."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Absolute minimal pipeline
        pipeline = [
            {"model": PLSRegression(n_components=3)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_minimal")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
            _assert_pls_refit(result, dataset_config, 3)
            predictions = result.predictions

        assert predictions.num_predictions > 0

    def test_chart_operations(self, test_data_manager):
        """Test chart operations in pipeline (should not break execution)."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            "chart_2d",  # These might create charts or be ignored in headless mode
            MinMaxScaler(),
            "chart_3d",
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_charts")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions

        # Should still work despite chart operations
        assert predictions.num_predictions > 0

    def test_chart_operations_do_not_save_outputs_when_disabled(self, test_data_manager, tmp_path):
        """Chart outputs should not be persisted when save_charts is False."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            "chart_2d",
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_charts_no_output_files")
        dataset_config = DatasetConfigs(dataset_folder)

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", workspace_path=tmp_path,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        assert predictions.num_predictions > 0
        outputs_dir = tmp_path / "outputs"
        png_files = list(outputs_dir.glob("*.png")) if outputs_dir.exists() else []
        assert png_files == []

    def test_chart_operations_defer_display_when_visible(self, test_data_manager, tmp_path, monkeypatch):
        """Plots stay registered for later display without calling plt.show() in controllers."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")

        pipeline = [
            "chart_2d",
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_charts_deferred_display")
        dataset_config = DatasetConfigs(dataset_folder)

        existing = set(plt.get_fignums())
        shows = []

        def observe_show(*, block):
            figures = set(plt.get_fignums()) - existing
            assert figures
            assert any(line.get_xydata().size for number in figures for axis in plt.figure(number).axes for line in axis.lines)
            shows.append(block)

        monkeypatch.setattr(plt, "show", observe_show)
        try:
            with nirs4all.run(
                pipeline_config, dataset_config, engine="dag-ml", workspace_path=tmp_path,
                save_artifacts=False, save_charts=False, verbose=0, plots_visible=True,
            ) as result:
                assert result.predictions.num_predictions > 0
            assert shows == [False]
            assert not list(tmp_path.rglob("*.png"))
        finally:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)
