"""
Integration tests for prediction and model reuse (Q5 examples).

Tests model persistence, prediction with entry, and prediction with model ID.
Based on Q5_predict.py and Q5_predict_NN.py examples.
"""


import numpy as np
import pytest
from n4m import roles
from n4m.roles import Gaussian
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RepeatedKFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from tests.fixtures.data_generators import TestDataManager


class TestPredictionReuseIntegration:
    """Integration tests for prediction and model reuse functionality."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with regression datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression", n_train=40, n_val=12)
        manager.create_regression_dataset("regression_val", n_train=32, n_val=12)
        yield manager
        manager.cleanup()


    def test_prediction_consistency(self, test_data_manager):
        """Test that predictions are consistent when using same model."""
        train_folder = str(test_data_manager.get_temp_directory() / "regression")
        predict_folder = str(test_data_manager.get_temp_directory() / "regression_val")

        # Simple pipeline for consistency check
        pipeline = [
            MinMaxScaler(),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(train_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        best_prediction = result.best

        # Predict twice with same model
        prediction_dataset = DatasetConfigs(predict_folder)

        pred1 = nirs4all.predict(best_prediction, prediction_dataset).predicted
        pred2 = nirs4all.predict(best_prediction, prediction_dataset).predicted

        # Should be identical
        np.testing.assert_allclose(pred1, pred2, rtol=1e-10)

    @pytest.mark.xdist_group("gpu")
    @pytest.mark.tensorflow
    def test_tensorflow_model_reuse(self, test_data_manager):
        """Test Q5_predict_NN style: TensorFlow model persistence and reuse."""
        pytest.importorskip("tensorflow")
        from nirs4all.operators.models.tensorflow.nicon import nicon

        train_folder = str(test_data_manager.get_temp_directory() / "regression")
        predict_folder = str(test_data_manager.get_temp_directory() / "regression_val")

        # Build pipeline with TensorFlow model
        pipeline = [
            MinMaxScaler(),
            {"y_processing": MinMaxScaler()},
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {
                "model": nicon,
                "train_params": {
                    "epochs": 1,
                    "verbose": 0
                }
            }
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(train_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Get best TensorFlow model
        best_prediction = result.best

        # Predict with TensorFlow model
        prediction_dataset = DatasetConfigs(predict_folder)

        tf_predictions = nirs4all.predict(best_prediction, prediction_dataset).predicted

        # Verify TensorFlow predictions
        assert tf_predictions is not None
        assert len(tf_predictions) > 0
        assert np.isfinite(tf_predictions).all()

    def test_prediction_with_different_preprocessing(self, test_data_manager):
        """Test prediction with models having different preprocessing."""
        train_folder = str(test_data_manager.get_temp_directory() / "regression")
        predict_folder = str(test_data_manager.get_temp_directory() / "regression_val")

        # Pipeline with multiple preprocessing options
        pipeline = [
            MinMaxScaler(),
            {"feature_augmentation": [Gaussian(), roles.SNV()]},
            RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(train_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Test prediction with each preprocessing variant

        prediction_dataset = DatasetConfigs(predict_folder)

        for model in result.models.filter(refitted=True):
            pred_result = nirs4all.predict(model, prediction_dataset).predicted
            assert np.isfinite(pred_result).all()

    def test_prediction_with_multiple_models(self, test_data_manager):
        """Test prediction reuse with multiple trained models."""
        train_folder = str(test_data_manager.get_temp_directory() / "regression")
        predict_folder = str(test_data_manager.get_temp_directory() / "regression_val")

        pipeline = [
            MinMaxScaler(),
            {"y_processing": MinMaxScaler()},
            RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),
            {"model": PLSRegression(n_components=5), "name": "PLS_5"},
            {"model": GradientBoostingRegressor(n_estimators=5, random_state=42), "name": "GBR"},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(train_folder)

        result = nirs4all.run(pipeline_config, dataset_config, refit={"top_k": 2}, verbose=0)

        # Test prediction with each model type
        prediction_dataset = DatasetConfigs(predict_folder)

        assert {model.name for model in result.models} == {"PLS_5", "GBR"}
        for model in result.models:
            assert np.isfinite(nirs4all.predict(model, prediction_dataset).predicted).all()

    def test_prediction_error_handling_missing_model(self, test_data_manager):
        """Test error handling when model file is missing."""
        predict_folder = str(test_data_manager.get_temp_directory() / "regression_val")

        missing = test_data_manager.get_temp_directory() / "missing.n4a"
        with pytest.raises((FileNotFoundError, ValueError), match="missing.n4a"):
            nirs4all.predict(missing, DatasetConfigs(predict_folder))

    def test_prediction_with_fold_id(self, test_data_manager):
        """A run keeps its final model alone, and with ``keep_models="all"`` the model of each fold predicts too."""
        train_folder = str(test_data_manager.get_temp_directory() / "regression")
        predict_folder = str(test_data_manager.get_temp_directory() / "regression_val")

        pipeline = [
            MinMaxScaler(),
            RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(train_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        prediction_dataset = DatasetConfigs(predict_folder)
        with pytest.raises(ValueError, match="`fold0` needs the fitted models of the folds"):
            nirs4all.predict(result, prediction_dataset, predictor="fold0")

        kept = nirs4all.run(pipeline_config, dataset_config, keep_models="all", verbose=0)
        np.testing.assert_array_equal(nirs4all.predict(kept, prediction_dataset).predicted, nirs4all.predict(result, prediction_dataset).predicted)
        train = dataset_config.get_dataset_at(0)
        x, y = train.x({"partition": "train"}), train.y({"partition": "train"}).ravel()
        new = prediction_dataset.get_dataset_at(0).x({})
        of_folds = []
        for fold, (fit, _) in enumerate(pipeline[1].split(x)):
            model = make_pipeline(MinMaxScaler(), PLSRegression(n_components=5)).fit(x[fit], y[fit])
            of_folds.append(np.ravel(model.predict(new)))
            np.testing.assert_allclose(nirs4all.predict(kept, prediction_dataset, predictor=f"fold{fold}").predicted, of_folds[-1], rtol=1e-8)
        np.testing.assert_allclose(kept.best.predict(prediction_dataset, predictor="average").predicted, np.mean(of_folds, axis=0), rtol=1e-8)

    def test_prediction_with_new_data_format(self, test_data_manager):
        """Test prediction with different data formats."""
        train_folder = str(test_data_manager.get_temp_directory() / "regression")

        # Train model
        pipeline = [
            MinMaxScaler(),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(train_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        best_prediction = result.best

        # Create numpy array data for prediction with same number of features as training data
        np.random.seed(42)
        n_features = best_prediction['n_features']
        X_new = np.random.randn(20, n_features)  # 20 samples, same features as training

        # Predict with numpy arrays

        # For prediction, pass numpy array as a dict or tuple
        # Since we only have X_new, pass it as test_x
        pred_result = nirs4all.predict(best_prediction, {"test_x": X_new}).predicted
        assert pred_result is not None
        assert len(pred_result) == 20
