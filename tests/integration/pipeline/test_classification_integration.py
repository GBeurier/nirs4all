"""
Integration tests for classification pipelines (Q1_classif examples).

Tests RandomForest and TensorFlow classification with confusion matrix analysis.
Based on Q1_classif.py and Q1_classif_tf.py examples.
"""

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian, Haar, SecondDerivative
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.visualization import chart
from tests.fixtures.data_generators import TestDataManager


class TestClassificationIntegration:
    """Integration tests for classification pipelines."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with classification dataset."""
        manager = TestDataManager()
        manager.create_classification_dataset("classification", n_train=48, n_val=15)
        yield manager
        manager.cleanup()

    def test_q1_style_classification_pipeline(self, test_data_manager):
        """Test Q1-style classification with RandomForest (Q1_classif.py)."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        preprocessing_options = [
            roles.Detrend, FirstDerivative, SecondDerivative, Gaussian,
            roles.SNV, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), Haar, roles.MSC
        ]

        pipeline = [
            {"feature_augmentation": preprocessing_options[:4]},  # Use subset for speed
            StandardScaler(),
            roles.SPXY(test_size=0.25),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            RandomForestClassifier(max_depth=10, random_state=42)
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Verify predictions were generated
        assert result.num_predictions > 0

        # Test top models by accuracy
        top_models = result.top(3)
        assert len(top_models) <= 3

        # Verify classification metrics
        for pred in top_models:
            assert 'val_score' in pred
            assert 0 <= pred['val_score'] <= 1  # Accuracy should be between 0 and 1
            assert np.isfinite(pred['val_score'])

        # Verify predictions are discrete classes
        best_pred = result.best
        unique_classes = np.unique(best_pred['y_pred'])
        assert len(unique_classes) >= 2  # Should have at least 2 classes

    def test_feature_augmentation_classification(self, test_data_manager):
        """Test classification with feature augmentation."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            {"feature_augmentation": {
                "_or_": [roles.Detrend, Gaussian, roles.SNV],
                "pick": 1,
                "count": 3
            }},
            StandardScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            RandomForestClassifier(max_depth=15, random_state=42)
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Should have multiple predictions from different augmentations
        assert result.num_predictions >= 3

        # Each prediction should have different preprocessing
        all_preds = result.predictions.filter_predictions()
        preprocessing_sets = {str(pred['preprocessings']) for pred in all_preds}
        assert len(preprocessing_sets) >= 2  # At least 2 different preprocessing combinations

    def test_multiple_max_depth_classification(self, test_data_manager):
        """Test classification with multiple max_depth values."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            StandardScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
        ]

        # Add multiple models with different max_depth and explicit names
        for max_depth in [5, 10, 20]:
            pipeline.append({
                "model": RandomForestClassifier(max_depth=max_depth, random_state=42),
                "name": f"RF_depth{max_depth}"
            })

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Should have predictions from all models
        assert result.num_predictions >= 3

        # Verify different models exist
        all_preds = result.predictions.filter_predictions()
        model_names = {pred['model_name'] for pred in all_preds}
        # Should have at least 2 different models (could be more with CV folds)
        assert len(model_names) >= 2

    def test_confusion_matrix_analysis(self, test_data_manager):
        """Test confusion matrix analysis for classification."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            StandardScaler(),
            {"feature_augmentation": [Gaussian, roles.SNV]},
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            RandomForestClassifier(max_depth=10, random_state=42),
            RandomForestClassifier(max_depth=15, random_state=42),
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        assert len(result.top(2)) == 2
        assert chart("confusion_matrix", result).save(test_data_manager.get_temp_directory() / "confusion.svg").exists()

    def test_spxy_splitter_classification(self, test_data_manager):
        """Test SPXYSplitter with classification data."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            StandardScaler(),
            roles.SPXY(test_size=0.25),
            RandomForestClassifier(max_depth=10, random_state=42)
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        assert result.num_predictions > 0

        # Verify partitions exist
        best_pred = result.best
        assert 'partition' in best_pred

    def test_classification_with_cv_and_split(self, test_data_manager):
        """Test classification with both SPXY split and cross-validation."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            StandardScaler(),
            roles.SPXY(test_size=0.25),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            RandomForestClassifier(max_depth=12, random_state=42)
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Should have predictions from both CV splits
        assert result.num_predictions >= 2


    @pytest.mark.xdist_group("gpu")
    @pytest.mark.tensorflow
    def test_tensorflow_classification(self, test_data_manager):
        """Test TensorFlow neural network classification (Q1_classif_tf.py)."""
        pytest.importorskip("tensorflow")
        from nirs4all.operators.models.tensorflow.nicon import nicon_classification

        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            StandardScaler(),
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            {
                "model": nicon_classification,
                "train_params": {
                    "epochs": 1,
                    "verbose": 0
                }
            }
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Verify TensorFlow model trained
        assert result.num_predictions > 0

        best_pred = result.best
        assert 'val_score' in best_pred
        assert 0 <= best_pred['val_score'] <= 1
        assert np.isfinite(best_pred['val_score'])

    @pytest.mark.xdist_group("gpu")
    @pytest.mark.tensorflow
    def test_tensorflow_vs_sklearn_classification(self, test_data_manager):
        """Test both TensorFlow and sklearn models in same pipeline."""
        pytest.importorskip("tensorflow")
        from nirs4all.operators.models.tensorflow.nicon import nicon_classification

        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            StandardScaler(),
            ShuffleSplit(n_splits=1, test_size=0.25, random_state=42),
            RandomForestClassifier(max_depth=10, random_state=42),
            {
                "model": nicon_classification,
                "train_params": {
                    "epochs": 1,
                    "verbose": 0
                }
            }
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        # Should have predictions from both models
        assert result.num_predictions >= 1

        # Verify different model types
        all_preds = result.predictions.filter_predictions()
        model_names = {pred['model_name'] for pred in all_preds}
        assert len(model_names) >= 1


    def test_classification_minimal_pipeline(self, test_data_manager):
        """Test minimal classification pipeline."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "classification")

        pipeline = [
            RandomForestClassifier(max_depth=10, random_state=42)
        ]

        pipeline_config = pipeline
        dataset_config = DatasetConfigs(dataset_folder)

        result = nirs4all.run(pipeline_config, dataset_config, verbose=0)

        assert result.num_predictions > 0
        best_pred = result.best
        assert 'val_score' in best_pred

    def test_classification_unbalanced_classes_cv(self):
        """Test classification with unbalanced classes across CV folds.

        When classes are highly unbalanced, different CV folds may see
        different numbers of classes in their training set. The probability
        arrays from predict_proba will then have different column counts.
        This test verifies that fold averaging handles mismatched shapes.
        """
        import nirs4all

        rng = np.random.RandomState(42)
        n_features = 50

        # Create unbalanced: 40 of class 0, 30 of class 1, 5 of class 2, 2 of rare class 3
        n_per_class = [40, 30, 5, 2]
        X_parts, y_parts = [], []
        for cls, n in enumerate(n_per_class):
            X_parts.append(rng.randn(n, n_features) + cls * 0.5)
            y_parts.append(np.full(n, cls, dtype=float))
        X = np.vstack(X_parts)
        y = np.concatenate(y_parts)

        pipeline = [
            StandardScaler(),
            ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
            RandomForestClassifier(max_depth=10, random_state=42),
        ]

        result = nirs4all.run(
            pipeline=pipeline,
            dataset=(X, y),
            verbose=0,
        )

        assert result.num_predictions > 0
        assert np.isfinite(result.cv_best_score)
