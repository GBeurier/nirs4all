"""
Integration tests for SpectraTransformerMixin operators in pipelines.

Tests end-to-end pipeline execution with wavelength-aware transformers.
"""


import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset
from nirs4all.operators.base import SpectraTransformerMixin
from tests.fixtures.data_generators import TestDataManager


def _assert_refit_rows(result, data):
    if isinstance(data, DatasetConfigs):
        data = data.get_dataset_at(0)
    final = result.final
    indices = np.asarray(final["sample_indices"])
    assert (final["partition"], final["fold_id"]) == ("test", "final")
    np.testing.assert_array_equal(np.sort(indices), data.index_column("sample", {"partition": "test"}))
    assert len(set(final["sample_ids"])) == len(indices)
    np.testing.assert_array_equal(np.asarray(final["y_true"]).ravel(), data.y({}).ravel()[indices])
    assert np.isfinite(final["y_pred"]).all()
    return final, indices


class WavelengthRecordingTransformer(SpectraTransformerMixin):
    """Test transformer that records the wavelengths it receives.

    Used to verify that wavelengths are correctly passed through the pipeline.
    """

    _requires_wavelengths = True
    _fit_wavelengths_record = None
    _transform_wavelengths_record = None

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def fit(self, X, y=None, **fit_params):
        WavelengthRecordingTransformer._fit_wavelengths_record = fit_params.get('wavelengths')
        return self

    def _transform_impl(self, X, wavelengths):
        WavelengthRecordingTransformer._transform_wavelengths_record = wavelengths
        return X * self.scale

    @classmethod
    def reset_records(cls):
        """Reset the recorded wavelengths."""
        cls._fit_wavelengths_record = None
        cls._transform_wavelengths_record = None

    @classmethod
    def get_fit_wavelengths(cls) -> np.ndarray | None:
        """Get the wavelengths that were passed to fit."""
        return cls._fit_wavelengths_record

    @classmethod
    def get_transform_wavelengths(cls) -> np.ndarray | None:
        """Get the wavelengths that were passed to transform."""
        return cls._transform_wavelengths_record

class WavelengthDependentScaler(SpectraTransformerMixin):
    """Transformer that applies wavelength-dependent scaling.

    Demonstrates a realistic use case where the transformation
    depends on the wavelength values.
    """

    _requires_wavelengths = True

    def __init__(self, target_wavelength: float = 1500.0, boost_factor: float = 1.5):
        self.target_wavelength = target_wavelength
        self.boost_factor = boost_factor

    def _transform_impl(self, X, wavelengths):
        """Boost signal intensity near the target wavelength."""
        X_out = X.copy()

        # Find wavelengths within 100nm of target
        distance = np.abs(wavelengths - self.target_wavelength)
        weight = np.exp(-distance / 100.0)

        # Apply wavelength-dependent scaling
        X_out = X_out * (1.0 + (self.boost_factor - 1.0) * weight)

        return X_out

class OptionalWavelengthTransformer(SpectraTransformerMixin):
    """Transformer that can work with or without wavelengths."""

    _requires_wavelengths = False

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.wavelengths_used = None

    def _transform_impl(self, X, wavelengths):
        self.wavelengths_used = wavelengths
        return X * self.scale

class TestSpectraTransformerPipeline:
    """Integration tests for SpectraTransformerMixin in pipelines."""

    @pytest.fixture
    def measured_spectra(self):
        x = np.random.default_rng(42).normal(size=(30, 12)).astype(np.float32)
        axis = [970, 1040, 1120, 1220, 1310, 1420, 1500, 1580, 1670, 1750, 1860, 1900]
        data = SpectroDataset("measured")
        data.set_task_type("regression")
        data.add_samples(x[:24], indexes={"partition": "train"}, headers=list(map(str, axis)), header_unit="nm")
        data.add_samples(x[24:], indexes={"partition": "test"})
        data.add_targets(x[:, 0] + x[:, 1] ** 2)
        return data

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression")
        yield manager
        manager.cleanup()

    @pytest.fixture
    def dataset_config(self, test_data_manager):
        """Declare the generated integer column labels as places, not wavelengths."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")
        return DatasetConfigs({
            "folder": dataset_folder,
            "global_params": {"header_unit": "index"},
        })

    @pytest.fixture(autouse=True)
    def reset_recording_transformer(self):
        """Reset the recording transformer before each test."""
        WavelengthRecordingTransformer.reset_records()
        yield

    def test_feature_indices_are_not_wavelengths(self, dataset_config):
        """A strict wavelength callback needs a physical axis before fitting."""
        pipeline = [
            WavelengthRecordingTransformer(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]
        with pytest.raises(ValueError, match="requires wavelengths"):
            nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0)
        assert WavelengthRecordingTransformer.get_fit_wavelengths() is None
        assert WavelengthRecordingTransformer.get_transform_wavelengths() is None

    def test_the_error_names_the_source_without_wavelengths(self):
        """The first source has its wavelengths, and the second one has positions."""
        data = SpectroDataset("two")
        x = np.random.default_rng(1).normal(size=(12, 4))
        data.add_samples([x, x + 1], {"partition": ["train"] * 12}, headers=[["1000", "1010", "1020", "1030"], ["0", "1", "2", "3"]], header_unit=["nm", "index"])
        data.add_targets(x[:, 0])
        with pytest.raises(ValueError, match="WavelengthRecordingTransformer.*__source_1.*requires wavelengths"):
            nirs4all.run([WavelengthRecordingTransformer(), ShuffleSplit(n_splits=2, random_state=1), {"model": PLSRegression(2)}], data, save_artifacts=False, save_charts=False, verbose=0)

    def test_spectra_transformer_in_simple_pipeline(self, measured_spectra):
        """Test that SpectraTransformerMixin receives wavelengths in a simple pipeline."""
        dataset = measured_spectra

        # Get expected wavelengths from dataset
        n_features = dataset.x({"partition": "all"}).shape[-1]

        pipeline = [
            WavelengthRecordingTransformer(scale=1.0),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset)

        # Verify wavelengths were passed to transform (controller extracts from dataset)
        transform_wavelengths = WavelengthRecordingTransformer.get_transform_wavelengths()
        assert transform_wavelengths is not None
        assert len(transform_wavelengths) == n_features
        np.testing.assert_allclose(transform_wavelengths, dataset.float_headers(), atol=2e-12, rtol=0)

        # Verify wavelengths were passed to fit
        fit_wavelengths = WavelengthRecordingTransformer.get_fit_wavelengths()
        assert fit_wavelengths is not None
        assert len(fit_wavelengths) == n_features

        # Verify both are the same wavelengths
        np.testing.assert_array_equal(transform_wavelengths, fit_wavelengths)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_spectra_transformer_with_standard_transformer(self, measured_spectra):
        """Test SpectraTransformerMixin mixed with standard sklearn transformers."""
        dataset = measured_spectra

        # Get expected wavelengths from dataset
        n_features = dataset.x({"partition": "all"}).shape[-1]

        pipeline = [
            StandardScaler(),  # Standard transformer (no wavelengths)
            WavelengthRecordingTransformer(scale=1.0),  # Spectra transformer (with wavelengths)
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset)

        # Verify spectra transformer received wavelengths
        transform_wavelengths = WavelengthRecordingTransformer.get_transform_wavelengths()
        assert transform_wavelengths is not None
        assert len(transform_wavelengths) == n_features
        np.testing.assert_allclose(transform_wavelengths, dataset.float_headers(), atol=2e-12, rtol=0)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_wavelength_dependent_transformation(self, tmp_path):
        """Apply a unit-sensitive transform and independently check the final held-out predictions."""
        x = np.random.default_rng(42).normal(size=(30, 12)).astype(np.float32)
        y = (x[:, 0] + x[:, 1] ** 2).astype(np.float32)
        wavelengths = np.array([970, 1040, 1120, 1220, 1310, 1420, 1500, 1580, 1670, 1750, 1860, 1900])
        train, held = np.arange(24), np.array([28, 24, 29, 25, 27, 26])
        ids = [f"scan.{i:02d}" for i in np.r_[train, held]]
        data = SpectroDataset("physical-axis")
        data.set_task_type("regression")
        data.add_samples(x[train], indexes={"partition": "train"}, headers=wavelengths.astype(str).tolist(), header_unit="nm")
        data.add_samples(x[held], indexes={"partition": "test"})
        data.add_targets(y[np.r_[train, held]])
        data.add_metadata(pd.DataFrame({"observation": ids}))
        data.set_identity_columns(observation_id="observation")
        pipeline = [
            WavelengthDependentScaler(target_wavelength=1500.0, boost_factor=1.5),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5, scale=False)},
        ]
        # Independent arithmetic for this test-only transform, using declared nm and untouched training targets.
        scaled = x * (1.0 + 0.5 * np.exp(-np.abs(wavelengths - 1500.0) / 100.0))
        oracle = PLSRegression(n_components=5, scale=False).fit(scaled[train], y[train]).predict(scaled[held])
        without_axis_weight = PLSRegression(n_components=5, scale=False).fit(x[train], y[train]).predict(x[held])
        assert np.max(np.abs(oracle - without_axis_weight)) > 1e-2
        with nirs4all.run(pipeline, data, save_artifacts=False, save_charts=False, verbose=0) as result:
            assert result.predictions.num_predictions > 0
            final, indices = _assert_refit_rows(result, data)
            archive = result.export(tmp_path / "model.n4a")
        # A matrix without names of bands gets the wavelengths of the training.
        np.testing.assert_allclose(nirs4all.predict(archive, x[held]).y_pred.ravel(), oracle.ravel(), atol=1e-8, rtol=0)
        assert final["sample_ids"] == [ids[i] for i in indices]
        np.testing.assert_allclose(np.asarray(final["y_pred"]).ravel(), oracle[indices - 24], atol=1e-8, rtol=0)


    def test_optional_wavelength_transformer(self, dataset_config):
        """Test that transformers with optional wavelengths work without wavelengths."""
        pipeline = [
            OptionalWavelengthTransformer(scale=2.0),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_multiple_spectra_transformers_in_pipeline(self, measured_spectra):
        """Test multiple SpectraTransformerMixin operators in sequence."""
        dataset = measured_spectra

        # Get expected wavelengths from dataset
        n_features = dataset.x({"partition": "all"}).shape[-1]

        pipeline = [
            WavelengthDependentScaler(target_wavelength=1100.0, boost_factor=1.2),
            WavelengthDependentScaler(target_wavelength=1500.0, boost_factor=1.3),
            WavelengthRecordingTransformer(scale=1.0),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset)

        # Verify the last spectra transformer received wavelengths
        transform_wavelengths = WavelengthRecordingTransformer.get_transform_wavelengths()
        assert transform_wavelengths is not None
        assert len(transform_wavelengths) == n_features
        np.testing.assert_allclose(transform_wavelengths, dataset.float_headers(), atol=2e-12, rtol=0)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

class TestSpectraTransformerBackwardCompatibility:
    """Tests ensuring backward compatibility with existing pipelines."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression")
        yield manager
        manager.cleanup()

    def test_existing_sklearn_transformers_unchanged(self, test_data_manager):
        """Test that existing sklearn transformers work without changes."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")
        dataset_config = DatasetConfigs(dataset_folder)

        pipeline = [
            StandardScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_nirs4all_existing_transforms_unchanged(self, test_data_manager):
        """Test that existing nirs4all transforms work without changes."""

        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")
        dataset_config = DatasetConfigs(dataset_folder)

        pipeline = [
            roles.SNV(),
            roles.SavitzkyGolay(window_length=11, polyorder=2, mode="interp"),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

class TestEnvironmentalAugmentersPipeline:
    """Integration tests for environmental/scattering augmenters in pipelines."""

    @pytest.fixture
    def test_data_manager(self):
        """Create test data manager with datasets."""
        manager = TestDataManager()
        manager.create_regression_dataset("regression", n_train=24, n_val=8)
        yield manager
        manager.cleanup()

    @pytest.fixture
    def dataset_config(self, test_data_manager):
        """Create dataset config with header_unit set to index for stable wavelengths."""
        dataset_folder = str(test_data_manager.get_temp_directory() / "regression")
        return DatasetConfigs({
            "folder": dataset_folder,
            "global_params": {"header_unit": "nm"}
        })

    def test_temperature_augmenter_in_pipeline(self, dataset_config):
        """Test roles.Temperature in a complete pipeline."""

        pipeline = [
            {"sample_augmentation": {"transformers": [roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=42)], "count": 1}},
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_moisture_augmenter_in_pipeline(self, dataset_config):
        """Test roles.Moisture in a complete pipeline."""

        pipeline = [
            {"sample_augmentation": {"transformers": [roles.Moisture(use_aw_range=True, aw_low=-0.2, aw_high=0.2, seed=42)], "count": 1}},
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_particle_size_augmenter_in_pipeline(self, dataset_config):
        """Test roles.ParticleSize in a complete pipeline."""

        pipeline = [
            {"sample_augmentation": {"transformers": [roles.ParticleSize(use_size_range=True, size_range_low_um=20, size_range_high_um=100, seed=42)], "count": 1}},
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_emsc_distortion_augmenter_in_pipeline(self, dataset_config):
        """Test roles.EMSCDistort in a complete pipeline."""

        pipeline = [
            {"sample_augmentation": {"transformers": [roles.EMSCDistort(polynomial_order=2, seed=42)], "count": 1}},
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_combined_environmental_augmenters(self, dataset_config):
        """Test multiple environmental augmenters in sequence."""

        pipeline = [
            {"sample_augmentation": {"transformers": [roles.Temperature(temperature_delta=5.0, seed=42)], "count": 1}},
            {"sample_augmentation": {"transformers": [roles.Moisture(water_activity_delta=0.1, seed=43)], "count": 1}},
            {"sample_augmentation": {"transformers": [roles.ParticleSize(mean_size_um=40.0, seed=44)], "count": 1}},
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_environmental_augmenters_with_preprocessing(self, dataset_config):
        """Test environmental augmenters combined with standard preprocessing."""

        pipeline = [
            # Apply environmental augmentation first
            {"sample_augmentation": {"transformers": [roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=42)], "count": 1}},
            {"sample_augmentation": {"transformers": [roles.EMSCDistort(mult_low=0.9, mult_high=1.1, seed=43)], "count": 1}},
            # Then preprocessing
            roles.SNV(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0

    def test_environmental_augmenters_with_standard_scaler(self, dataset_config):
        """Test environmental augmenters with sklearn StandardScaler."""

        pipeline = [
            StandardScaler(),  # Standard sklearn transformer
            {"sample_augmentation": {"transformers": [roles.ParticleSize(mean_size_um=50.0, seed=42)], "count": 1}},  # Spectra transformer
            StandardScaler(),  # Another standard transformer
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        with nirs4all.run(pipeline, dataset_config, save_artifacts=False, save_charts=False, verbose=0) as result:
            predictions = result.predictions
            _assert_refit_rows(result, dataset_config)

        # Verify pipeline ran successfully
        assert predictions.num_predictions > 0
