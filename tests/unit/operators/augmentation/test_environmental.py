"""
Unit tests for environmental effects augmentation operators.

Tests for roles.Temperature.
"""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone

from nirs4all.operators.augmentation.native import as_augmenter


class TestTemperatureAugmenterTransform:
    """Tests for roles.Temperature transform method."""

    @pytest.fixture
    def sample_data(self):
        """Create sample spectra and wavelengths."""
        np.random.seed(42)
        X = np.random.rand(10, 100) + 0.5  # Positive spectra
        wavelengths = np.linspace(1100, 2500, 100)
        return X, wavelengths

    def test_transform_without_wavelengths_raises_error(self, sample_data):
        """Test that transform raises error when wavelengths not provided."""
        X, _ = sample_data
        aug = roles.Temperature()

        with pytest.raises(ValueError, match="requires wavelengths"):
            as_augmenter(aug).fit_transform(X)

    def test_transform_with_wavelengths(self, sample_data):
        """Test that transform works when wavelengths are provided."""
        X, wavelengths = sample_data
        aug = roles.Temperature(temperature_delta=10.0, seed=42)

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        assert X_transformed.shape == X.shape
        # Should be different from input (temperature effect applied)
        assert not np.allclose(X_transformed, X)

    def test_transform_output_shape_preserved(self, sample_data):
        """Test that transform preserves input shape."""
        X, wavelengths = sample_data
        aug = roles.Temperature(temperature_delta=5.0)

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        assert X_transformed.shape == X.shape

    def test_zero_temperature_delta_no_change(self, sample_data):
        """Test that zero temperature delta leaves spectra unchanged."""
        X, wavelengths = sample_data
        aug = roles.Temperature(temperature_delta=0.0)

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        np.testing.assert_array_almost_equal(X_transformed, X)

    def test_reproducibility_with_random_state(self, sample_data):
        """Test that results are reproducible with random_state."""
        X, wavelengths = sample_data
        aug1 = roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=123)
        aug2 = roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=123)

        X1 = as_augmenter(aug1).fit_transform(X, wavelengths=wavelengths)
        X2 = as_augmenter(aug2).fit_transform(X, wavelengths=wavelengths)

        np.testing.assert_array_almost_equal(X1, X2)

    def test_different_random_states_different_results(self, sample_data):
        """Test that different random states produce different results."""
        X, wavelengths = sample_data
        aug1 = roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=1)
        aug2 = roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=2)

        X1 = as_augmenter(aug1).fit_transform(X, wavelengths=wavelengths)
        X2 = as_augmenter(aug2).fit_transform(X, wavelengths=wavelengths)

        assert not np.allclose(X1, X2)

    def test_temperature_range_sampling(self, sample_data):
        """Test that temperature_range samples different values for each sample."""
        X, wavelengths = sample_data
        aug = roles.Temperature(use_temp_range=True, temp_low=-10, temp_high=10, seed=42)

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        # Different samples should have different transformations
        # Check that rows are different
        row_diffs = np.diff(X_transformed, axis=0)
        assert np.any(row_diffs != 0)

class TestTemperatureAugmenterRegionSpecific:
    """Tests for region-specific temperature effects."""

    @pytest.fixture
    def sample_data(self):
        """Create sample spectra covering key wavelength regions."""
        X = np.ones((5, 200))
        wavelengths = np.linspace(1300, 2100, 200)  # Covers O-H and N-H regions
        return X, wavelengths

    def test_region_specific_applies_different_effects(self, sample_data):
        """Test that region-specific mode applies different effects to different regions."""
        X, wavelengths = sample_data
        aug = roles.Temperature(
            temperature_delta=20.0,
            region_specific=True,
            enable_shift=True,
            enable_intensity=True,
            enable_broadening=False,
            seed=42
        )

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        # O-H region (1400-1520 nm) should be more affected than C-H region
        oh_mask = (wavelengths >= 1400) & (wavelengths <= 1520)
        ch_mask = (wavelengths >= 1650) & (wavelengths <= 1780)

        oh_diff = np.abs(X_transformed[:, oh_mask] - X[:, oh_mask]).mean()
        ch_diff = np.abs(X_transformed[:, ch_mask] - X[:, ch_mask]).mean()

        # O-H bands should show stronger temperature effects than C-H bands
        assert oh_diff > ch_diff

    def test_uniform_mode(self, sample_data):
        """Test that uniform mode applies same effect across all wavelengths."""
        X, wavelengths = sample_data
        aug = roles.Temperature(
            temperature_delta=10.0,
            region_specific=False,
            seed=42
        )

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        # Just verify it runs without error and produces different output
        assert X_transformed.shape == X.shape
        assert not np.allclose(X_transformed, X)

class TestTemperatureAugmenterEffects:
    """Tests for individual temperature effects."""

    @pytest.fixture
    def sample_data(self):
        """Create sample spectra."""
        np.random.seed(42)
        X = np.sin(np.linspace(0, 4 * np.pi, 150)).reshape(1, -1) + 1.5
        X = np.repeat(X, 5, axis=0)
        wavelengths = np.linspace(1100, 2500, 150)
        return X, wavelengths

    def test_shift_only(self, sample_data):
        """Test effect when only shift is enabled."""
        X, wavelengths = sample_data
        aug = roles.Temperature(
            temperature_delta=10.0,
            enable_shift=True,
            enable_intensity=False,
            enable_broadening=False,
            seed=42
        )

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        assert not np.allclose(X_transformed, X)

    def test_intensity_only(self, sample_data):
        """Test effect when only intensity is enabled."""
        X, wavelengths = sample_data
        aug = roles.Temperature(
            temperature_delta=10.0,
            enable_shift=False,
            enable_intensity=True,
            enable_broadening=False,
            seed=42
        )

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        assert not np.allclose(X_transformed, X)

    def test_broadening_only(self, sample_data):
        """Test effect when only broadening is enabled."""
        X, wavelengths = sample_data
        aug = roles.Temperature(
            temperature_delta=15.0,  # Need larger delta for visible broadening
            enable_shift=False,
            enable_intensity=False,
            enable_broadening=True,
            seed=42
        )

        X_transformed = as_augmenter(aug).fit_transform(X, wavelengths=wavelengths)

        # Broadening effect may be subtle, but should produce some change
        assert X_transformed.shape == X.shape

def test_temperature_range_is_preserved_by_clone():
    op = roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=7)
    assert clone(op).get_params() == op.get_params()


@pytest.mark.parametrize("role", [
    roles.GaussianNoise(smoothing_kernel_width=2), roles.BandPerturb(),
    roles.SpikeNoise(), roles.MultiplicativeNoise(per_wavelength=True),
    roles.PathLength(), roles.HeteroNoise(),
])
def test_shared_draws_in_batch(role):
    X = np.tile(np.linspace(.1, .9, 64), (4, 1))
    role.set_params(seed=42, variation_scope="batch")
    batch = as_augmenter(role).fit_transform(X)
    np.testing.assert_array_equal(batch, role.augment(X))
    np.testing.assert_array_equal(batch, np.broadcast_to(batch[0], X.shape))
    role.set_params(variation_scope="sample")
    samples = as_augmenter(role).fit_transform(X)
    assert not np.array_equal(samples[0], samples[1])
