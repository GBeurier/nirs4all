"""Tests for signal processing and conversion transforms."""

import numpy as np
import pytest
from n4m import roles
from numpy.testing import assert_allclose, assert_array_almost_equal

from nirs4all.operators.transforms.signal_conversion import ToAbsorbance


class TestToAbsorbance:
    """Test ToAbsorbance transformer."""

    def test_reflectance_to_absorbance(self):
        """Test converting fractional reflectance to absorbance."""
        transformer = ToAbsorbance(source_type="reflectance")
        R = np.array([[0.5, 0.1, 0.01]])

        A = transformer.fit_transform(R)

        # A = -log10(R)
        expected = -np.log10(R)
        assert_array_almost_equal(A, expected)

    def test_reflectance_percent_to_absorbance(self):
        """Test converting percent reflectance to absorbance."""
        transformer = ToAbsorbance(source_type="reflectance%")
        R_pct = np.array([[50, 10, 1]])  # 50%, 10%, 1%

        A = transformer.fit_transform(R_pct)

        # Should first convert to fraction, then log
        R_frac = R_pct / 100.0
        expected = -np.log10(R_frac)
        assert_array_almost_equal(A, expected)

    def test_transmittance_to_absorbance(self):
        """Test converting transmittance to absorbance."""
        transformer = ToAbsorbance(source_type="transmittance")
        T = np.array([[0.5, 0.1, 0.01]])

        A = transformer.fit_transform(T)

        expected = -np.log10(T)
        assert_array_almost_equal(A, expected)

    def test_transmittance_percent_to_absorbance(self):
        """Test converting percent transmittance to absorbance."""
        transformer = ToAbsorbance(source_type="transmittance%")
        T_pct = np.array([[50, 10, 1]])

        A = transformer.fit_transform(T_pct)

        T_frac = T_pct / 100.0
        expected = -np.log10(T_frac)
        assert_array_almost_equal(A, expected)

    def test_inverse_transform(self):
        """Test inverse transformation from absorbance back to reflectance."""
        transformer = ToAbsorbance(source_type="reflectance")
        R_original = np.array([[0.5, 0.3, 0.1]])

        A = transformer.fit_transform(R_original)
        R_recovered = transformer.inverse_transform(A)

        assert_array_almost_equal(R_recovered, R_original)

    def test_inverse_transform_percent(self):
        """Test inverse transformation with percent values."""
        transformer = ToAbsorbance(source_type="reflectance%")
        R_original = np.array([[50, 30, 10]])

        A = transformer.fit_transform(R_original)
        R_recovered = transformer.inverse_transform(A)

        assert_array_almost_equal(R_recovered, R_original)

    def test_clip_negative_values(self):
        """Test that negative values are clipped with clip_negative=True."""
        transformer = ToAbsorbance(source_type="reflectance", clip_negative=True)
        R = np.array([[-0.1, 0.5, 1.2]])  # Contains negative and >1 values

        A = transformer.fit_transform(R)

        # Should not raise or produce inf/nan
        assert np.all(np.isfinite(A))

    def test_epsilon_prevents_log_zero(self):
        """Test that epsilon prevents log(0)."""
        transformer = ToAbsorbance(source_type="reflectance", epsilon=1e-10)
        R = np.array([[0.0, 0.5, 1.0]])

        A = transformer.fit_transform(R)

        # Should not have inf values
        assert np.all(np.isfinite(A))

    def test_invalid_source_type_raises(self):
        """Test that invalid source type raises ValueError."""
        transformer = ToAbsorbance(source_type="absorbance")

        with pytest.raises(ValueError, match="source_type must be one of"):
            transformer.fit(np.array([[0.5]]))

    def test_multidimensional_data(self):
        """Test with multi-sample data."""
        transformer = ToAbsorbance(source_type="reflectance")
        R = np.random.uniform(0.1, 0.9, size=(100, 200))

        A = transformer.fit_transform(R)

        assert A.shape == R.shape
        assert np.all(np.isfinite(A))

@pytest.mark.parametrize("percent", [False, True])
def test_native_signal_paths(percent):
    r = np.random.default_rng(42).uniform(0.01, 0.99, size=(20, 128))
    x = r * 100 if percent else r
    absorbance = roles.ToAbsorbance(is_percent=percent).fit_transform(x)
    assert_allclose(absorbance, -np.log10(r), atol=1e-14)
    assert_allclose(roles.FromAbsorbance(is_percent=percent).fit_transform(absorbance), x, rtol=1e-13)
    km = roles.KubelkaMunk(is_percent=percent).fit_transform(x)
    assert_allclose(km, (1 - r) ** 2 / (2 * r), atol=1e-13)
    assert_allclose(roles.FromKubelkaMunk(is_percent=percent).fit_transform(km), x, atol=1e-11)


def test_native_percent_roundtrip():
    x = np.array([[0., 25., 50., 100.]])
    fractions = roles.PercentToFraction().fit_transform(x)
    assert_allclose(fractions, x / 100)
    assert_allclose(roles.FractionToPercent().fit_transform(fractions), x)


def test_native_clipping():
    x = np.array([[0., 1e-14, 1.]])
    assert_allclose(roles.ToAbsorbance().fit_transform(x), [[10., 10., 0.]])
    assert_allclose(roles.ToAbsorbance(epsilon=1e-8).fit_transform(x), [[8., 8., 0.]])
    assert_allclose(roles.KubelkaMunk().fit_transform(x), [[5e9, 5e9, 0.]], atol=1e-20)
    assert_allclose(roles.FromKubelkaMunk().fit_transform(np.zeros_like(x)), np.ones_like(x))


class TestEdgeCases:
    """Test edge cases and numerical stability."""

    def test_very_small_values(self):
        """Test handling of very small reflectance values."""
        transformer = ToAbsorbance(source_type="reflectance")
        R = np.array([[1e-10, 1e-8, 1e-6]])

        A = transformer.fit_transform(R)

        # Should produce finite high absorbance values
        assert np.all(np.isfinite(A))
        assert np.all(A > 0)

    def test_values_near_one(self):
        """Test handling of reflectance near 1."""
        transformer = ToAbsorbance(source_type="reflectance")
        R = np.array([[0.99, 0.999, 0.9999]])

        A = transformer.fit_transform(R)

        # Should produce small positive absorbance values
        assert np.all(np.isfinite(A))
        assert np.all(A > 0)
        assert np.all(A < 0.1)

    def test_single_sample(self):
        """Test with single sample."""
        transformer = ToAbsorbance(source_type="reflectance")
        R = np.array([[0.5, 0.3, 0.1]])

        A = transformer.fit_transform(R)

        assert A.shape == (1, 3)

    def test_1d_input(self):
        """Test with 1D input array."""
        transformer = ToAbsorbance(source_type="reflectance")
        R = np.array([0.5, 0.3, 0.1])

        A = transformer.fit_transform(R)

        assert A.shape == (3,)
