"""Native wavelet roles compared with independent per-band references."""

import numpy as np
import pytest
import pywt
from n4m import roles
from sklearn.decomposition import PCA


@pytest.mark.parametrize("family", ["haar", "db2", "db4", "sym4", "coif1"])
@pytest.mark.parametrize("mode", ["periodization", "reflect"])
@pytest.mark.parametrize("threshold", ["soft", "hard"])
def test_wavelet_reference(family, mode, threshold):
    x = np.random.default_rng(42).normal(size=(10, 128))
    params = {"family": family, "mode": mode}
    a, d = pywt.dwt(x, family, mode=mode)
    np.testing.assert_allclose(roles.Wavelet(**params).fit_transform(x), np.hstack((a, d)), atol=2e-11)
    approx, *details = pywt.wavedec(x, family, mode=mode, level=3)
    sigma = np.median(np.abs(details[-1]), axis=1, keepdims=True) / .6745
    shrunk = [pywt.threshold(v, sigma * np.sqrt(2 * np.log(x.shape[1])), mode=threshold) for v in details]
    expected = pywt.waverec([approx, *shrunk], family, mode=mode)
    actual = roles.WaveletDenoise(**params, level=3, threshold_mode=threshold).fit_transform(x)
    np.testing.assert_allclose(actual, expected, atol=2e-11)


def test_wavelet_pca_uses_centered_training_bands():
    x = np.random.default_rng(42).normal(size=(50, 128))
    coeffs = pywt.wavedec(x, "db4", mode="symmetric", level=3)
    expected = np.hstack([PCA(n_components=3, whiten=True).fit(c[:40]).transform(c[40:]) for c in coeffs])
    role = roles.WaveletPCA(family="db4", mode="symmetric", max_level=3, per_level=True, n_components=3, whiten=True)
    actual = role.fit(x[:40]).transform(x[40:])
    np.testing.assert_allclose(np.abs(actual), np.abs(expected), atol=1e-10)


class TestWaveletDenoiseIntegration:
    """Integration tests with realistic NIRS-like data."""

    def test_with_nirs_like_data(self):
        """Test with NIRS-like spectral data."""
        # Simulate NIRS spectra (typically 1000+ wavelengths)
        n_samples, n_features = 20, 1200
        wavelengths = np.linspace(1000, 2500, n_features)

        # Create realistic spectral shapes (absorption bands + baseline + noise)
        X = np.zeros((n_samples, n_features))
        for i in range(n_samples):
            baseline = 0.3 + 0.1 * np.random.randn()
            X[i] = baseline + 0.05 * np.exp(-((wavelengths - 1450) ** 2) / 10000)
            X[i] += 0.02 * np.exp(-((wavelengths - 1930) ** 2) / 8000)
            X[i] += 0.01 * np.random.randn(n_features)  # Add noise

        transformer = roles.WaveletDenoise(family="db4", level=5, threshold_mode="soft")
        X_denoised = transformer.fit_transform(X)

        # Check that denoising preserves shape and reduces noise
        assert X_denoised.shape == X.shape
        assert np.std(X_denoised) < np.std(X)
        assert np.isfinite(X_denoised).all()

    def test_with_extreme_values(self):
        """Test behavior with extreme values."""
        X = np.random.randn(10, 100) * 1000  # Large scale
        transformer = roles.WaveletDenoise(family="db4", level=4)
        X_denoised = transformer.fit_transform(X)

        assert X_denoised.shape == X.shape
        assert np.isfinite(X_denoised).all()

    def test_with_small_features(self):
        """Test with small number of features."""
        X = np.random.randn(10, 50)
        transformer = roles.WaveletDenoise(family="db4", level=3)  # Lower level for smaller data
        X_denoised = transformer.fit_transform(X)

        assert X_denoised.shape == X.shape
        assert np.isfinite(X_denoised).all()

    def test_with_single_sample(self):
        """Test with single sample."""
        X = np.random.randn(1, 100)
        transformer = roles.WaveletDenoise(family="db4", level=4)
        X_denoised = transformer.fit_transform(X)

        assert X_denoised.shape == X.shape
        assert np.isfinite(X_denoised).all()
