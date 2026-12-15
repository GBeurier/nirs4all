"""
Unit tests for the Resampler operator and ResamplerController.
"""

import numpy as np
import pytest
from n4m import N4MError, roles

from nirs4all.controllers.data.resampler import ResamplerController
from tests import _legacy_oracle


@pytest.mark.parametrize("n_sources", [1, 2])
@pytest.mark.parametrize("save_artifacts", [False, True])
@pytest.mark.parametrize("existing_csv", [False, True])
def test_audit_local_minor_resampling_never_dumps_matrices(tmp_path, n_sources, save_artifacts, existing_csv):
    """Real persisted resampling must not create or overwrite diagnostic matrix exports."""
    import sqlite3

    import joblib
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    from nirs4all.data import SpectroDataset

    wavelengths = np.array([1000., 1250., 1500., 1750., 2000.])
    target = np.array([1125., 1375., 1625., 1875.])
    rng = np.random.default_rng(313)
    sources = [rng.normal(size=(12, 5)) for _ in range(n_sources)]
    dataset = SpectroDataset("private_resampling_matrix")
    dataset.add_samples([x[:8] for x in sources], {"partition": "train"},
                        headers=[wavelengths.tolist() for _ in sources], header_unit="cm-1")
    dataset.add_samples([x[8:] for x in sources], {"partition": "test"})
    dataset.add_targets(2 * sources[0][:, 0] - sources[0][:, 1])
    workspace = tmp_path / "workspace"
    csv_paths = [workspace / dataset.name / f"Export_X_{partition}.csv" for partition in ("train", "test")]
    previous = b"user-owned existing CSV\n"
    if existing_csv:
        csv_paths[0].parent.mkdir(parents=True)
        for path in csv_paths:
            path.write_bytes(previous)
    with _legacy_oracle.run([roles.Resampler(target_wavelengths=target, method="linear"), KFold(2), Ridge()],
                     dataset, engine="legacy", workspace_path=workspace,
                     save_artifacts=save_artifacts, save_charts=False, verbose=0) as result:
        assert result.predictions.num_predictions > 0

    for path in csv_paths:
        if existing_csv:
            assert path.read_bytes() == previous
        else:
            assert not path.exists()
    if save_artifacts:
        with sqlite3.connect(f"{(workspace / 'store.sqlite').as_uri()}?mode=ro", uri=True) as connection:
            paths = connection.execute("SELECT artifact_path FROM artifacts WHERE artifact_type = 'model'").fetchall()
        assert paths
        for (relative_path,) in paths:
            replay = joblib.load(workspace / "artifacts" / relative_path).preprocessing
            operators = [op for entries in replay.artifacts.values() for _, op in entries if isinstance(op, roles.Resampler)]
            assert len(operators) == n_sources
            fitted = operators[0]
            # Independent linear interpolation oracle, not the controller's own output.
            expected = np.stack([np.interp(target, wavelengths, row) for row in sources[0]])
            np.testing.assert_allclose(fitted.transform(sources[0]), expected, atol=1e-7)


class TestResampler:
    """Test the Resampler operator."""

    def test_basic_resampling(self):
        """Test basic linear resampling."""
        # Create synthetic data
        original_wl = np.linspace(1000, 2500, 200)
        target_wl = np.linspace(1000, 2500, 100)

        X = np.random.randn(50, 200)

        resampler = roles.Resampler(target_wavelengths=target_wl, method='linear')
        resampler.fit(X, axis=original_wl)
        X_resampled = resampler.transform(X)

        assert X_resampled.shape == (50, 100)
        np.testing.assert_allclose(resampler.fit_result_['axis'].ravel(), target_wl)
        assert resampler.fit_result_["axis"].size == 100

    def test_cubic_interpolation(self):
        """Test cubic spline interpolation."""
        original_wl = np.linspace(1000, 2500, 200)
        target_wl = np.linspace(1000, 2500, 150)

        X = np.random.randn(30, 200)

        resampler = roles.Resampler(target_wavelengths=target_wl, method='cubic')
        resampler.fit(X, axis=original_wl)
        X_resampled = resampler.transform(X)

        assert X_resampled.shape == (30, 150)

    def test_upsampling(self):
        """Test upsampling (interpolating to more points)."""
        original_wl = np.linspace(1000, 2500, 100)
        target_wl = np.linspace(1000, 2500, 300)

        X = np.random.randn(20, 100)

        resampler = roles.Resampler(target_wavelengths=target_wl, method='linear')
        resampler.fit(X, axis=original_wl)
        X_resampled = resampler.transform(X)

        assert X_resampled.shape == (20, 300)

    def test_wavelength_validation(self):
        """Test wavelength validation."""
        target_wl = np.linspace(1000, 2500, 100)

        # Non-monotonic wavelengths should raise error
        bad_wl = np.array([1000, 1500, 1200, 2000])
        X = np.random.randn(10, 4)

        resampler = roles.Resampler(target_wavelengths=target_wl)
        with pytest.raises((ValueError, N4MError)):
            resampler.fit(X, axis=bad_wl)

    def test_no_overlap_error(self):
        """Test error when wavelengths don't overlap."""
        original_wl = np.linspace(1000, 2000, 100)
        target_wl = np.linspace(3000, 4000, 100)  # No overlap

        X = np.random.randn(10, 100)

        resampler = roles.Resampler(target_wavelengths=target_wl, bounds_error=True)
        with pytest.raises((ValueError, N4MError)):
            resampler.fit_transform(X, axis=original_wl)

    def test_extrapolation_fill(self):
        """Test explicit fill when target extends beyond original range."""
        original_wl = np.linspace(1000, 2000, 100)
        target_wl = np.linspace(900, 2100, 100)  # Extends beyond

        X = np.random.randn(10, 100)

        resampler = roles.Resampler(target_wavelengths=target_wl, fill_value=0.0)

        result = resampler.fit(X, axis=original_wl).transform(X)
        outside = (target_wl < min(original_wl)) | (target_wl > max(original_wl))
        np.testing.assert_array_equal(result[:, outside], 0.)

    def test_crop_range(self):
        """Test cropping before resampling."""
        original_wl = np.linspace(1000, 2500, 200)
        target_wl = np.linspace(1200, 2200, 100)

        X = np.random.randn(20, 200)

        resampler = roles.Resampler(
            target_wavelengths=target_wl,
            use_crop=True, crop_min=1100, crop_max=2300
        )
        resampler.fit(X, axis=original_wl)
        X_resampled = resampler.transform(X)

        assert X_resampled.shape == (20, 100)

    def test_missing_wavelengths_error(self):
        """Test error when wavelengths not provided."""
        target_wl = np.linspace(1000, 2500, 100)
        X = np.random.randn(10, 200)

        resampler = roles.Resampler(target_wavelengths=target_wl)

        with pytest.raises((ValueError, N4MError)):
            resampler.fit(X)  # No wavelengths provided

    def test_shape_mismatch_error(self):
        """Test error when wavelengths count doesn't match features."""
        original_wl = np.linspace(1000, 2500, 100)  # 100 wavelengths
        target_wl = np.linspace(1000, 2500, 50)
        X = np.random.randn(10, 200)  # 200 features - mismatch!

        resampler = roles.Resampler(target_wavelengths=target_wl)

        with pytest.raises((ValueError, N4MError)):
            resampler.fit_transform(X, axis=original_wl)

class TestResamplerController:
    """Test the ResamplerController."""

    def test_controller_matches_resampler(self):
        """Test that controller matches Resampler objects."""
        target_wl = np.linspace(1000, 2500, 100)
        resampler = roles.Resampler(target_wavelengths=target_wl)

        assert ResamplerController.matches(
            step=resampler,
            operator=resampler,
            keyword=""
        )

    def test_controller_matches_dict_step(self):
        """Test that controller matches Resampler in dict step."""
        target_wl = np.linspace(1000, 2500, 100)
        resampler = roles.Resampler(target_wavelengths=target_wl)

        step = {'model': resampler}

        assert ResamplerController.matches(
            step=step,
            operator=resampler,
            keyword=""
        )

    def test_controller_multi_source_support(self):
        """Test that controller supports multi-source."""
        assert ResamplerController.use_multi_source() is True

    def test_controller_prediction_mode_support(self):
        """Test that controller supports prediction mode."""
        assert ResamplerController.supports_prediction_mode() is True

class TestResamplerIntegration:
    """Integration tests with synthetic datasets."""

    def test_resampler_preserves_spectral_features(self):
        """Test that resampling preserves main spectral features."""
        # Create synthetic spectrum with known peaks
        original_wl = np.linspace(1000, 2500, 200)

        # Create spectrum with Gaussian peaks at specific wavelengths
        spectrum = np.zeros(200)
        peak_positions = [1200, 1500, 1900, 2200]
        for peak_wl in peak_positions:
            idx = np.argmin(np.abs(original_wl - peak_wl))
            spectrum += np.exp(-0.5 * ((np.arange(200) - idx) / 5) ** 2)

        X = np.tile(spectrum, (10, 1))  # 10 identical spectra

        # Resample to different resolution
        target_wl = np.linspace(1000, 2500, 100)
        resampler = roles.Resampler(target_wavelengths=target_wl, method='cubic')
        resampler.fit(X, axis=original_wl)
        X_resampled = resampler.transform(X)

        # Check that peak positions are approximately preserved
        # Find peak in resampled data
        peak_idx = np.argmax(X_resampled[0])
        peak_wl_resampled = target_wl[peak_idx]

        # Should be close to one of the original peaks
        assert any(abs(peak_wl_resampled - p) < 50 for p in peak_positions)

    def test_resampler_consistency(self):
        """Test that resampling is consistent across samples."""
        original_wl = np.linspace(1000, 2500, 200)
        target_wl = np.linspace(1000, 2500, 100)

        # Create data where all samples are identical
        base_spectrum = np.random.randn(200)
        X = np.tile(base_spectrum, (20, 1))

        resampler = roles.Resampler(target_wavelengths=target_wl, method='linear')
        resampler.fit(X, axis=original_wl)
        X_resampled = resampler.transform(X)

        # All resampled spectra should be identical
        for i in range(1, 20):
            np.testing.assert_allclose(X_resampled[0], X_resampled[i], rtol=1e-10)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
