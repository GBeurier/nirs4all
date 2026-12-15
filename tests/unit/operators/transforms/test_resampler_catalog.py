import numpy as np
import pytest
from n4m import N4MError, roles
from scipy.interpolate import interp1d
from sklearn.base import clone

from nirs4all.controllers.data.resampler import ResamplerController
from tests import _legacy_oracle


@pytest.mark.parametrize("method", ["linear", "nearest", "cubic", "quadratic", "slinear", "zero"])
def test_point_count_resampling_matches_per_spectrum_reference(method):
    wavelengths = np.linspace(2500, 1000, 30)
    spectra = np.random.default_rng(54).normal(size=(12, 30))
    operator = clone(roles.Resampler(target_wavelengths=np.linspace(1000, 2500, 17), method="linear" if method == "slinear" else method))
    actual = operator.fit_transform(spectra[:, ::-1], axis=wavelengths[::-1])
    target = np.linspace(1000, 2500, 17)
    expected = np.stack([interp1d(wavelengths, row, kind=method)(target) for row in spectra])
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    assert actual.shape == (12, 17)


def test_controller_preserves_none_and_accepts_flat_json_wavelength_lists():
    controller = ResamplerController()
    assert controller._get_target_wavelengths_for_source(roles.Resampler(tgt_min=1000, tgt_step=50, tgt_n=17), 0, 1) is None
    np.testing.assert_array_equal(
        controller._get_target_wavelengths_for_source(roles.Resampler(target_wavelengths=[1000, 1200, 1400]), 0, 1),
        [1000, 1200, 1400],
    )


def test_explicit_and_generated_grids_are_mutually_exclusive():
    with pytest.raises(N4MError):
        roles.Resampler(tgt_n=3, target_wavelengths=[1, 2, 3]).fit(np.ones((5, 4)), axis=[1, 2, 3, 4])


@pytest.mark.parametrize("operator", [
    roles.Resampler(tgt_min=1000, tgt_step=50, tgt_n=17), roles.Resampler(),
    roles.Resampler(target_wavelengths=[1200, 1400, 1600, 1800], use_crop=True, crop_min=1100, crop_max=2000),
])
def test_resampling_runs_through_pipeline_controller_and_persists_predictions(tmp_path, operator):
    from sklearn.linear_model import Ridge

    from nirs4all.data.dataset import SpectroDataset

    rng = np.random.default_rng(55)
    spectra = rng.normal(size=(24, 30))
    targets = spectra[:, 0] + spectra[:, 2] * .1
    dataset = SpectroDataset("resampling")
    dataset.add_samples(spectra, {"partition": "train"},
                        headers=[str(value) for value in np.linspace(1000, 2500, 30)], header_unit="cm-1")
    dataset.add_targets(targets)
    with _legacy_oracle.run([operator, Ridge()], dataset, workspace_path=tmp_path, engine="legacy",
                     verbose=0, save_charts=False, refit=False) as result:
        rows = result.predictions.filter_predictions(partition="train", load_arrays=True)
        assert rows and np.isfinite(rows[0]["y_pred"]).all()
        assert len(rows[0]["y_pred"]) == len(targets)
