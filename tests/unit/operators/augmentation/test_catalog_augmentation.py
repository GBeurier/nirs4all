"""Exercise the sample controller against the same seeded owner operation."""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone

from nirs4all.operators.augmentation.native import as_augmenter


@pytest.mark.parametrize("role", [
    roles.WavelengthShift(),
    roles.WavelengthStretch(),
    roles.GaussJitter(),
    roles.UnsharpMask(),
    roles.ChannelDropout(),
    roles.SplineSmoothing(),
    roles.SplineYPerturbations(),
    roles.RotateTranslate(),
    roles.Moisture(use_aw_range=True, aw_low=-0.2, aw_high=0.2),
    roles.ParticleSize(use_size_range=True, size_range_low_um=20, size_range_high_um=100),
    roles.EMSCDistort(),
    roles.InstrumentBroaden(use_fwhm_range=True, variation_scope="batch"),
    roles.DeadBand(probability=1, variation_scope="batch"),
    roles.DetectorRolloff(),
    roles.StrayLight(),
    roles.EdgeCurvature(),
    roles.TruncatedPeak(peak_probability=1),
    roles.EdgeArtifacts(),
    roles.InstrumentBroaden(use_fwhm_range=True, variation_scope="sample"),
    roles.DeadBand(probability=1),
    roles.Moisture(water_activity_delta=0.2),
    roles.EMSCDistort(mult_low=0.8, mult_high=1.2, add_low=-0.1, add_high=0.1),
    roles.EdgeCurvature(curvature_type="smile"),
    roles.EdgeCurvature(curvature_type="frown"),
    roles.EdgeCurvature(curvature_type="asymmetric"),
    *(roles.DetectorRolloff(detector_model=model) for model in ("ingaas_standard", "ingaas_extended", "pbs", "silicon_ccd")),
])
def test_seeded_augmentation_through_core(role):
    axis = np.linspace(950, 2450, 128)
    x = 0.4 + 0.2 * np.sin(axis / 100) + 0.04 * np.random.default_rng(42).normal(size=(20, 128))
    original = x.copy()
    need_axis = role.input_requirements()["axis"]
    adapter = as_augmenter(clone(role).set_params(seed=7)).fit(x, wavelengths=axis)
    for seed in (7, 8):
        kwargs = {"wavelengths": axis} if need_axis != "none" else {}
        expected = clone(role).set_params(seed=seed).run(x, axis=kwargs.get("wavelengths"))["X"]
        actual = adapter.transform(x, **kwargs)
        np.testing.assert_array_equal(actual, expected)
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(x, original)
    assert adapter.seeds_ == [7, 8]
    if need_axis == "required":
        with pytest.raises(ValueError, match="[Ww]avelength"):
            adapter.transform(x, wavelengths=None)
