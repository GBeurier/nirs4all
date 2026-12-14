"""Physical wavelength order must not change or break spectral warping."""

import numpy as np
import pytest
from n4m import roles

from nirs4all.operators.augmentation.native import as_augmenter


@pytest.mark.parametrize("operator", [roles.LocalWarp, roles.MagnitudeWarp, roles.WavelengthShift, roles.WavelengthStretch])
@pytest.mark.parametrize("order", [np.arange(15, -1, -1), np.random.default_rng(55).permutation(16)])
def test_warp_restores_descending_or_permuted_channel_order(operator, order):
    X = np.random.default_rng(54).normal(size=(3, 16))
    wavelengths = np.linspace(1000, 2400, 16)
    expected = operator(seed=5).run(X, axis=wavelengths)["X"]
    actual = as_augmenter(operator(seed=5)).fit_transform(X[:, order], wavelengths=wavelengths[order])
    np.testing.assert_allclose(actual, expected[:, order], rtol=0, atol=0)
    assert actual.shape == X.shape and np.isfinite(actual).all()


@pytest.mark.parametrize("operator", [roles.LocalWarp, roles.MagnitudeWarp])
def test_duplicate_coordinates_are_rejected_clearly(operator):
    with pytest.raises(ValueError, match="duplicate wavelengths"):
        as_augmenter(operator(seed=5)).fit_transform(np.ones((2, 4)), wavelengths=np.array([1., 2., 2., 3.]))


@pytest.mark.parametrize("operator", [roles.LocalWarp, roles.MagnitudeWarp])
def test_warp_needs_at_least_two_control_points(operator):
    with pytest.raises(ValueError, match="InvalidArgument"):
        as_augmenter(operator(n_control_points=1)).fit_transform(np.ones((2, 4)))
