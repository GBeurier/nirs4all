"""Wavelength order of the augmenter adapter, splitter errors and repetition names."""

import numpy as np
import pytest
from n4m import roles

from nirs4all.operators.augmentation.native import as_augmenter
from nirs4all.operators.data.repetition import RepetitionConfig
from nirs4all.pipeline.dagml.methods_operands import plan_split


@pytest.mark.parametrize('factory', [roles.WavelengthShift, roles.WavelengthStretch, roles.Temperature, roles.Moisture, roles.InstrumentBroaden])
@pytest.mark.parametrize('order', ['descending', 'permuted'])
def test_wavelength_effects_are_channel_order_invariant(factory, order):
    wl = np.linspace(1100, 2500, 301)
    X = np.array([1 + np.exp(-((wl - center) / 40)**2) for center in (1440, 1930)])
    original = X.copy()
    permutation = np.arange(len(wl))[::-1] if order == 'descending' else np.random.default_rng(3).permutation(len(wl))
    increasing = as_augmenter(factory(temperature_delta=5, seed=7) if factory is roles.Temperature else factory(seed=7)).fit_transform(X, wavelengths=wl)
    reordered = as_augmenter(factory(temperature_delta=5, seed=7) if factory is roles.Temperature else factory(seed=7)).fit_transform(X[:, permutation], wavelengths=wl[permutation])
    np.testing.assert_allclose(reordered, increasing[:, permutation], atol=1e-12)
    np.testing.assert_array_equal(X, original)
    assert np.isfinite(reordered).all()


def test_wavelength_shift_against_linear_interpolation_reference():
    wl = np.linspace(1000, 1100, 51)
    X = np.array([wl, 2 * wl])
    result = as_augmenter(roles.WavelengthShift(shift_lo=4, shift_hi=4)).fit_transform(X[:, ::-1], wavelengths=wl[::-1])
    expected = np.array([np.interp(wl - 4, wl, row) for row in X])
    np.testing.assert_allclose(result[:, ::-1], expected)


@pytest.mark.parametrize('fraction', [.6, 0, np.nan])
def test_split_refuses_unsupported_ratios(fraction):
    X = np.arange(100).reshape(20, 5)
    role = roles.method_class("splitters.split_splitter")(test_size=fraction)
    with pytest.raises(ValueError, match="splitters.split_splitter"):
        plan_split(role, X, X[:, 0], [str(i) for i in range(len(X))], None)


def test_repetition_explicit_lists_fail_clearly_and_templates_work():
    with pytest.raises(ValueError, match='pp_names lists are unsupported'):
        RepetitionConfig(pp_names=['a', 'b'])
    assert RepetitionConfig(pp_names='{pp}_r{i}').get_pp_name(1, 'snv') == 'snv_r1'
