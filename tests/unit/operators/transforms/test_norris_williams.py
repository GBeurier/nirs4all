"""Numerical references for the generated derivative and smoothing roles."""

import numpy as np
import pytest
from n4m import roles
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from sklearn.base import clone


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("segment", [1, 5])
def test_norris_williams_gap_after_smoothing(order, segment):
    x = np.random.default_rng(42).normal(size=(20, 128))
    expected = x
    for _ in range(order):
        expected = uniform_filter1d(expected, size=segment, axis=1, mode="nearest")
        padded = np.pad(expected, ((0, 0), (5, 5)), mode="edge")
        expected = (padded[:, 10:] - padded[:, :-10]) / 5
    role = roles.NorrisWilliams(segment=segment, gap=5, derivative_order=order, delta=0.5, formulation="smooth_then_difference")
    np.testing.assert_allclose(clone(role).fit_transform(x), expected, atol=1e-14)
    if segment == 5:
        assert not np.allclose(roles.NorrisWilliams(derivative_order=order, delta=0.5).fit_transform(x), expected)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("edge", [1, 2])
def test_derivative_spacing_and_endpoints(order, edge):
    x = np.random.default_rng(42).normal(size=(20, 128))
    expected = x
    for _ in range(order):
        expected = np.gradient(expected, 0.25, edge_order=edge, axis=1)
    role = roles.FirstDerivative if order == 1 else roles.SecondDerivative
    np.testing.assert_allclose(role(delta=0.25, edge_order=edge).fit_transform(x), expected, atol=1e-13)


@pytest.mark.parametrize("order", [0, 1, 2])
def test_gaussian_reference(order):
    x = np.random.default_rng(42).normal(size=(20, 128))
    role = roles.Gaussian() if order == 0 else roles.Gaussian(order=order)
    np.testing.assert_allclose(role.fit_transform(x), gaussian_filter1d(x, 1, order=order), atol=1e-14)


@pytest.mark.parametrize("params", [{"derivative_order": 3}, {"segment": 0}])
def test_invalid_norris_parameters(params):
    with pytest.raises(ValueError):
        roles.NorrisWilliams(**params).fit_transform(np.ones((5, 100)))
