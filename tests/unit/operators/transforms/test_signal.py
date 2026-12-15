"""Tests for signal processing and conversion transforms."""

import numpy as np
import pytest
from n4m import roles
from numpy.testing import assert_allclose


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

@pytest.mark.parametrize("percent", [False, True])
def test_generated_absorbance_round_trip(percent):
    x = np.array([[1., .99, .1, 1.e-9]]) * (100 if percent else 1)
    absorbance = roles.ToAbsorbance(is_percent=percent).fit_transform(x)
    np.testing.assert_allclose(absorbance, -np.log10(x / (100 if percent else 1)))
    np.testing.assert_allclose(roles.FromAbsorbance(is_percent=percent).fit_transform(absorbance), x)
