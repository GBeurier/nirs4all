"""The base class of the transformers that read wavelengths."""

import numpy as np
import pytest
from sklearn.base import clone

from nirs4all import operators
from nirs4all.operators.base import SpectraTransformerMixin

X = np.random.default_rng(0).random((5, 100))
NM = np.linspace(1000, 2000, 100)


class _Band(SpectraTransformerMixin):
    def __init__(self, gain=1.5):
        self.gain = gain

    def _transform_impl(self, X, wavelengths):
        return np.where((wavelengths >= 1400) & (wavelengths <= 1600), X * self.gain, X)


class _Scale(_Band):
    _requires_wavelengths = "optional"

    def _transform_impl(self, X, wavelengths):
        return X * self.gain * (1 if wavelengths is None else wavelengths.mean() / 1000)


def test_the_wavelengths_of_the_fit_serve_the_transform():
    band = (NM >= 1400) & (NM <= 1600)
    expected = X.copy()
    expected[:, band] *= 3
    step = clone(_Band()).set_params(gain=3)
    np.testing.assert_allclose(step.fit(X, np.zeros(5), wavelengths=NM).transform(X), expected)
    np.testing.assert_allclose(step.fit_transform(X, wavelengths=NM), expected)
    np.testing.assert_allclose(_Band(gain=3).transform(X, wavelengths=NM), expected)
    # Other wavelengths replace those of the fit.
    np.testing.assert_allclose(step.transform(X, wavelengths=NM + 5000), X)


def test_missing_wavelengths_and_another_number_of_them_are_refused():
    with pytest.raises(ValueError, match="_Band requires wavelengths"):
        _Band().transform(X)
    with pytest.raises(ValueError, match="_Band requires wavelengths"):
        _Band().fit(X)
    for call in (_Band().fit, _Band().transform, _Scale().fit):
        with pytest.raises(ValueError, match="wavelengths length 50 != features 100"):
            call(X, wavelengths=NM[:50])


def test_optional_wavelengths():
    np.testing.assert_allclose(_Scale(gain=2).fit(X).transform(X), X * 2)
    np.testing.assert_allclose(_Scale(gain=2).fit(X, wavelengths=NM).transform(X), X * 3)


def test_a_class_without_its_transform_is_refused():
    assert operators.SpectraTransformerMixin is SpectraTransformerMixin

    class Incomplete(SpectraTransformerMixin):
        pass

    with pytest.raises(NotImplementedError, match="must implement _transform_impl"):
        Incomplete().transform(X, wavelengths=NM)
