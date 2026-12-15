"""Check physical support, layout and deterministic application of the native filter bank."""

import numpy as np
import pytest
from n4m import N4MError, roles
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline


def test_independently_centered_kernels():
    x = np.eye(1, 101, 50)
    bank = roles.FCKStaticTransformer(alphas=[.5, 1.], sigmas=[1., 2.], kernel_size=15, additional_kernel_sizes=[31])
    transformed = bank.fit_transform(x).reshape(2, 2, 2, 101)
    for i, alpha in enumerate(bank.alphas):
        for j, scale in enumerate(bank.sigmas):
            for k, width in enumerate([15, 31]):
                single = roles.FCKStaticTransformer(alphas=[alpha], sigmas=[scale], kernel_size=width)
                expected = single.fit_transform(x)[0]
                np.testing.assert_array_equal(transformed[i, j, k], expected)
                assert np.all(expected[:50 - width // 2] == 0)
                assert np.all(expected[51 + width // 2:] == 0)
                np.testing.assert_allclose(np.abs(expected).sum(), 1.)
                np.testing.assert_allclose(expected.sum(), 0., atol=1e-12)
    training = np.random.default_rng(42).normal(size=(10, 101))
    model = make_pipeline(clone(bank), Ridge()).fit(training, np.arange(10))
    assert np.isfinite(model.predict(x)).all()


@pytest.mark.parametrize("changes", [{"kernel_size": 14}, {"sigmas": [0]}, {"sigma": 0}])
def test_invalid_bank(changes):
    params = {"alphas": [1.], "sigmas": [1.], "kernel_size": 15}
    with pytest.raises((ValueError, N4MError)):
        roles.FCKStaticTransformer(**(params | changes)).fit_transform(np.ones((4, 101)))
