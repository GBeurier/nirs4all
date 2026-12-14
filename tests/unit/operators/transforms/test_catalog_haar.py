"""Verify the native coefficient layout for both input parities."""

import numpy as np
import pytest
import pywt
from n4m import roles


@pytest.mark.parametrize("width", [127, 128])
def test_haar_layout(width):
    x = np.random.default_rng(42).normal(size=(20, width))
    low, high = pywt.dwt(x, "haar", mode="periodization")
    np.testing.assert_allclose(roles.Haar().fit_transform(x), np.hstack((low, high)), atol=1e-14)
