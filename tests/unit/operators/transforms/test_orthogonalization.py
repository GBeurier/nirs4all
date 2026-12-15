"""Fit independently within each training fold and reuse the projection."""

import numpy as np
import pytest
from n4m import N4MError, roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_osc_projection_and_validation_isolation(scale, count):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 14))
    y = X[:, 0] + X[:, 1]
    osc = roles.OSC(n_components=count, scale=scale).fit(X[:60], y[:60])
    calibration = osc.transform(X[:60])
    assert np.linalg.matrix_rank(X[:60] - calibration, tol=1e-10) == count
    held = osc.transform(X[60:])
    np.testing.assert_allclose(held[0], osc.transform(X[60:61])[0], atol=1e-13)
    np.testing.assert_allclose(osc.transform(X[:60]), calibration)
    pipeline = make_pipeline(osc, PLSRegression(n_components=2))
    predictions = cross_val_predict(pipeline, X, y, cv=4)
    changed = y.copy()
    changed[60:] += 1000
    np.testing.assert_allclose(cross_val_predict(pipeline, X, changed, cv=4)[60:], predictions[60:])


@pytest.mark.parametrize("role", [roles.OSC(), roles.EPO(differences="design")])
def test_needs_a_supervised_operand(role):
    with pytest.raises((ValueError, N4MError)):
        role.fit(np.ones((8, 3)))
