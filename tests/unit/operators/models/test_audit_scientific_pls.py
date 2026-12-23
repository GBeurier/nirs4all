"""Numerical and estimator-contract regressions for the scientific PLS audit."""

import numpy as np
import pytest
from sklearn.base import clone

from nirs4all.operators.models.sklearn.fckpls import FCKPLS, FractionalConvFeaturizer


def _data():
    X = np.random.default_rng(8).normal(size=(60, 12)) * np.arange(1, 13)
    y = 50 + X[:, 0] - 0.2 * X[:, 3] + 0.5 * X[:, 5]
    return X, y


@pytest.mark.parametrize("sequences", [((0., 1.), (2.,)), ([0., 1.], [2.])])
def test_fractional_featurizer_can_be_cloned(sequences):
    model = FractionalConvFeaturizer(alphas=sequences[0], sigmas=sequences[1])
    replica = clone(model)
    X, _ = _data()
    np.testing.assert_allclose(model.fit_transform(X), replica.fit_transform(X))


@pytest.mark.parametrize("mode", ["same", "valid"])
def test_fractional_jax_matches_numpy_feature_bank_and_predictions(mode):
    pytest.importorskip("jax")
    rng = np.random.default_rng(27)
    X = rng.normal(size=(30, 40))
    y = X[:, :4].sum(axis=1)
    params = {"alphas": (0., 1.), "sigmas": (2.,), "kernel_size": 15, "mode": mode, "n_components": 2}
    numpy_model = FCKPLS(**params, backend="numpy").fit(X[:24], y[:24])
    jax_model = FCKPLS(**params, backend="jax").fit(X[:24], y[:24])
    from nirs4all.operators.models.sklearn.fckpls import _get_cached_jax_fckpls
    X_proc = numpy_model.x_scaler_.transform(X)
    actual_features = np.asarray(_get_cached_jax_fckpls()["apply_filter_bank"](X_proc, jax_model.featurizer_.kernels_, mode=mode))
    np.testing.assert_allclose(actual_features, numpy_model.featurizer_.transform(X_proc), atol=1e-7)
    assert numpy_model.n_features_out_ == jax_model.n_features_out_
    np.testing.assert_allclose(numpy_model.predict(X[24:]), jax_model.predict(X[24:]), atol=1e-7)
    np.testing.assert_allclose(numpy_model.transform(X), jax_model.transform(X), atol=1e-7)
