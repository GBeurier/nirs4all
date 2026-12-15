"""Numerical and estimator-contract regressions for the scientific PLS audit."""

import numpy as np
import pytest
from n4m import roles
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


@pytest.mark.parametrize("regressor", [
    roles.PLSRegression(solver="simpls"),
    roles.PLSRegression(solver="kernel_algorithm", kernel_variant="ikpls1"),
    roles.PLSRegression(solver="kernel_algorithm", kernel_variant="ikpls2"),
    roles.PLSRegression(solver="nipals", sparse_alpha=0.01, tol=1e-12),
    roles.OPLS(n_components=2, pls_components=1),
    roles.ExponentialPLS(forgetting_factor=0.99),
    roles.RobustPLS(weighting="huber", max_irls_iter=100, scale_x=True, scale_y=True, tol=1e-6),
    roles.RobustPLS(weighting="tukey", max_irls_iter=100, scale_x=True, scale_y=True, tol=1e-6),
    roles.KernelPLS(kernel="linear", scale_y=True),
    roles.KOPLS(kernel="linear", scale_y=True),
    roles.LWPLS(n_neighbors=40, lambda_in_similarity=1.0),
    roles.MBPLS(standardize=True),
])
def test_regression_profiles_preserve_response_units_and_replay(regressor):
    from nirs4all_core import N4mRolePipeline

    from nirs4all.pipeline.dagml.methods_lane import native_params

    X, y = _data()
    step = {"class": f"n4m:{regressor._method_id}", "params": native_params(regressor)}
    operands = {"blocks": [5, 7]} if regressor.input_requirements()["blocks"] == "required" else {}
    fitted = N4mRolePipeline.fit_recipe({"pipeline": [step]}, X[:48], y[:48], **operands)
    predictions = fitted.predict(X[48:])
    assert predictions.shape == (12,)
    assert np.isfinite(predictions).all()
    direct = clone(regressor).fit(X[:48], y[:48] + 30, **operands)
    np.testing.assert_allclose(direct.predict(X[48:]), predictions + 30, rtol=1e-7, atol=1e-7)
    ((_, state, _),) = fitted.pipeline.export_states(allow_training_rows=True)
    np.testing.assert_allclose(roles.NativeEstimator.from_n4me(state).predict(X[48:]), predictions)


def test_interval_search_uses_inner_folds_before_refit():
    X, y = _data()
    role = roles.IntervalSelect(n_components=2, interval_width=4, interval_step=4, search="forward_stepwise",
                                max_steps=1, scoring="r2", cv=5, component_selection="fixed")
    role.fit(X[:50], y[:50], fold_ids=np.arange(50) % 5)
    columns = role.get_support(indices=True)
    assert len(columns) == 4
    np.testing.assert_array_equal(role.transform(X[50:]), X[50:, columns])
    model = roles.PLSRegression(n_components=2, solver="simpls", scale_x=False, scale_y=False)
    model.fit(role.transform(X[:50]), y[:50])
    assert np.isfinite(model.predict(role.transform(X[50:]))).all()


def test_dynamic_pls_query_has_no_future_backfill():
    X, y = _data()
    result = roles.DynamicPLS(n_components=2, lags=2).run(X[:48], y[:48], X_target=X[48:])
    np.testing.assert_array_equal(result["row_indices"], np.arange(2, 12))
    assert np.isfinite(result["predictions"]).all()
