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


def test_local_weighted_pls_matches_autoscaled_reference():
    """The SDK reference at 609b9417 autoscaled the training spectra before computing distances."""
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(42)
    axis = np.linspace(950, 2450, 128)
    X = 0.4 + 0.2 * np.sin(axis / 100) + 0.04 * rng.normal(size=(50, 128))
    y = X[:, 0] * 3 - X[:, 2] + rng.normal(0, 0.01, 50)
    X = X[:, :12]
    scaler = StandardScaler().fit(X[:40])
    regressor = roles.LWPLS(n_components=2, n_neighbors=40, lambda_in_similarity=1.0)
    regressor.fit(scaler.transform(X[:40]), y[:40])
    predictions = regressor.predict(scaler.transform(X[40:]))
    expected = [
        0.8412367844193945, 0.8445212064805907,
        0.8585365691156761, 0.8368615952450513,
        0.48352125585053196, 1.019626618066055,
        0.9087514214411075, 0.8948719200931979,
        0.8291989845781889, 0.8247335256115457,
    ]
    np.testing.assert_allclose(predictions.ravel(), expected, rtol=0, atol=1e-12)


def test_opls_predictive_fit_does_not_scale_the_corrected_matrix_twice():
    from sklearn.cross_decomposition import PLSRegression

    pyopls = pytest.importorskip("pyopls")
    X, y = _data()
    orthogonal = pyopls.OPLS(n_components=1, scale=True).fit(X[:48], y[:48])
    expected = PLSRegression(n_components=1, scale=False).fit(orthogonal.transform(X[:48]), y[:48])
    actual = roles.OPLS(n_components=2, pls_components=1).fit(X[:48], y[:48])
    np.testing.assert_allclose(actual.predict(X[48:]).ravel(), expected.predict(orthogonal.transform(X[48:])).ravel(), atol=1e-10, rtol=0)
