"""Callbacks remain executable references through JSON and real model pipelines."""
import json
from functools import partial

import numpy as np
import pytest
from sklearn.ensemble import StackingRegressor
from sklearn.feature_selection import SelectFdr, SequentialFeatureSelector, f_regression
from sklearn.impute import MissingIndicator
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

import nirs4all
from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component


@pytest.mark.parametrize("sentinel", [np.nan, float("nan"), np.float32("nan"), -1.0, None])
def test_missing_indicator_sentinel_survives_strict_recipe_json(sentinel):
    indicator = MissingIndicator(missing_values=sentinel)
    encoded = json.loads(json.dumps(serialize_component(indicator), allow_nan=False))
    restored = deserialize_component(encoded, strict_imports=True)
    if sentinel is not None and np.isnan(sentinel):
        assert np.isnan(restored.missing_values)
        assert encoded == serialize_component(MissingIndicator())
    else:
        assert restored.missing_values == sentinel


def roundtrip(component):
    return deserialize_component(json.loads(json.dumps(serialize_component(component))))


@pytest.mark.parametrize("reference", [f_regression, mean_absolute_error])
def test_callback_roundtrip_preserves_function_identity(reference):
    assert roundtrip(reference) is reference
    assert deserialize_component(f"{reference.__module__}.{reference.__name__}") is reference


def test_optional_torch_factory_path_remains_a_string_after_json_roundtrip():
    from nirs4all.pipeline.dagml.torch_estimator import DagMLTorchEstimator

    path = "nirs4all.operators.models.pytorch.mlp.structural_mlp"
    estimator = DagMLTorchEstimator(factory_path=path, factory_params={"hidden_units": 8})
    restored = roundtrip(estimator)
    assert restored.factory_path == path
    assert restored.get_params(deep=False) == estimator.get_params(deep=False)


def test_explicit_string_type_preserves_importable_literal_and_role_token():
    for value in ("sklearn.metrics.mean_absolute_error", "n4m:regression.ridge"):
        assert deserialize_component(value, infer_type=str, strict_imports=True) == value


def test_partial_callback_roundtrip_preserves_bound_arguments():
    callback = partial(f_regression, center=False)
    restored = roundtrip(callback)
    assert restored.func is f_regression and restored.keywords == {"center": False}
    X = np.random.default_rng(31).normal(size=(32, 4))
    y = 2 * X[:, 0] + X[:, 1]
    np.testing.assert_allclose(restored(X, y), callback(X, y))


def test_scorer_roundtrip_preserves_sign_function_and_options():
    scorer = make_scorer(mean_absolute_error, greater_is_better=False, multioutput="uniform_average")
    restored = roundtrip(scorer)
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10) ** 2
    estimator = Ridge().fit(X, y)
    assert restored(estimator, X, y) == pytest.approx(scorer(estimator, X, y))
    assert restored(estimator, X, y) < 0


def test_callback_and_scorer_survive_nested_multiple_estimators():
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)
    estimator = StackingRegressor(estimators=[
        ("selected", Pipeline([("select", SelectFdr(f_regression)), ("ridge", Ridge())])),
        ("sequential", Pipeline([("select", SequentialFeatureSelector(
            Ridge(), n_features_to_select=2, scoring=scorer, cv=2)), ("linear", LinearRegression())])),
    ], final_estimator=Ridge(), cv=2)
    restored = roundtrip(estimator)
    X = np.random.default_rng(43).normal(size=(48, 4))
    y = 3 * X[:, 0] - X[:, 1]
    expected = estimator.fit(X, y).predict(X)
    actual = restored.fit(X, y).predict(X)
    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_select_fdr_regression_callback_executes_and_replays_two_models(tmp_path, monkeypatch):
    from nirs4all.pipeline.storage import WorkspaceStore

    X = np.random.default_rng(117).normal(size=(48, 6)).astype("float32")
    y = 4 * X[:, 0] - 2 * X[:, 1] + .01 * X[:, 2]
    models = {"Ridge": Ridge, "LinearRegression": LinearRegression}
    workspace = tmp_path / "workspace"
    recipe = [SelectFdr(score_func=f_regression, alpha=.2), KFold(2), Ridge(), LinearRegression()]
    order = np.array([3, 0, 7, 2, 6, 1, 5, 4])
    probe = {"X": X[order], "sample_ids": [f"specimen-{i}" for i in order]}
    expected = {}
    for name, model in models.items():
        pipeline = Pipeline([("select", SelectFdr(score_func=f_regression, alpha=.2)), ("model", model())])
        expected[name] = pipeline.fit(X, y).predict(probe["X"])
    assert np.max(np.abs(expected["Ridge"] - expected["LinearRegression"])) > 1e-2

    # Keep both models in the original pipeline and check each retained REFIT.
    with nirs4all.run(recipe, (X, y), workspace_path=workspace, engine="dag-ml",
                      verbose=0, save_charts=False) as result:
        assert result.execution_engine == "dag-ml"
        assert len(result.runs) == 2

    with WorkspaceStore.open_readonly(workspace) as store:
        rows = store.query_predictions(partition="train", fold_id="final").to_dicts()
        assert len(rows) == 2 and {row["model_name"] for row in rows} == set(models)
        assert len({row["chain_id"] for row in rows}) == 2
        archives = {}
        for row in rows:
            name, chain_id = row["model_name"], row["chain_id"]
            chain = store.get_chain(chain_id)
            assert chain is not None and "final" in chain["fold_artifacts"]
            measured = store.get_prediction(row["prediction_id"], load_arrays=True)
            assert measured is not None
            np.testing.assert_array_equal(measured["sample_indices"], np.arange(len(X)))
            np.testing.assert_array_equal(np.asarray(measured["y_true"]).ravel(), y)
            np.testing.assert_allclose(np.asarray(measured["y_pred"]).ravel()[order], expected[name], rtol=0, atol=1e-5)

            for fold, (train, validation) in enumerate(KFold(2).split(X)):
                cv, = store.get_chain_predictions(chain_id, partition="val", fold_id=str(fold)).to_dicts()
                observed = store.get_prediction(cv["prediction_id"], load_arrays=True)
                assert observed is not None
                np.testing.assert_array_equal(observed["sample_indices"], validation)
                np.testing.assert_array_equal(np.asarray(observed["y_true"]).ravel(), y[validation])
                oracle = Pipeline([("select", SelectFdr(score_func=f_regression, alpha=.2)), ("model", models[name]())])
                folded = oracle.fit(X[train], y[train]).predict(X[validation])
                np.testing.assert_allclose(np.asarray(observed["y_pred"]).ravel(), folded, rtol=0, atol=1e-5)

            archives[name] = (chain_id, store.export_chain(chain_id, tmp_path / f"{name}.n4a"))

    def forbid_fit(*args, **kwargs):
        pytest.fail("cold replay attempted another fit")

    for operator in (SelectFdr, Ridge, LinearRegression):
        monkeypatch.setattr(operator, "fit", forbid_fit)

    def forbid_hydration(*args, **kwargs):
        pytest.fail("untrusted replay attempted fitted-state hydration")

    for name, (chain_id, archive) in archives.items():
        with monkeypatch.context() as refused:
            refused.setattr("joblib.load", forbid_hydration)
            with pytest.raises(ValueError, match="trust_host_state=True"):
                nirs4all.predict(chain_id=chain_id, workspace_path=workspace, data=probe, verbose=0)
        restored = nirs4all.predict(chain_id=chain_id, workspace_path=workspace, data=probe,
                                    trust_host_state=True, verbose=0)
        exported = nirs4all.predict(model=archive, data=probe, engine="dag-ml", verbose=0)
        for actual in (restored, exported):
            np.testing.assert_array_equal(actual.sample_ids, probe["sample_ids"])
            np.testing.assert_allclose(np.asarray(actual.y_pred).ravel(), expected[name], rtol=0, atol=1e-5)
