"""Composite sklearn models retain their actual constructor graph through DAG."""

import json
from dataclasses import dataclass

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier, StackingRegressor, VotingRegressor
from sklearn.feature_selection import SelectFdr, f_classif, f_regression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from nirs4all.pipeline.dagml.operator_parameters import decode_constructor_value, encode_constructor_value
from nirs4all.pipeline.dagml.operator_routing import route_operator
from nirs4all.pipeline.dagml_bridge import _json_safe_params, _qualname
from tests._runner_guard import forbid_pipeline_runner


@dataclass
class _DataclassConfig:
    name: str = "dense"
    depth: int = 1
    seed: int | None = None


class _ConfiguredRidge(Ridge):
    def __init__(self, config: _DataclassConfig | None = None) -> None:
        super().__init__()
        self.config = config


@pytest.mark.parametrize("op, key", [
    (SelectFdr(), "score_func"),
    (SelectFdr(score_func=f_regression), "score_func"),
    (OneHotEncoder(), "dtype"),
    (OneHotEncoder(dtype=np.float32), "dtype"),
])
def test_transform_parameters_preserve_public_score_and_numeric_type_identity(op, key):
    params = json.loads(json.dumps(_json_safe_params(op), allow_nan=False))
    restored = route_operator("transform", _qualname(op), params)
    assert getattr(restored, key) is getattr(op, key)


@pytest.mark.parametrize("reference, invalid", [(f_classif, "builtins.eval"), (np.float64, "O"), (np.float32, "float256")])
def test_constructor_rejects_references_outside_declared_roles(reference, invalid):
    encoded = encode_constructor_value(reference)
    payload, = encoded.values()
    payload["value"] = invalid
    with pytest.raises(ValueError, match="Unknown"):
        decode_constructor_value(encoded)


@pytest.mark.parametrize("values", [
    np.arange(12, dtype=np.float32).reshape(4, 3).T,
    np.array([2**53 + 1, -(2**53 + 1)], dtype=np.int64),
    np.array([np.nan, np.inf, -np.inf]),
    np.array([[True], [False]]),
])
def test_numeric_constructor_arrays_keep_dtype_shape_and_values(values):
    encoded = encode_constructor_value({"dictionary": values, "plain": [[1, 2]]})
    restored = decode_constructor_value(json.loads(json.dumps(encoded, allow_nan=False)))
    np.testing.assert_array_equal(restored["dictionary"], values, strict=True)
    assert restored["plain"] == [[1, 2]]


@pytest.mark.parametrize("scalar", [np.int64, np.float32, np.bool_])
def test_constructor_scalar_uses_platform_independent_width(scalar):
    encoded = encode_constructor_value(scalar)
    payload, = encoded.values()
    assert payload["value"] == np.dtype(scalar).name
    assert decode_constructor_value(encoded) is scalar


@pytest.mark.parametrize("model", [
    StackingRegressor([("first", Ridge(2)), ("second", Ridge(3))], final_estimator=Ridge(0.2), cv=3),
    VotingRegressor([("first", Ridge(2)), ("second", Ridge(3))], weights=[1, 2]),
    Pipeline([("scale", StandardScaler()), ("model", Ridge(2))]),
    MultiOutputRegressor(Ridge(2)),
])
def test_nested_estimators_roundtrip_without_constructor_aliases(model):
    params = _json_safe_params(model)
    assert not any("__" in key for key in params)
    restored = route_operator("model", _qualname(model), params)
    assert type(restored) is type(model)
    assert restored.get_params(deep=False).keys() == model.get_params(deep=False).keys()
    X = np.random.default_rng(1).normal(size=(24, 5))
    y = np.column_stack([X[:, 0], X[:, 1]]) if isinstance(model, MultiOutputRegressor) else X[:, 0]
    np.testing.assert_allclose(restored.fit(X, y).predict(X), clone(model).fit(X, y).predict(X), rtol=0, atol=0)


def test_nested_sweep_uses_set_params_and_keeps_input_immutable():
    model = StackingRegressor([("base", Ridge())], final_estimator=Ridge(), cv=3)
    params = _json_safe_params(model)
    before = json.dumps(params, sort_keys=True)
    restored = route_operator("model", _qualname(model), params, variant_overrides={"final_estimator__alpha": 0.25})
    assert restored.final_estimator.alpha == 0.25
    assert model.final_estimator.alpha == 1
    assert json.dumps(params, sort_keys=True) == before


def test_plain_parameters_and_marker_like_user_mappings_are_preserved():
    plain = Ridge(alpha=2).get_params()
    assert _json_safe_params(Ridge(alpha=2)) == json.loads(json.dumps(plain))
    value = {"__nirs4all_constructor_component_v1__": {"kind": "component", "value": "sklearn.linear_model.Ridge"}}
    assert decode_constructor_value(json.loads(json.dumps(encode_constructor_value(value)))) == value
    assert decode_constructor_value("sklearn.linear_model.Ridge") == "sklearn.linear_model.Ridge"


def test_dataclass_constructor_parameter_roundtrips_as_its_runtime_type():
    config = _DataclassConfig(name="sparse", depth=2, seed=42)
    params = _json_safe_params(_ConfiguredRidge(config=config))
    restored = route_operator("model", _qualname(_ConfiguredRidge()), params)
    assert isinstance(restored.config, _DataclassConfig)
    assert restored.config == config


@pytest.mark.parametrize("classification, defaults", [(False, False), (True, False), (False, True)], ids=["False", "True", "sklearn-defaults"])
def test_public_stacking_executes_real_dag_and_captures_fitted_model(classification, defaults, monkeypatch, tmp_path):
    import nirs4all

    forbid_pipeline_runner(monkeypatch)
    X = np.random.default_rng(314159).normal(size=(48, 30))
    y = X[:, 0] * 2 - X[:, 1]
    model = StackingRegressor([("first", Ridge(1)), ("second", Ridge(2))], final_estimator=Ridge(0.2), cv=3)
    if defaults:
        model = StackingRegressor([("first", Ridge()), ("second", LinearRegression())])
    if classification:
        y = (y > np.median(y)).astype(int)
        model = StackingClassifier([("first", LogisticRegression(C=1)), ("second", LogisticRegression(C=2))], final_estimator=LogisticRegression(), cv=3)
    result = nirs4all.run([StandardScaler(), KFold(3, shuffle=True, random_state=42), model], (X, y),
                          workspace_path=tmp_path, verbose=0, save_charts=False, random_state=42)
    try:
        assert result.execution_engine == "dag-ml"
        assert result._dagml_score_set is not None
        assert result._dagml_refit_artifacts
        assert np.isfinite(result.cv_best_score)
        import joblib

        result.export_model(tmp_path / "stacking.joblib")
        fitted = joblib.load(tmp_path / "stacking.joblib")
        assert np.isfinite(fitted.predict(X)).all()
        chain = result.best["chain_id"]
    finally:
        result.close()


    fresh = X[[12, 3, 21, 4]].copy()
    ids = ["scan.12", "scan.3", "scan.21", "scan.4"]
    # Independent sklearn fit uses the SDK's dense feature precision.
    features = X.astype(np.float32)
    scaler = StandardScaler().fit(features)
    oracle = clone(model).fit(scaler.transform(features), y)
    expected = oracle.predict(scaler.transform(fresh.astype(np.float32)))

    def forbid_refit(*args, **kwargs):
        pytest.fail("Cold stacking replay invoked fit")

    for cls in (type(model), *(type(member) for _, member in model.estimators), StandardScaler):
        monkeypatch.setattr(cls, "fit", forbid_refit)
    with pytest.raises(ValueError, match="trust_host_state=True"):
        nirs4all.predict(data=fresh, chain_id=chain, workspace_path=tmp_path)
    replay = nirs4all.predict(
        data=fresh, sample_ids=ids, chain_id=chain, workspace_path=tmp_path, trust_host_state=True,
    )
    assert replay.sample_ids == ids
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("model, message", [
    (StackingRegressor([("base", Ridge())], final_estimator=Ridge(), cv="prefit"), "This Ridge instance is not fitted yet"),
    (StackingRegressor([("base", LogisticRegression())], final_estimator=Ridge(), cv=3), "The estimator LogisticRegression should be a regressor"),
], ids=["prefit without fitted models", "classifier in a regressor"])
def test_an_invalid_stacking_estimator_gives_the_error_of_scikit_learn(model, message, tmp_path):
    """As in 1.10.0, the fit starts and scikit-learn itself refuses the estimator."""
    from dag_ml import DagMlRuntimeError

    import nirs4all

    X = np.random.default_rng(42).normal(size=(24, 4))
    with pytest.raises(Exception, match=message):
        clone(model).fit(X, X[:, 0])
    with pytest.raises(DagMlRuntimeError, match=message):
        nirs4all.run([KFold(3), model], (X, X[:, 0]), workspace_path=tmp_path, verbose=0)
