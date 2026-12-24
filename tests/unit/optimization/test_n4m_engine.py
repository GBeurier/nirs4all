"""Unit tests for the native (n4m / libn4m) finetuning engine.

Skipped when the native optimizer is not installed
(``from n4m.model_selection.optimizer import Optimizer`` fails).
"""

from __future__ import annotations

import numpy as np
import pytest

from nirs4all.optimization.n4m_engine import N4MFinetuneManager
from nirs4all.pipeline.dagml.host_finetune import validate_host_finetune

pytestmark = pytest.mark.skipif(
    not N4MFinetuneManager().is_available,
    reason="native n4m optimizer not available",
)


class _StubController:
    """Minimal controller implementing the finetune hook contract."""

    def __init__(self):
        self.seen_params = []

    def _get_model_instance(self, dataset, model_config, force_params=None):
        from sklearn.cross_decomposition import PLSRegression

        self.seen_params.append(dict(force_params or {}))
        return PLSRegression(**(force_params or {}))

    def _prepare_data(self, X, y, context):
        return np.asarray(X, float), np.asarray(y, float).ravel()

    def _train_model(self, model, X_tr, y_tr, X_val, y_val, **kw):
        model.fit(X_tr, y_tr)
        return model

    def _evaluate_model(self, model, X_val, y_val, metric=None, direction="minimize"):
        from sklearn.metrics import mean_squared_error

        return float(np.sqrt(mean_squared_error(y_val, model.predict(X_val))))


class _StubDataset:
    task_type = "regression"


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 12))
    # y depends on a few features so PLS n_components matters
    y = X[:, :4] @ np.array([2.0, -1.0, 0.5, 1.5]) + 0.1 * rng.standard_normal(80)
    from sklearn.model_selection import KFold

    folds = list(KFold(4, shuffle=True, random_state=1).split(X))
    return X, y, folds


def _run(engine, data, ft):
    X, y, folds = data
    return engine.finetune(_StubDataset(), {"model": None}, X, y, None, None, folds, dict(ft, engine="n4m"), None, _StubController())


def test_grouped_tpe_finds_best(data):
    res = _run(N4MFinetuneManager(), data, {"n_trials": 20, "sampler": "tpe", "approach": "grouped", "seed": 3, "metric": "rmse", "model_params": {"n_components": ("int", 1, 10)}})
    assert "n_components" in res.best_params
    assert 1 <= res.best_params["n_components"] <= 10
    assert res.best_value >= 0.0
    assert res.n_trials == 20
    assert len(res.trials) == 20


def test_determinism(data):
    ft = {"n_trials": 12, "sampler": "tpe", "approach": "grouped", "seed": 7, "metric": "rmse", "model_params": {"n_components": ("int", 1, 10)}}
    a = _run(N4MFinetuneManager(), data, ft).best_params
    b = _run(N4MFinetuneManager(), data, ft).best_params
    assert a == b


@pytest.mark.parametrize("sampler", ["random", "sobol", "lhs", "cmaes", "ga", "pso", "gp_ei", "ternary"])
def test_all_samplers_run(data, sampler):
    res = _run(N4MFinetuneManager(), data, {"n_trials": 10, "sampler": sampler, "approach": "grouped", "seed": 1, "metric": "rmse", "model_params": {"n_components": ("int", 1, 8)}})
    assert 1 <= res.best_params["n_components"] <= 8


def test_grid_sampler_runs_or_fails_closed_by_native_capability(data):
    manager = N4MFinetuneManager()
    ft = {
        "n_trials": 2,
        "sampler": "grid",
        "approach": "grouped",
        "seed": 1,
        "metric": "rmse",
        "model_params": {"n_components": [1, 2]},
    }

    try:
        manager._native_sampler("grid")
    except NotImplementedError:
        with pytest.raises(NotImplementedError, match="Sampler.GRID.*to use Optuna"):
            _run(manager, data, ft)
        with pytest.raises(NotImplementedError, match="Sampler.GRID"):  # Before the run, not in its first fit.
            validate_host_finetune({**ft, "engine": "n4m"})
        return

    res = _run(manager, data, ft)
    assert res.n_trials == 2
    assert res.best_params["n_components"] in {1, 2}


@pytest.mark.parametrize("pruner", ["median", "successive_halving", "hyperband", "racing"])
def test_pruners_run(data, pruner):
    res = _run(N4MFinetuneManager(), data, {"n_trials": 15, "sampler": "tpe", "pruner": pruner, "approach": "grouped", "seed": 1, "metric": "rmse", "model_params": {"n_components": ("int", 1, 8)}})
    assert res.n_trials == 15
    assert res.n_pruned >= 0


def test_single_holdout(data):
    res = _run(N4MFinetuneManager(), data, {"n_trials": 8, "sampler": "tpe", "approach": "single", "seed": 1, "metric": "rmse", "model_params": {"n_components": ("int", 1, 8)}})
    assert 1 <= res.best_params["n_components"] <= 8


def test_matches_optuna_optimum(data):
    """On a clean problem the native TPE should reach the same integer optimum."""
    from nirs4all.optimization.optuna import OptunaManager

    X, y, folds = data
    ft = {"n_trials": 30, "sampler": "tpe", "approach": "grouped", "seed": 5, "metric": "rmse", "model_params": {"n_components": ("int", 1, 10)}}
    n4m = _run(N4MFinetuneManager(), data, ft)
    opt = OptunaManager().finetune(_StubDataset(), model_config={"model": None}, X_train=X, y_train=y, X_test=None, y_test=None, folds=folds, finetune_params=dict(ft), context=None, controller=_StubController())
    assert n4m.best_params["n_components"] == opt.best_params["n_components"]


def test_aggregate_direction():
    m = N4MFinetuneManager()
    assert m._aggregate([0.2, 0.9, 0.5], "best", "maximize") == 0.9
    assert m._aggregate([0.2, 0.9, 0.5], "best", "minimize") == 0.2
    assert m._aggregate([float("inf"), 0.5], "best", "maximize") == 0.5
    assert m._aggregate([], "best", "maximize") == float("-inf")
    assert m._aggregate([], "best", "minimize") == float("inf")


def test_conditional_when_clause(data):
    """A `when` clause makes an attribute active only for a chosen sibling label —
    the object__attribute conditional case (operators/attributes in the space)."""
    X, y, folds = data

    class SVRCtl(_StubController):
        def _get_model_instance(self, dataset, model_config, force_params=None):
            from sklearn.svm import SVR

            fp = dict(force_params or {})
            self.seen_params.append(fp)
            return SVR(**fp)

    ctl = SVRCtl()
    N4MFinetuneManager().finetune(
        _StubDataset(),
        {"model": None},
        X,
        y,
        None,
        None,
        folds,
        {
            "engine": "n4m",
            "n_trials": 20,
            "sampler": "tpe",
            "approach": "grouped",
            "seed": 1,
            "metric": "rmse",
            "model_params": {
                "kernel": ["linear", "rbf"],
                "gamma": {"type": "float_log", "min": 1e-4, "max": 1e1, "when": {"kernel": "rbf"}},
            },
        },
        None,
        ctl,
    )
    saw_linear, saw_rbf_gamma = False, False
    for fp in ctl.seen_params:
        if fp.get("kernel") == "linear":
            assert "gamma" not in fp  # inactive attribute must not reach the model
            saw_linear = True
        elif fp.get("kernel") == "rbf" and "gamma" in fp:
            saw_rbf_gamma = True
    assert saw_linear and saw_rbf_gamma


def test_nested_static_unflatten(data):
    """A static nested value alongside a sampled sibling stays correctly nested."""
    X, y, folds = data

    class Ctl(_StubController):
        def _get_model_instance(self, dataset, model_config, force_params=None):
            self.seen_params.append(dict(force_params or {}))

            class _M:
                def fit(self, *a):
                    return self

                def predict(self, X):
                    return np.zeros(len(X))

            return _M()

    ctl = Ctl()
    N4MFinetuneManager().finetune(
        _StubDataset(),
        {"model": None},
        X,
        y,
        None,
        None,
        folds,
        {"engine": "n4m", "n_trials": 3, "sampler": "random", "approach": "grouped", "seed": 1, "metric": "rmse", "model_params": {"n_components": ("int", 1, 5), "cfg": {"mode": "fast"}}},
        None,
        ctl,
    )
    assert all(p.get("cfg") == {"mode": "fast"} for p in ctl.seen_params)
    assert all("cfg__mode" not in p for p in ctl.seen_params)


def test_sorted_tuple_rejected(data):
    with pytest.raises(NotImplementedError):
        _run(N4MFinetuneManager(), data, {"n_trials": 2, "sampler": "random", "approach": "grouped", "seed": 1, "model_params": {"a": {"type": "sorted_tuple", "length": 3, "min": 0, "max": 1}}})


def test_seed_none_ok(data):
    res = _run(N4MFinetuneManager(), data, {"n_trials": 5, "sampler": "tpe", "approach": "grouped", "seed": None, "metric": "rmse", "model_params": {"n_components": ("int", 1, 8)}})
    assert res.n_trials == 5


def test_operator_choice_with_conditional_gating(data):
    """Choose operators (scaler + estimator) AND tune per-operator params
    conditionally — the "operators in the search space" case. Assert conditional
    attributes never leak across the chosen operator."""
    from sklearn.base import clone
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    X, y, folds = data

    class PipeCtl:
        def __init__(self):
            self.trials = []

        def _get_model_instance(self, dataset, model_config, force_params=None):
            m = clone(model_config["model"])
            if force_params:
                m.set_params(**force_params)
            self.trials.append(dict(force_params or {}))
            return m

        def _prepare_data(self, X, y, context):
            return np.asarray(X, float), np.asarray(y, float).ravel()

        def _train_model(self, m, X_tr, y_tr, X_val, y_val, **kw):
            m.fit(X_tr, y_tr)
            return m

        def _evaluate_model(self, m, X_val, y_val, metric=None, direction="minimize"):
            from sklearn.metrics import mean_squared_error

            return float(np.sqrt(mean_squared_error(y_val, m.predict(X_val))))

    base = Pipeline([("scale", StandardScaler()), ("est", PLSRegression())])
    ctl = PipeCtl()
    res = N4MFinetuneManager().finetune(
        _StubDataset(),
        {"model": base},
        X,
        y,
        None,
        None,
        folds,
        {
            "engine": "n4m",
            "n_trials": 30,
            "sampler": "tpe",
            "approach": "grouped",
            "seed": 3,
            "metric": "rmse",
            "model_params": {
                "scale": {"type": "categorical", "options": {"std": StandardScaler(), "mm": MinMaxScaler()}},
                "est": {"type": "categorical", "options": {"pls": PLSRegression(), "ridge": Ridge()}},
                "est__n_components": {"type": "int", "min": 1, "max": 6, "when": {"est": "pls"}},
                "est__alpha": {"type": "float_log", "min": 1e-4, "max": 1e2, "when": {"est": "ridge"}},
            },
        },
        None,
        ctl,
    )
    # both operators explored, and no conditional attribute leaked across the choice
    ests = {type(t.get("est")).__name__ for t in ctl.trials}
    assert ests == {"PLSRegression", "Ridge"}
    assert {type(t.get("scale")).__name__ for t in ctl.trials} == {"StandardScaler", "MinMaxScaler"}
    for t in ctl.trials:
        if isinstance(t.get("est"), PLSRegression):
            assert "est__alpha" not in t
        elif isinstance(t.get("est"), Ridge):
            assert "est__n_components" not in t
    # best_params picks one estimator + only ITS param (set_params addressing stays flat)
    assert type(res.best_params["est"]).__name__ in ("PLSRegression", "Ridge")
    if isinstance(res.best_params["est"], Ridge):
        assert "est__alpha" in res.best_params and "est__n_components" not in res.best_params


def test_options_without_explicit_type(data):
    """`{"options": {...}}` with no explicit 'type' is still a sampled categorical."""
    from sklearn.linear_model import Ridge

    class RidgeCtl(_StubController):
        def _get_model_instance(self, dataset, model_config, force_params=None):
            fp = dict(force_params or {})
            self.seen.append(fp) if hasattr(self, "seen") else None
            m = fp.pop("est", Ridge())
            return m

    X, y, folds = data
    res = N4MFinetuneManager().finetune(
        _StubDataset(),
        {"model": None},
        X,
        y,
        None,
        None,
        folds,
        {"engine": "n4m", "n_trials": 8, "sampler": "random", "approach": "grouped", "seed": 1, "metric": "rmse", "model_params": {"est": {"options": {"a": Ridge(alpha=0.1), "b": Ridge(alpha=1.0)}}}},
        None,
        RidgeCtl(),
    )
    # 'est' was sampled (an operator), not treated as a static value
    assert type(res.best_params["est"]).__name__ == "Ridge"


def test_bad_option_names_raise(data):
    with pytest.raises(ValueError):
        _run(N4MFinetuneManager(), data, {"n_trials": 2, "sampler": "random", "approach": "grouped", "seed": 1, "model_params": {"est": {"type": "categorical", "options": {1: "a", "1": "b"}}}})


def test_empty_when_raises(data):
    with pytest.raises(ValueError):
        _run(N4MFinetuneManager(), data, {"n_trials": 2, "sampler": "random", "approach": "grouped", "seed": 1, "model_params": {"k": ["x", "y"], "z": {"type": "int", "min": 1, "max": 3, "when": {"k": []}}}})


def test_categorical_and_log_dsl(data):
    """Categorical + float_log axes compile and resolve to real Python values."""
    X, y, folds = data

    class RidgeCtl(_StubController):
        def _get_model_instance(self, dataset, model_config, force_params=None):
            from sklearn.linear_model import Ridge

            self.seen_params.append(dict(force_params or {}))
            return Ridge(**(force_params or {}))

    res = N4MFinetuneManager().finetune(
        _StubDataset(),
        {"model": None},
        X,
        y,
        None,
        None,
        folds,
        {"engine": "n4m", "n_trials": 10, "sampler": "tpe", "approach": "grouped", "seed": 1, "metric": "rmse", "model_params": {"alpha": ("float_log", 1e-3, 1e2), "fit_intercept": [True, False]}},
        None,
        RidgeCtl(),
    )
    assert isinstance(res.best_params["alpha"], float)
    assert isinstance(res.best_params["fit_intercept"], bool)
    assert 1e-3 <= res.best_params["alpha"] <= 1e2
