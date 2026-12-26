"""Host optimizer proposals with true DAG evaluation and isolated outer folds."""

import json
import sys
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _data():
    rng = np.random.default_rng(234)
    X = rng.normal(size=(40, 6))
    return X, (X @ np.arange(1.0, 7.0) + rng.normal(scale=0.25, size=40))


def _run(X, y, tmp_path, *, sampler="grid", model_params=None, n_trials=2, approach="single", eval_mode="mean", splitter=None):
    import nirs4all

    return nirs4all.run(
        [StandardScaler(), splitter if splitter is not None else ShuffleSplit(2, test_size=0.25, random_state=42),
         {"model": PLSRegression(), "finetune_params": {
             "approach": approach, **({} if eval_mode is None else {"eval_mode": eval_mode}), "sampler": sampler, "verbose": 0, "seed": 42,
             "n_trials": n_trials, "model_params": model_params or {"n_components": [1, 2]},
         }}],
        (X, y), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )


def test_a_grid_larger_than_the_budget_gives_both_numbers(tmp_path):
    X, y = _data()
    with pytest.warns(UserWarning, match="2 combinations") as caught:
        _run(X, y, tmp_path, n_trials=1).close()
    assert sum("combinations" in str(item.message) for item in caught) == 1


def test_each_trial_fits_once_when_all_fail(tmp_path, monkeypatch):
    X, y = _data()
    calls = []

    def fail_fit(self, *args, **kwargs):
        calls.append(self.n_components)
        raise RuntimeError(f"deliberate failure {len(calls)}")

    monkeypatch.setattr(PLSRegression, "fit", fail_fit)
    with pytest.raises(Exception, match="deliberate failure 1"):
        _run(X, y, tmp_path, n_trials=5)
    assert sorted(calls) == [1, 2]


@pytest.mark.parametrize(("n_jobs", "random_state"), [(2, None), (2, 0), (1, None)])
def test_parallel_trials_ask_for_the_seed_of_the_model(tmp_path, n_jobs, random_state):
    """The trials are threads that share the NumPy generator."""
    from sklearn.ensemble import RandomForestRegressor

    import nirs4all

    X, y = _data()
    settings = {"sampler": "random", "seed": 7, "n_trials": 2, "n_jobs": n_jobs, "model_params": {"max_depth": ("int", 1, 3)}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nirs4all.run([KFold(2), {"model": RandomForestRegressor(3, random_state=random_state), "finetune_params": settings}],
                     (X, y), workspace_path=tmp_path, save_charts=False, verbose=0).close()
    assert any("RandomForestRegressor has no random_state" in str(item.message) for item in caught) == (n_jobs == 2 and random_state is None)


@pytest.mark.parametrize("before", [[], [StandardScaler()]])
@pytest.mark.parametrize("name", ["SNV", "FirstDerivative"])
def test_a_search_behind_a_methods_step_fits_that_step_in_each_inner_fold(tmp_path, monkeypatch, before, name):
    """The search gets the rows of the final model, not the source, and no state of its validation rows."""
    from sklearn.base import BaseEstimator, TransformerMixin

    import nirs4all

    roles = pytest.importorskip("n4m.roles")

    class HostStep(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.role_ = getattr(roles, name)().fit(X, y)
            return self

        def transform(self, X):
            return self.role_.transform(X)

    module = ModuleType("host_step_of_methods")
    HostStep.__module__, HostStep.__qualname__ = module.__name__, "HostStep"
    module.HostStep = HostStep
    monkeypatch.setitem(sys.modules, module.__name__, module)
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(60, 50)), axis=1) + 5
    y = X[:, 10] - X[:, 30]

    def score(step):
        search = {"n_trials": 3, "sampler": "tpe", "seed": 42, "model_params": {"alpha": ("float", 0.001, 5.0)}}
        with nirs4all.run([*before, step, KFold(3), {"model": Ridge(), "finetune_params": search}], (X, y),
                          workspace_path=tmp_path / type(step).__name__, save_charts=False, verbose=0) as result:
            return result.cv_best_score

    assert score(getattr(roles, name)()) == pytest.approx(score(HostStep()), abs=1e-6)
