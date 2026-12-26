"""Host optimizer proposals with true DAG evaluation and isolated outer folds."""

import sys
from types import ModuleType

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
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
    with pytest.warns(UserWarning, match="the grid has 2 points and `n_trials` is 1"):
        _run(X, y, tmp_path, n_trials=1).close()


def test_each_trial_fits_once_when_all_fail(tmp_path, monkeypatch):
    X, y = _data()
    calls = []

    def fail_fit(self, *args, **kwargs):
        calls.append(self.n_components)
        raise RuntimeError(f"deliberate failure {len(calls)}")

    monkeypatch.setattr(PLSRegression, "fit", fail_fit)
    with pytest.raises(Exception, match="deliberate failure 1"):
        _run(X, y, tmp_path, n_trials=5)
    assert len(calls) == len(set(calls))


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
