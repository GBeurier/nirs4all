"""The operators of a program: functions, and the controller of another library."""

import json
import pickle
import subprocess
import sys

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.hosts import controllers
from tests._core_reads import numbers

rng = np.random.default_rng(2)
X = rng.normal(size=(40, 5))
Y = X @ np.arange(5.0) + 1


class Line:
    """A model of a library without `fit` and `predict`."""

    def __init__(self, alpha):
        self.alpha = alpha

    def learn(self, x, y):
        return np.linalg.solve(x.T @ x + self.alpha * np.eye(x.shape[1]), x.T @ y)


class LineRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.coef_ = Line(self.alpha).learn(X, y)
        return self

    def predict(self, X):
        return X @ self.coef_


@pytest.fixture(autouse=True)
def _own_controllers(monkeypatch):
    monkeypatch.setattr(controllers, "REGISTERED", controllers.REGISTERED)
    before = list(controllers.REGISTERED)
    yield
    controllers.REGISTERED[:] = before


class LineController:
    @staticmethod
    def matches(operator):
        return isinstance(operator, Line) or operator is Line

    @staticmethod
    def make(operator):
        return LineRegressor if operator is Line else LineRegressor(operator.alpha)


def run(*steps, **options):
    return nirs4all.run([KFold(4), *steps], (X, Y), verbose=0, save_artifacts=False, **options)


def expected(alpha):
    return Ridge(alpha, fit_intercept=False).fit(X, Y).predict(X)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_registered_controller_runs_the_objects_of_a_library(tmp_path, n_jobs):
    with pytest.raises(nirs4all.UnsupportedRecipe, match="register_controller"):
        run({"model": Line(3.0)})
    assert nirs4all.register_controller(LineController) is LineController
    result = run({"model": {"_or_": [Line(3.0), Line(3000.0)]}}, n_jobs=n_jobs)
    np.testing.assert_allclose(numbers(result.predict(X).predicted), expected(3.0), rtol=1e-9)
    path = result.export(tmp_path / "line.n4a")
    controllers.REGISTERED.clear()  # The file holds the estimator.
    np.testing.assert_allclose(numbers(nirs4all.predict(path, X).predicted), expected(3.0), rtol=1e-9)


def test_a_class_with_its_parameters():
    nirs4all.register_controller(LineController())
    nirs4all.register_controller(LineController())
    assert len([own for own in controllers.REGISTERED if isinstance(own, LineController)]) == 1
    np.testing.assert_allclose(numbers(run({"model": Line, "params": {"alpha": 7.0}}).predict(X).predicted), expected(7.0), rtol=1e-9)


def test_a_full_member_answers_the_calls_of_core():
    class Member(nirs4all.hosts.SklearnHost):
        called = 0

        def owns(self, operator):
            return operator is Ridge or isinstance(operator, Ridge)

        def __call__(self, *call):
            type(self).called += 1
            return super().__call__(*call)

    nirs4all.register_controller(Member)
    run(Ridge())
    assert Member.called > 0


def test_something_else_is_refused():
    with pytest.raises(TypeError, match="matches"):
        nirs4all.register_controller(object)


def learn(x, y, params):
    return np.linalg.solve(x.T @ x + params["alpha"] * np.eye(x.shape[1]), x.T @ y)


def test_functions_are_an_operator(tmp_path):
    center = nirs4all.controller({"fit": lambda x, y, params: x.mean(axis=0), "transform": lambda state, x: x - state})
    alone = nirs4all.run([center], X, verbose=0, save_artifacts=False)
    np.testing.assert_allclose(alone.transformed[0].values, X - X.mean(axis=0), atol=1e-12)
    line = nirs4all.controller({"fit": learn, "predict": lambda state, x: x @ state, "params": {"alpha": 3.0}})
    result = run(line)
    np.testing.assert_allclose(numbers(result.predict(X).predicted), expected(3.0), rtol=1e-9)
    path = result.export(tmp_path / "functions.n4a")
    np.save(tmp_path / "x.npy", X)
    code = f"import json, numpy, nirs4all; print(json.dumps(nirs4all.predict({str(path)!r}, numpy.load({str(tmp_path / 'x.npy')!r})).predicted.ravel().tolist()))"
    answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    np.testing.assert_allclose(json.loads(answer.stdout.splitlines()[-1]), expected(3.0), rtol=1e-9)
    pickle.dumps(nirs4all.controller({"fit": learn, "transform": np.dot}))


def test_functions_of_a_classifier():
    def frequencies(x, y, params):
        return np.array([x[y == value].mean(axis=0) for value in np.unique(y)])

    def near(state, x):
        weights = np.exp(-((x[:, None] - state[None]) ** 2).sum(axis=2))
        return weights / weights.sum(axis=1, keepdims=True)

    kind = np.where(Y > 1, "high", "low")
    model = nirs4all.controller({"fit": frequencies, "predict_proba": near, "task": "classification"})
    result = nirs4all.run([KFold(4), model], (X, kind), verbose=0, save_artifacts=False)
    answer = np.array(["high", "low"])[near(frequencies(X, kind, {}), X).argmax(axis=1)]
    np.testing.assert_array_equal(numbers(result.predict(X).predicted), answer)


@pytest.mark.parametrize(("functions", "text"), [({"fit": learn}, "needs `predict`"), ({"predict": learn, "score": learn}, "score"), ({"predict": learn, "task": "ranking"}, "ranking")])
def test_wrong_functions_are_refused(functions, text):
    with pytest.raises(ValueError, match=text):
        nirs4all.controller(functions)
