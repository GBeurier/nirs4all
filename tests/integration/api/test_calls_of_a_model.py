"""How often Core calls a model of Python, and what it leaves behind."""

import random
import subprocess
import sys

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.model_selection import KFold

import nirs4all

RNG = np.random.default_rng(61)
X = RNG.normal(size=(30, 6))
Y = X[:, 0] - X[:, 3] + 0.1 * RNG.normal(size=30)
QUIET = {"verbose": 0, "save_charts": False, "random_state": 0}
CALLS: list[tuple[str, int]] = []


class Centered(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        CALLS.append(("scaler", len(X)))
        self.mean_ = np.mean(X, axis=0)
        return self

    def transform(self, X):
        return X - self.mean_


class Counted(Ridge):
    def fit(self, X, y, sample_weight=None):
        CALLS.append(("model", len(X)))
        return super().fit(X, y, sample_weight)


@pytest.mark.parametrize("model", [Counted(), roles.PLSRegression(n_components=2)])
def test_each_step_of_python_fits_once_for_each_fold_and_never_in_a_prediction(tmp_path, model):
    CALLS.clear()
    result = nirs4all.run([KFold(3), roles.SNV(), Centered(), {"model": model}], (X, Y), workspace_path=tmp_path, **QUIET)
    once = [("scaler", 20)] * 3 + [("scaler", 30)] + ([("model", 20)] * 3 + [("model", 30)] if isinstance(model, Counted) else [])
    assert sorted(CALLS) == sorted(once)
    file = result.export(tmp_path / "model.n4a")
    CALLS.clear()
    np.testing.assert_allclose(nirs4all.predict(file, X[:4]).predicted, result.best.predictions("train").predicted[:4], atol=1e-9)
    assert CALLS == []


class Broken(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.fitted_ = len(X)
        return self

    def predict(self, X):
        if len(X) == 4:
            CALLS.append(("predict", len(X)))
            raise FloatingPointError("the lamp is off")
        return np.zeros(len(X))


def test_the_error_of_a_prediction_comes_after_one_attempt(tmp_path):
    result = nirs4all.run([KFold(3), {"model": Broken()}], (X, Y), workspace_path=tmp_path, **QUIET)
    CALLS.clear()
    with pytest.raises(Exception, match="the lamp is off"):
        nirs4all.predict(result.export(tmp_path / "model.n4a"), X[:4])
    assert CALLS == [("predict", 4)]


class Draws(Ridge):
    """A model that draws from the global generators, and that fails with a large `alpha`."""

    def fit(self, X, y, sample_weight=None):
        random.random(), np.random.random()
        if self.alpha > 1:
            raise ValueError("too large")
        return super().fit(X, y)


@pytest.mark.filterwarnings("ignore")
def test_a_failing_candidate_leaves_the_global_generators_as_they_were(tmp_path):
    random.seed(7), np.random.seed(7)
    expected = random.random(), np.random.random()
    random.seed(7), np.random.seed(7)
    result = nirs4all.run([KFold(3), {"model": {"_or_": [Draws(alpha=10.0), Draws(alpha=0.1)]}}], (X, Y), workspace_path=tmp_path, **QUIET)
    assert any("too large" in text for text in result.warnings) and result.best.refitted
    assert (random.random(), np.random.random()) == expected


def test_a_classifier_of_numbers_without_probabilities_explains_its_number_with_a_warning(tmp_path):
    codes = np.arange(36) % 3
    x = np.eye(3, 4)[codes] * 2 + np.random.default_rng(61).normal(size=(36, 4))
    y = np.array([10, 20, 40])[codes]
    file = nirs4all.run([KFold(3), {"model": RidgeClassifier()}], (x, y), workspace_path=tmp_path, **QUIET).export(tmp_path / "model.n4a")
    with pytest.warns(UserWarning, match="number of the predicted class"):
        explained = nirs4all.explain(file, x[:6], method="permutation", verbose=0, plots_visible=False, visualizations=[])
    predicted = RidgeClassifier().fit(x, y).predict(x[:6])
    np.testing.assert_allclose(np.sum(explained.values, axis=1) + np.ravel(explained.base_value), predicted, atol=1e-6)


def test_threads_can_import_the_package_at_the_same_time():
    program = """
import importlib, threading
names = ["nirs4all", "nirs4all.data.config", "nirs4all.api", "nirs4all._workspace"]
start, failed = threading.Barrier(len(names)), []
def load(name):
    start.wait()
    try:
        importlib.import_module(name)
    except BaseException as error:
        failed.append(f"{name}: {error!r}")
threads = [threading.Thread(target=load, args=(name,)) for name in names]
[thread.start() for thread in threads], [thread.join() for thread in threads]
from nirs4all import predict, run
from nirs4all.data.config import DatasetConfigs
assert not failed and callable(run) and callable(predict) and isinstance(DatasetConfigs, type), failed
"""
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=False, timeout=100)
    assert done.returncode == 0, done.stderr
