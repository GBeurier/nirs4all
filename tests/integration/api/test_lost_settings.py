"""A setting that the user writes is used in every place of a recipe, or a message names it. The referee is the computation by hand."""

import copy
import warnings

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

import nirs4all

_RNG = np.random.default_rng(0)
X = _RNG.normal(size=(60, 6))
Y = X**3 @ np.array([1.0, -0.6, 0.4, 0.2, 0.1, -0.1]) * 0.3 + 0.1 * _RNG.normal(size=60) + 5


def _by_hand(*steps):
    """RMSECV of the very objects of the user: copies, no clone from the constructor."""
    predicted = np.empty(len(Y))
    for train, test in KFold(3).split(X):
        fitted, held_out = X[train], X[test]
        *transformers, model = copy.deepcopy(steps)
        for step in transformers:
            fitted, held_out = step.fit(fitted, Y[train]).transform(fitted), step.transform(held_out)
        predicted[test] = np.ravel(model.fit(fitted, Y[train]).predict(held_out))
    return float(np.sqrt(np.mean((predicted - Y) ** 2)))


def _run(recipe, tmp_path, data=(X, Y)):
    return nirs4all.run(recipe, data, verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "ws")


@pytest.mark.parametrize("place", ["alone", "pipeline", "choice", "retrain"])
def test_one_column_is_not_all_columns(tmp_path, place):
    forest = RandomForestRegressor(n_estimators=10, max_features=1, random_state=0)
    step = {"alone": forest, "pipeline": make_pipeline(forest), "choice": {"_or_": [forest]}, "retrain": forest}[place]
    with _run([KFold(3), step], tmp_path) as result:
        score = result.cv_best_score
        if place == "retrain":
            path = result.export(tmp_path / "model.n4a")
    if place == "retrain":
        with nirs4all.retrain(path, (X, Y), verbose=0, save_charts=False) as again:
            score = again.cv_best_score
    assert score == pytest.approx(_by_hand(forest), rel=1e-6)
