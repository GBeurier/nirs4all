"""The scores of a regression are those of quantities only."""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import numbers

rng = np.random.default_rng(0)
X = rng.normal(size=(30, 8)).cumsum(1)
Y = X[:, 5] * 0.4 + rng.normal(size=30) * 0.2
FOLDS = KFold(3)
PLS = {"model": PLSRegression(n_components=2)}
RECIPES = {
    "one model": [FOLDS, PLS],
    "Methods": [FOLDS, {"model": roles.PLSRegression(n_components=2)}],
    "parameter sweep": [FOLDS, {**PLS, "param": "n_components", "_range_": [1, 3, 1]}],
    "operator sweep": [FOLDS, {"_or_": [StandardScaler(), roles.SNV()]}, PLS],
    "stack": [FOLDS, {"branch": [[PLS], [StandardScaler(), {"model": Ridge()}]]}, {"merge": "predictions"}, {"model": Ridge()}],
    "no splitter": [PLS],
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("recipe", RECIPES)
def test_a_regression_has_no_class_metric_in_its_scores(recipe, tmp_path):
    result = nirs4all.run(RECIPES[recipe], (X, Y, {"train": 24}), verbose=0, save_charts=False, workspace_path=tmp_path)
    scores = result.models.filter(role=["candidate", "input"]).scores()
    names = set(scores["metric"])
    assert {"mse", "rmse", "mae", "r2"} <= names and not {"accuracy", "balanced_accuracy", "f1", "f1_macro"} & names
    final = result.best
    truth, predicted = np.ravel(final.predictions("test").measured), numbers(final.predictions("test").predicted)
    assert final.score("test.rmse") == pytest.approx(np.sqrt(np.mean((truth - predicted) ** 2)), rel=1e-12)


@pytest.mark.filterwarnings("ignore")
def test_a_classifier_keeps_its_class_metrics(tmp_path):
    labels = (Y > 0).astype(int)
    result = nirs4all.run([FOLDS, {"model": LogisticRegression()}], (X, labels, {"train": 24}), verbose=0, save_charts=False, workspace_path=tmp_path)
    predicted = LogisticRegression().fit(X[:24], labels[:24]).predict(X[24:])
    assert result.best.score("test.balanced_accuracy") == pytest.approx(balanced_accuracy_score(labels[24:], predicted))
