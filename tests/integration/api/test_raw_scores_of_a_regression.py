"""The raw score set of a regression holds the scores of quantities only."""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import score_set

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


def _raw_names(result) -> set[str]:
    return {name.split(":", 1)[0] for report in score_set(result)["reports"] for name in report["metrics"]}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("recipe", RECIPES)
def test_a_regression_has_no_class_metric_in_its_raw_scores(recipe, tmp_path):
    result = nirs4all.run(RECIPES[recipe], (X, Y, {"train": 24}), verbose=0, save_charts=False, workspace_path=tmp_path)
    assert _raw_names(result) == {"mse", "rmse", "mae", "r2"}
    final = result.final
    truth, predicted = np.ravel(final["y_true"]), np.ravel(final["y_pred"])
    raw = [report["metrics"]["rmse"] for report in score_set(result)["reports"] if report["partition"] == "test" and report.get("fold_id") is None]
    assert any(value == pytest.approx(np.sqrt(np.mean((truth - predicted) ** 2)), rel=1e-12) for value in raw)


@pytest.mark.filterwarnings("ignore")
def test_a_classifier_keeps_its_class_metrics(tmp_path):
    result = nirs4all.run([FOLDS, {"model": LogisticRegression()}], (X, (Y > 0).astype(int), {"train": 24}), verbose=0, save_charts=False, workspace_path=tmp_path)
    assert "balanced_accuracy" in _raw_names(result)
