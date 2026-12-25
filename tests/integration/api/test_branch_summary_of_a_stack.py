"""The branch summary of a stack: scikit-learn gives the expected scores."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.visualization import PredictionAnalyzer

pytestmark = pytest.mark.sklearn


def test_the_branch_summary_holds_the_final_model_of_the_stack(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8))
    y = X[:, 0] - X[:, 1] + 0.3 * rng.normal(size=60)
    recipe = [KFold(3), {"branch": {"pls": [PLSRegression(2)], "ridge": [Ridge()]}}, {"merge": "predictions"}, Ridge()]
    with nirs4all.run(recipe, (X, y, {"train": 48}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        analyzer = PredictionAnalyzer(result.predictions)
        for scope in ("cv", "all"):
            summary = analyzer.branch_summary(metrics=["rmse"], score_scope=scope).set_index("branch_name")
            assert sorted(summary.index) == ["no_branch", "pls", "ridge"]
            analyzer.plot_branch_comparison(score_scope=scope)
        empty = analyzer.plot_branch_comparison(display_partition="val")
    folds = [Ridge().fit(X[train], y[train]).predict(X[48:]) for train, _ in KFold(3).split(X[:48])]
    models = [*folds, np.mean(folds, axis=0), Ridge().fit(X[:48], y[:48]).predict(X[48:])]
    assert summary.loc["ridge", "rmse_min"] == pytest.approx(min(np.sqrt(np.mean((predicted - y[48:]) ** 2)) for predicted in models), rel=1e-3)
    assert empty.axes[0].texts[0].get_text() == "No rmse of the 'val' partition with score_scope='refit'"
    plt.close("all")
