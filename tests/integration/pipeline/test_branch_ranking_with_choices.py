"""Branches with their own model are ranked by the best variant of each branch."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

import nirs4all

pytestmark = pytest.mark.sklearn

TRAIN = 64


@pytest.mark.parametrize("branches", [
    {"a": [StandardScaler(), PLSRegression(5)], "b": [{"_or_": [StandardScaler(), Normalizer()]}, PLSRegression(2)]},
    {"a": [{"_or_": [Normalizer(), StandardScaler()]}, PLSRegression(5)], "b": [StandardScaler(), PLSRegression(2)]},
], ids=["choice-in-the-loser", "choice-in-the-winner"])
def test_a_choice_inside_a_branch_keeps_the_best_branch(branches: dict[str, Any], tmp_path) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 14)) * np.geomspace(1, 5, 14) + 4
    y = x[:, :5].sum(axis=1) + rng.normal(scale=0.1, size=80)
    folds = KFold(3)
    model = make_pipeline(StandardScaler(), PLSRegression(5))
    held_out = np.concatenate([np.ravel(model.fit(x[fit], y[fit]).predict(x[rows])) for fit, rows in folds.split(x[:TRAIN])])
    with nirs4all.run([folds, {"branch": branches}], (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path / "workspace",
                      save_charts=False, verbose=0) as result:
        assert result.best["branch_name"] == "a"
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y[:TRAIN]) ** 2)), abs=1e-5)
        archive = result.export(tmp_path / "best.n4a")
    expected = model.fit(x[:TRAIN], y[:TRAIN]).predict(x[TRAIN:])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[TRAIN:], verbose=0).y_pred), np.ravel(expected), rtol=1e-5, atol=1e-5)
