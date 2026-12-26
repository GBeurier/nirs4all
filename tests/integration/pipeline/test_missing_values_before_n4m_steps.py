"""A Python imputer fills empty cells before n4m steps. The expected values are those of scikit-learn and NumPy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

import nirs4all

pytestmark = pytest.mark.sklearn


def _data(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 30)).cumsum(axis=1) + 5
    y = X[:, 3] + rng.normal(scale=0.1, size=40)
    X[4, 7] = X[21, 2] = np.nan
    return X, y


def _snv(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


def _by_hand(model: Any, X: np.ndarray, y: np.ndarray) -> Any:
    return make_pipeline(SimpleImputer(), FunctionTransformer(_snv), model).fit(X, y)


@pytest.mark.parametrize("model", [Ridge(), PLSRegression(3)])
def test_an_imputer_before_an_n4m_step_trains_and_predicts(model: Any, tmp_path: Path) -> None:
    X, y = _data()
    held_out = cross_val_predict(_by_hand(model, X, y), X, y, cv=KFold(4)).ravel()
    with nirs4all.run([KFold(4), SimpleImputer(), roles.SNV(), model], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-4)
        result.export(tmp_path / "model.n4a")
    new, _ = _data(1)
    predicted = np.ravel(nirs4all.predict(tmp_path / "model.n4a", new).y_pred)
    np.testing.assert_allclose(predicted, np.ravel(_by_hand(model, X, y).predict(new)), rtol=1e-4)


def test_an_imputer_can_fill_what_a_filter_leaves_empty(tmp_path: Path) -> None:
    from scipy.signal import savgol_filter

    X, y = _data()
    weights = savgol_filter(np.eye(X.shape[1]), 5, 2, axis=1, mode="mirror")
    smoothed = np.nan_to_num(X) @ weights
    smoothed[np.isnan(X).astype(float) @ (np.abs(weights) > 1e-12) > 0] = np.nan
    held_out = cross_val_predict(make_pipeline(SimpleImputer(), Ridge()), smoothed, y, cv=KFold(4))
    steps = [{"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": {"window_length": 5, "polyorder": 2}}, SimpleImputer(), KFold(4), Ridge()]
    with nirs4all.run(steps, (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-5)


