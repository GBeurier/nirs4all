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


def test_a_filter_before_the_imputer_is_refused_by_its_name(tmp_path: Path) -> None:
    """A filter spreads an empty cell over its window. SDK 1.10.0 let it pass, and the imputer then filled five cells."""
    steps = [KFold(4), roles.SavitzkyGolay(window_length=5, polyorder=2), SimpleImputer(), Ridge()]
    with pytest.raises(ValueError, match=r"rows have missing values .*savitzky_golay.* put an imputer before this step"):
        nirs4all.run(steps, _data(), workspace_path=tmp_path / "ws", save_charts=False, verbose=0)


