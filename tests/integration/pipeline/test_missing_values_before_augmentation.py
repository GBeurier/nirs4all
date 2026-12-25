"""Missing values in a step before a sample augmentation. The expected values are those of scikit-learn and SciPy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all

pytestmark = pytest.mark.sklearn


class Brighter(TransformerMixin, BaseEstimator):
    """A sample augmenter without a random draw."""

    def fit(self, X: Any, y: Any = None) -> Brighter:  # noqa: ARG002 - scikit-learn signature
        return self

    def transform(self, X: Any) -> Any:
        return np.asarray(X) * 1.25


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 30)).cumsum(axis=1) + 5
    y = X[:, 3] + rng.normal(scale=0.1, size=40)
    X[4, 12] = X[21, 15] = np.nan
    return X, y


def _steps(model: Any) -> list[Any]:
    return [KFold(4), roles.SavitzkyGolay(window_length=5, polyorder=2, mode="interp"), {"sample_augmentation": {"transformers": [Brighter()], "count": 1}}, model]


def _smooth(X: np.ndarray) -> np.ndarray:
    return savgol_filter(np.asarray(X, dtype=np.float32).astype(float), 5, 2).astype(np.float32)


def test_a_model_that_takes_missing_values_trains_and_predicts(tmp_path: Path) -> None:
    X, y = _data()
    model = HistGradientBoostingRegressor(max_iter=10, min_samples_leaf=3)
    smooth = _smooth(X)
    held_out = np.empty(40)
    for train, held in KFold(4).split(smooth):
        model.fit(np.concatenate((smooth[train], smooth[train] * np.float32(1.25))), np.tile(y[train], 2))
        held_out[held] = model.predict(smooth[held])
    with nirs4all.run(_steps(model), (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-5)
        result.export(tmp_path / "model.n4a")
    model.fit(np.concatenate((smooth, smooth * np.float32(1.25))), np.tile(y, 2))
    predicted = np.ravel(nirs4all.predict(tmp_path / "model.n4a", X, verbose=0).y_pred)
    np.testing.assert_allclose(predicted, model.predict(smooth), rtol=1e-5)


def test_a_model_that_refuses_missing_values_says_so(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="Ridge does not accept missing values"):
        nirs4all.run(_steps(Ridge()), _data(), workspace_path=tmp_path / "ws", save_charts=False, verbose=0)
