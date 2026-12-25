"""A Python imputer fills empty cells before n4m steps. The expected values are those of scikit-learn and NumPy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

import nirs4all
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate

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
    with nirs4all.run([KFold(4), SimpleImputer(), StandardNormalVariate(), model], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-5)
        result.export(tmp_path / "model.n4a")
    new, _ = _data(1)
    predicted = np.ravel(nirs4all.predict(tmp_path / "model.n4a", new, verbose=0).y_pred)
    np.testing.assert_allclose(predicted, np.ravel(_by_hand(model, X, y).predict(new)), rtol=1e-4)


def test_an_empty_cell_of_the_test_part_is_filled(tmp_path: Path) -> None:
    (X, y), (X_test, y_test) = _data(), _data(1)
    X = SimpleImputer().fit_transform(X)
    data = {"train_x": X, "train_y": y, "test_x": X_test, "test_y": y_test}
    with nirs4all.run([KFold(4), SimpleImputer(), StandardNormalVariate(), Ridge()], data, workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        expected = np.ravel(_by_hand(Ridge(), X, y).predict(X_test))
        assert result.best_final["test_score"] == pytest.approx(np.sqrt(np.mean((expected - y_test) ** 2)), rel=1e-4)


@pytest.mark.parametrize("step", ["SNV", "MSC", "Normalize", "OSC"])
def test_a_step_that_spreads_an_empty_cell_is_refused(step: str, tmp_path: Path) -> None:
    """One empty cell would replace the whole spectrum by the mean spectrum of the imputer after it."""
    from n4m import roles

    X, y = _data()
    with pytest.raises(Exception, match="rows have missing values, and the step 'n4m:.*' spreads them over whole spectra"):
        nirs4all.run([getattr(roles, step)(), SimpleImputer(), KFold(4), Ridge()], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0)


def test_an_infinite_cell_before_an_area_normalization_is_refused(tmp_path: Path) -> None:
    """Its area is infinite: the step gives zeros and one empty cell, and a forest would learn them."""
    from n4m import roles

    X, y = _data()
    X = np.nan_to_num(X)
    X[4, 7] = np.inf
    with pytest.raises(Exception, match="rows have infinite values, and the step 'n4m:.*' spreads them over whole spectra"):
        nirs4all.run([KFold(4), roles.AreaNormalization(), RandomForestRegressor(5)], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0)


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


@pytest.mark.parametrize("gaps", [slice(None), slice(None, None, 5)], ids=["empty in the data", "emptied by the window"])
def test_one_empty_spectrum_stays_accepted(tmp_path: Path, gaps: slice) -> None:
    """SDK 1.10.0 ran it too: the other incomplete spectrum keeps most of its cells."""
    from scipy.signal import savgol_filter
    from sklearn.ensemble import HistGradientBoostingRegressor

    X, y = _data()
    X = np.nan_to_num(X)
    smoothed = savgol_filter(X.astype(np.float32).astype(float), 5, 2, axis=1)
    X[7, gaps] = smoothed[7] = X[30, 10] = smoothed[30, 8:13] = np.nan
    model = HistGradientBoostingRegressor(max_iter=10, min_samples_leaf=3)
    held_out = cross_val_predict(model, smoothed, y, cv=KFold(4))
    with nirs4all.run([KFold(4), SavitzkyGolay(window_length=5, polyorder=2), model], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-3)


def test_a_model_that_runs_in_n4m_names_the_empty_cells(tmp_path: Path) -> None:
    from n4m import roles

    X, y = _data()
    model = {"model": roles.LWPLS(n_components=2, n_neighbors=8), "allow_training_rows_in_artifact": True}
    with pytest.raises(ValueError, match="features of 2 of 40 rows hold missing or infinite values"):
        nirs4all.run([KFold(4), SimpleImputer(), model], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0)
