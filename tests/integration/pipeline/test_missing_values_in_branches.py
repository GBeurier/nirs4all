"""One empty or infinite cell must not empty a spectrum without a message. SDK 1.10.0 refused it in the same places."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer

import nirs4all
from nirs4all.data import SpectroDataset

pytestmark = pytest.mark.sklearn

PLACES: dict[str, Callable[[], list[Any]]] = {
    "alone": lambda: [roles.SNV()],
    "feature_augmentation": lambda: [{"feature_augmentation": [roles.SNV()], "action": "extend"}],
    "concat_transform": lambda: [{"concat_transform": [roles.SNV(), roles.SavitzkyGolay()]}],
    "branch": lambda: [{"branch": [[roles.SNV()], [FunctionTransformer()]]}, {"merge": "features"}],
    "sample_augmentation": lambda: [roles.SNV(), {"sample_augmentation": {"transformers": [roles.MultiplicativeNoise()], "count": 1}}],
}


def _model() -> Any:
    """A model that takes missing values, so that nothing after SNV refuses them."""
    return HistGradientBoostingRegressor(max_iter=10, min_samples_leaf=3)


def _data(value: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 30)).cumsum(axis=1) + 5
    y = X[:, 3] + rng.normal(scale=0.1, size=40)
    X[4, 12] = value
    return X, y


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("place", PLACES)
def test_snv_refuses_the_cell(place: str, value: float, tmp_path: Path) -> None:
    with pytest.raises(Exception, match="1 of .* rows have (missing|infinite) values, and the step 'n4m:preprocessing.scatter.snv' spreads them"):
        nirs4all.run([KFold(4), *PLACES[place](), _model()], _data(value), workspace_path=tmp_path / "ws", save_charts=False, verbose=0)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_snv_on_each_source_refuses_the_cell(value: float, tmp_path: Path) -> None:
    def run(cell: float) -> float:
        X, y = _data(cell)
        dataset = SpectroDataset("two")
        dataset.add_samples([X[:, :20], X[:, 20:]], {"partition": "train"})
        dataset.add_targets(y)
        with nirs4all.run([KFold(4), roles.SNV(), _model()], dataset, workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
            return float(result.cv_best_score)

    X, y = _data(5.0)
    sources = [X[:, :20], X[:, 20:]]
    corrected = np.hstack([(part - part.mean(axis=1, keepdims=True)) / part.std(axis=1, keepdims=True) for part in sources])
    held_out = cross_val_predict(_model(), corrected, y, cv=KFold(4))
    assert run(5.0) == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-3)
    with pytest.raises(Exception, match="1 of .* rows have (missing|infinite) values, and the step 'n4m:preprocessing.scatter.snv' spreads them"):
        run(value)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_stored_model_refuses_the_cell_in_new_data(value: float, tmp_path: Path) -> None:
    X, y = _data(5.0)
    new, _ = _data(value)
    path = tmp_path / "model.n4a"
    with nirs4all.run([KFold(4), roles.SNV(), _model()], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        result.export(path)
    by_hand = _model().fit((X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True), y)
    complete = np.delete(new, 4, axis=0)
    expected = by_hand.predict((complete - complete.mean(axis=1, keepdims=True)) / complete.std(axis=1, keepdims=True))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(path, complete, verbose=0).y_pred), expected, rtol=0.02)
    with pytest.raises(Exception, match="1 of 40 rows have (missing|infinite) values, and the step 'n4m:preprocessing.scatter.snv' spreads them"):
        nirs4all.predict(path, new, verbose=0)


def test_an_imputer_before_the_branches_gives_the_scores_of_scikit_learn(tmp_path: Path) -> None:
    X, y = _data(np.nan)
    snv = FunctionTransformer(lambda values: (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True))
    by_hand = make_pipeline(SimpleImputer(), make_union(snv, FunctionTransformer()), _model())
    held_out = cross_val_predict(by_hand, X, y, cv=KFold(4))
    with nirs4all.run([KFold(4), SimpleImputer(), *PLACES["branch"](), _model()], (X, y), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y) ** 2)), rel=1e-5)
