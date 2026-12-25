"""``params`` beside a splitter class sets the folds, whatever the form of the recipe."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline import PipelineConfigs

pytestmark = pytest.mark.sklearn

PATH = "sklearn.model_selection.KFold"
PARAMS = {"n_splits": 3, "shuffle": True, "random_state": 1}


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8))
    return X, X @ rng.normal(size=8) + 0.1 * rng.normal(size=40)


def _hand(folds: KFold) -> float:
    X, y = _data()
    predicted = np.empty(len(y))
    for train, validation in folds.split(X):
        predicted[validation] = Ridge().fit(X[train], y[train]).predict(X[validation])
    return float(root_mean_squared_error(y, predicted))


@pytest.mark.parametrize("recipe", [
    [{"split": KFold, "params": PARAMS}, Ridge()],
    [{"split": PATH, "params": PARAMS}, Ridge()],
    [{"split": PATH, "split_params": PARAMS}, Ridge()],
    PipelineConfigs([{"split": KFold, "params": PARAMS}, Ridge()]),
    [{"_or_": [{"split": PATH, "params": PARAMS}]}, Ridge()],
], ids=["class", "path", "split_params", "PipelineConfigs", "choice"])
@pytest.mark.filterwarnings("error:Keys without effect")
def test_the_params_of_a_splitter_class_set_its_folds(recipe: Any, tmp_path: Path) -> None:
    with nirs4all.run(recipe, _data(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(_hand(KFold(3, shuffle=True, random_state=1)), rel=1e-5)
        assert {row["fold_id"] for row in result.predictions.filter_predictions(load_arrays=False)} >= {"0", "1", "2"}
        assert not result.predictions.filter_predictions(fold_id="3", load_arrays=False)


def test_an_instance_keeps_its_own_parameters_with_a_warning(tmp_path: Path) -> None:
    with (pytest.warns(UserWarning, match=r"Keys without effect beside 'split': \['params'\]"),
          nirs4all.run([{"split": KFold(4), "params": {"n_splits": 3}}, Ridge()], _data(), workspace_path=tmp_path, save_charts=False, verbose=0) as result):
        assert result.cv_best_score == pytest.approx(_hand(KFold(4)), rel=1e-5)
