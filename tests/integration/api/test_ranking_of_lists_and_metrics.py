"""Rankings use validation scores only: another metric, and a list where one pipeline has no splitter.

The computed values come from scikit-learn.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(60, 8)).astype("f4").astype(float)
Y = X[:, 0] * 2 - X[:, 3] + RNG.normal(size=60) * 0.4
TRAIN, TEST = slice(0, 48), slice(48, 60)
DATA = (X, Y, {"train": 48})


def _oof(alpha: float) -> np.ndarray:
    return cross_val_predict(Ridge(alpha=alpha), X[TRAIN], Y[TRAIN], cv=KFold(3))


def _rmse(predicted, truth) -> float:
    return float(np.sqrt(np.mean((np.ravel(predicted) - truth) ** 2)))


def _run(path: Path, pipeline, data=DATA, **options):
    return nirs4all.run(pipeline, data, workspace_path=path / "workspace", save_charts=False, verbose=0, **options)


def test_without_a_final_model_the_cross_validated_row_stays_the_best(tmp_path: Path) -> None:
    with _run(tmp_path, [[KFold(3), Ridge(alpha=100.0)], [Ridge(alpha=1.0)]], refit=False) as result:
        assert np.isnan(result.final_score)
        assert result.best["fold_id"] == "avg"
        assert result.cv_best_score == pytest.approx(_rmse(_oof(100.0), Y[TRAIN]), abs=1e-5)


def test_lists_that_all_have_a_splitter_give_no_warning(tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Not ranked")
        _run(tmp_path, [[KFold(3), Ridge()], [KFold(4), Ridge(alpha=9.0)]]).close()
