"""Rankings use validation scores only: another metric, and a list where one pipeline has no splitter.

The computed values come from scikit-learn.
"""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.data.predictions import Predictions

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(60, 8)).astype("f4").astype(float)
Y = X[:, 0] * 2 - X[:, 3] + RNG.normal(size=60) * 0.4
TRAIN = slice(0, 48)
DATA = (X, Y, {"train": 48})


def _oof(alpha: float) -> np.ndarray:
    return cross_val_predict(Ridge(alpha=alpha), X[TRAIN], Y[TRAIN], cv=KFold(3))


def _run(path: Path, pipeline, data=DATA, **options):
    return nirs4all.run(pipeline, data, workspace_path=path / "workspace", save_charts=False, verbose=0, **options)


@pytest.mark.parametrize("reopened", [False, True], ids=["live", "reopened"])
def test_another_metric_lists_the_final_rows_by_their_validation_value(tmp_path: Path, reopened: bool) -> None:
    alphas = (100.0, 1.0)
    with _run(tmp_path, [[KFold(3), Ridge(alpha=alpha)] for alpha in alphas]) as result:
        predictions = Predictions.from_workspace(tmp_path / "workspace") if reopened else result.predictions
        for metric, score, sign in (("r2", r2_score, -1), ("mae", mean_absolute_error, 1)):
            rows = predictions.top(50, rank_metric=metric)
            assert len(rows) == len(predictions.top(50))
            finals = [row for row in rows if row["fold_id"] == "final"]
            expected = sorted((score(Y[TRAIN], _oof(alpha)) for alpha in alphas), key=lambda value: sign * value)
            assert [row["rank_score"] for row in finals] == pytest.approx(expected, abs=1e-5)
            assert [sign * row["rank_score"] for row in rows] == sorted(sign * row["rank_score"] for row in rows)
