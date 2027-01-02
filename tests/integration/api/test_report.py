"""`models.report()`. Each number is computed again here from the rows."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all
from tests._core_reads import lines

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 12))
Y = 2 * X[:, 0] + 0.1 * RNG.normal(size=60)
DATA = {"train_x": X[:44], "train_y": Y[:44], "test_x": X[44:], "test_y": Y[44:]}
QUIET = {"verbose": 0, "save_charts": False}


def _rmse(rows):
    residuals = np.concatenate([np.ravel(row["measured"]) - np.ravel(row["predicted"]) for row in rows])
    return np.sqrt(np.mean(residuals**2))


def test_a_classifier():
    codes = np.arange(60) % 3
    spectra = X + np.eye(12)[codes]
    data = {"train_x": spectra[:45], "train_y": codes[:45], "test_x": spectra[45:], "test_y": codes[45:]}
    with nirs4all.run([StratifiedKFold(3), LogisticRegression()], data, **QUIET) as result:
        report = result.models.report()
        (pooled,) = lines(result, partition="cv", fold="folds")
    assert len(report) == 1 and {"CV balanced accuracy", "Test balanced accuracy"} <= set(report)
    assert report["CV balanced accuracy"][0] == pytest.approx(balanced_accuracy_score(np.ravel(pooled["measured"]), np.ravel(pooled["predicted"])))


def test_a_row_with_two_targets_counts_once() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 5))
    y = x[:, :2] + rng.normal(size=(40, 2)) * 0.1
    data = {"train_x": x[:30], "train_y": y[:30], "test_x": x[30:], "test_y": y[30:]}
    scores = nirs4all.run([KFold(3), Ridge()], data, verbose=0, save_charts=False).best.scores()
    pooled = scores[(scores["basis"] == "pooled") & (scores["metric"] == "rmse")]
    counts = dict(zip(pooled["partition"], pooled["count"], strict=True))
    assert counts["cv"] == 30 and counts["test"] == 10
