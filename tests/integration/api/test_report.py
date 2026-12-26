"""`result.report()`: Core reads the rows of the Python engine. Each number is computed again here from the rows."""

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 12))
Y = 2 * X[:, 0] + 0.1 * RNG.normal(size=60)
DATA = {"train_x": X[:44], "train_y": Y[:44], "test_x": X[44:], "test_y": Y[44:]}
QUIET = {"verbose": 0, "save_charts": False}


def _rmse(rows):
    residuals = np.concatenate([np.ravel(row["y_true"]) - np.ravel(row["y_pred"]) for row in rows])
    return np.sqrt(np.mean(residuals**2))


def test_a_classifier():
    codes = np.arange(60) % 3
    spectra = X + np.eye(12)[codes]
    data = {"train_x": spectra[:45], "train_y": codes[:45], "test_x": spectra[45:], "test_y": codes[45:]}
    with nirs4all.run([StratifiedKFold(3), LogisticRegression()], data, **QUIET) as result:
        (row,) = result.report()
        (pooled,) = result.predictions.filter_predictions(partition="val", fold_id="avg")
    assert (row["names"]["cv_score"], row["names"]["test_score"]) == ("CV_BalAcc", "Test_BalAcc")
    assert row["cv_score"] == pytest.approx(balanced_accuracy_score(np.ravel(pooled["y_true"]), np.ravel(pooled["y_pred"])))
