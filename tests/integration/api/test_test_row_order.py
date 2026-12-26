"""Test rows of a run come back in the order of the given test rows.

The dataset has more than 100 rows, so the text order of the row numbers
(100, 101, ..., 129, 90, 91, ...) differs from the given order. The references
are direct fits, compared by position with the caller's own arrays.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all

pytestmark = [pytest.mark.sklearn, pytest.mark.filterwarnings("ignore::UserWarning")]

RNG = np.random.default_rng(3)
X = RNG.normal(size=(130, 8)).astype(np.float32)
Y = 30 + 5 * X[:, 0] + 2 * X[:, 1] + RNG.normal(0, 0.5, 130)
GRADE = np.digitize(Y, [27, 33])
LABEL = np.array(["low", "mid", "high"])[GRADE]
CUT = 90


def _data(y: np.ndarray) -> dict[str, np.ndarray]:
    return {"train_x": X[:CUT], "train_y": y[:CUT], "test_x": X[CUT:], "test_y": y[CUT:]}


def test_accuracy_on_the_callers_labels_is_the_reported_one(tmp_path: Path) -> None:
    with nirs4all.run([KFold(3), roles.PLSQDA(n_components=3)], _data(LABEL), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        final = result.predictions.filter_predictions(partition="test", fold_id="final")[0]
        archive = result.export(tmp_path / "model.n4a")
    own = np.unique(LABEL[:CUT], return_inverse=True)[1]
    codes = {name: code for code, name in zip(own, LABEL[:CUT], strict=True)}
    truth = np.array([codes[name] for name in LABEL[CUT:]])
    predicted = np.array([codes.get(value, value) for value in np.ravel(final["y_pred"])], dtype=float)
    assert np.mean(predicted == truth) == pytest.approx(np.mean(np.ravel(nirs4all.predict(archive, X[CUT:]).y_pred) == LABEL[CUT:]))


def test_validation_rows_of_a_stack_follow_the_split(tmp_path: Path) -> None:
    pipeline = [KFold(3), {"branch": [[Ridge()], [PLSRegression(2)]]}, {"merge": "predictions"}, Ridge()]
    with nirs4all.run(pipeline, _data(Y), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = {str(row["fold_id"]): row for row in result.predictions.filter_predictions(partition="val")}
    for fold, (_, held) in enumerate(KFold(3).split(X[:CUT])):
        assert list(rows[f"fold{fold}"]["sample_indices"]) == held.tolist()
        np.testing.assert_allclose(np.ravel(rows[f"fold{fold}"]["y_true"]), Y[held], rtol=1e-6)
    np.testing.assert_allclose(np.ravel(rows["avg"]["y_true"]), Y[:CUT], rtol=1e-6)
