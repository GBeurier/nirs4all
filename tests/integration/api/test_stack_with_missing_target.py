"""A stack trained around a missing target is stored, and the excluded row is predicted."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(3)
X = RNG.normal(size=(60, 6)).astype(np.float32)
PROTEIN = 30 + 5 * X[:, 0] + 2 * X[:, 1] + RNG.normal(0, 0.5, 60)
MISSING = 4
OBSERVED = np.array([row for row in range(48) if row != MISSING])


def _dataset(y: np.ndarray, test_rows: bool) -> SpectroDataset:
    values = y.astype(float)
    values[MISSING] = np.nan
    dataset = SpectroDataset("gap")
    for partition, rows in (("train", slice(0, 48)), ("test", slice(48, 60)))[: 2 if test_rows else 1]:
        dataset.add_samples(X[rows], {"partition": partition})
        dataset.add_targets(values[rows])
    return dataset


def _reference() -> np.ndarray:
    """Stack Ridge and PLS by hand: a Ridge on their out-of-fold predictions."""
    bases = [lambda: Ridge(), lambda: PLSRegression(2)]
    x, y = X[OBSERVED], PROTEIN[OBSERVED]
    folds = np.zeros((len(x), 2))
    for fit, held in KFold(3).split(x):
        for column, base in enumerate(bases):
            folds[held, column] = np.ravel(base().fit(x[fit], y[fit]).predict(x[held]))
    row = np.column_stack([np.ravel(base().fit(x, y).predict(X[[MISSING]])) for base in bases])
    return Ridge().fit(folds, y).predict(row)


@pytest.mark.parametrize("test_rows", [True, False], ids=["test rows", "folds only"])
@pytest.mark.parametrize("task", ["regression", "classification"])
def test_a_stack_with_a_missing_target_is_stored(task: str, test_rows: bool, tmp_path: Path) -> None:
    if task == "regression":
        y, bases, final = PROTEIN, [[Ridge()], [PLSRegression(2)]], Ridge()
    else:
        y, bases, final = (PROTEIN > 30).astype(int), [[LogisticRegression()], [LogisticRegression(C=0.1)]], LogisticRegression()
    workspace = tmp_path / "workspace"
    pipeline = [KFold(3), {"branch": bases}, {"merge": "predictions"}, final]
    with nirs4all.run(pipeline, _dataset(y, test_rows), workspace_path=workspace, save_charts=False, verbose=0) as result:
        (predicted,) = result.predictions.filter_predictions(partition="prediction", load_arrays=True)
    assert list(predicted["sample_indices"]) == [MISSING]
    if task == "regression":
        np.testing.assert_allclose(np.ravel(predicted["y_pred"]), _reference(), rtol=1e-4)
    with WorkspaceStore(workspace) as store:
        (row,) = store.query_predictions(partition="prediction").to_dicts()
        stored = store.get_prediction(row["prediction_id"], load_arrays=True)
    np.testing.assert_array_equal(np.ravel(stored["y_pred"]), np.ravel(predicted["y_pred"]))
