"""The validation rows of a class stack depend on the training rows only."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel

BASES = [{"model": LogisticRegression(max_iter=500)}, {"model": KNeighborsClassifier(1)}]
SHAPES = {
    "branches": [{"branch": [[model] for model in BASES]}, {"merge": "predictions"}, {"model": DecisionTreeClassifier(max_depth=2, random_state=0)}],
    "sequence": [*BASES, {"model": MetaModel(DecisionTreeClassifier(max_depth=2, random_state=0))}],
}


def _validation(steps, X, y, folder):
    data = SpectroDataset("cohort")
    data.add_samples(X[:54], {"partition": "train"})
    data.add_samples(X[54:], {"partition": "test"})
    data.add_targets(y)
    with nirs4all.run([StratifiedKFold(3, shuffle=True, random_state=1), *steps], data, workspace_path=folder, save_charts=False, verbose=0, random_state=0) as result:
        rows = [row for row in result.predictions.filter_predictions(partition="val", load_arrays=True) if row["fold_id"] in {"0", "1", "2"}]
        return {(row["model_name"], row["fold_id"]): (row["val_score"], np.ravel(row["y_pred"])[np.argsort(row["sample_indices"])]) for row in rows}


@pytest.mark.parametrize("shape", SHAPES)
def test_test_rows_do_not_move_the_inner_folds_of_a_class_stack(tmp_path, shape):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(72, 6))
    y = np.digitize(X[:, 0] + X[:, 1] * X[:, 2] + 0.5 * rng.normal(size=72), [-0.5, 0.5])
    changed = X.copy()
    changed[54:] *= 1000
    before = _validation(SHAPES[shape], X, y, tmp_path / "before")
    after = _validation(SHAPES[shape], changed, y, tmp_path / "after")
    assert before.keys() == after.keys() and len(before) >= 3
    for key, (score, predicted) in before.items():
        assert after[key][0] == score, key
        np.testing.assert_array_equal(after[key][1], predicted, err_msg=str(key))
