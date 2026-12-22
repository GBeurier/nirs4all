"""A fold model that never saw a class gives it the probability zero, in the column of that class."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions


# avg_score is the validation score of nirs4all 1.10.0 over all folds.
@pytest.mark.parametrize(("rare", "avg_score"), [(0, 0.34815), (1, 0.3463), (2, 0.31111)])
def test_probabilities_match_scikit_learn_by_label(tmp_path: Path, rare: int, avg_score: float) -> None:
    rng = np.random.default_rng(5)
    y = np.array([label for label in range(3) if label != rare])[np.arange(50) % 2]
    y[[3, 17]] = rare
    X = rng.normal(size=(50, 10))
    X[:, :3] += np.eye(3)[y] * 0.5
    data = SpectroDataset("rare_class")
    for partition, rows in (("train", slice(0, 40)), ("test", slice(40, 50))):
        data.add_samples(X[rows], {"partition": partition})
        data.add_targets(y[rows])
    folds = KFold(3, shuffle=True, random_state=1)
    assert [rare in y[train] for train, _ in folds.split(X[:40])] == [False, True, True]

    recipe = [folds, {"model": roles.PLSLogistic(n_components=2)}]
    train, validation = next(folds.split(X[:40]))
    pls = PLSRegression(2, scale=False).fit(X[train], (y[train] == y[train].max()).astype(float))
    model = LogisticRegression(C=np.inf, max_iter=10_000).fit(pls.transform(X[train]), y[train])
    with nirs4all.run(recipe, data, verbose=0, save_charts=False, workspace_path=tmp_path) as result:
        for predictions in (result.predictions, Predictions.from_workspace(tmp_path)):
            rows = {(row["fold_id"], row["partition"]): row for row in predictions.filter_predictions(load_arrays=True)}
            assert rows["avg", "val"]["val_score"] == pytest.approx(avg_score, abs=1e-5)
            assert all(row["result_metadata"]["class_labels"] == [0, 1, 2] for row in rows.values())
            for partition, samples in (("val", validation), ("test", np.arange(40, 50))):
                expected = np.zeros((len(samples), 3))
                expected[:, model.classes_] = model.predict_proba(pls.transform(X[samples]))
                np.testing.assert_allclose(rows["0", partition]["y_proba"], expected, atol=0.01)
