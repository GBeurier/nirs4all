"""The comparison of two branches and the weights of the folds, against the predictions of the rows."""

import numpy as np
import pytest
from n4m.roles import SNV
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all


def _rmse(row):
    return np.sqrt(np.mean((np.ravel(row["y_true"]) - np.ravel(row["y_pred"])) ** 2))


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 9)).cumsum(axis=1) + 4
    y = X[:, 2] - X[:, 6] + rng.normal(size=40) / 5
    recipe = [KFold(3), {"branch": {"raw": [StandardScaler(), Ridge()], "flat": [SNV(), Ridge()]}}]
    return nirs4all.run(recipe, (X, y, {"train": np.arange(30), "test": np.arange(30, 40)}), verbose=0)


def test_two_branches_compare_on_the_same_samples(result):
    [answer] = result.compare({"branch_name": "raw"}, {"branch_name": "flat"})
    raw, flat = (_rmse(result.filter(branch_name=name, partition="val", fold_id="avg")[0]) for name in ("raw", "flat"))
    assert answer["difference"] == pytest.approx(raw - flat)
    assert answer["n_rows"] == answer["n_units"] == 30


def test_the_scores_of_the_folds_have_a_mean_for_each_branch(result):
    summary = {row["branch_name"]: row["scores"]["rmse"] for row in result.score_summary(metrics="rmse")}
    for name in ("raw", "flat"):
        folds = [_rmse(row) for row in result.filter(branch_name=name, partition="val") if row["fold_id"].startswith("fold")]
        assert summary[name]["count"] == 3
        assert (summary[name]["mean"], summary[name]["sd"]) == pytest.approx((np.mean(folds), np.std(folds)))


def test_the_weights_make_the_weighted_average(result):
    rows = {row["fold_id"]: row for row in result.filter(branch_name="raw", partition="test")}
    weights = rows["w_avg"]["weights"]
    assert sum(weights.values()) == pytest.approx(1)
    expected = sum(weight * np.ravel(rows[fold]["y_pred"]) for fold, weight in weights.items())
    np.testing.assert_allclose(np.ravel(rows["w_avg"]["y_pred"]), expected, atol=1e-10)
    assert rows["avg"]["weights"] is None
