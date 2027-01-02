"""The comparison of two branches and the weights of the folds, against the predictions of the rows."""

import numpy as np
import pytest
from n4m.roles import SNV
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import lines


def _rmse(row):
    return np.sqrt(np.mean((np.ravel(row["measured"]) - np.ravel(row["predicted"])) ** 2))


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 9)).cumsum(axis=1) + 4
    y = X[:, 2] - X[:, 6] + rng.normal(size=40) / 5
    recipe = [KFold(3), {"branch": {"raw": [StandardScaler(), Ridge()], "flat": [SNV(), Ridge()]}}]
    return nirs4all.run(recipe, (X, y, {"train": np.arange(30), "test": np.arange(30, 40)}), verbose=0)


def test_two_branches_compare_on_the_same_samples(result):
    raw, flat = (_rmse(lines(result, branch=name, partition="cv", fold="folds")[0]) for name in ("raw", "flat"))
    (reference,) = result.models.filter(branch="flat")
    answer = result.models.compare(reference.id, "cv.rmse", random_state=0)
    assert answer["difference"].tolist() == pytest.approx([raw - flat])
    assert answer["n"].tolist() == [30]


def test_the_scores_of_the_folds_have_a_mean_for_each_branch(result):
    table = result.models.summary("branch", "cv.rmse", folds=True)
    summary = {branch: (count, mean, sd) for branch, count, mean, sd in zip(table["branch"], table["cv.rmse.n"], table["cv.rmse.mean"], table["cv.rmse.sd"], strict=True)}
    for name in ("raw", "flat"):
        folds = [_rmse(row) for row in lines(result, branch=name, partition="cv") if row["fold"] != "folds"]
        assert summary[name] == pytest.approx((3, np.mean(folds), np.std(folds, ddof=1)))
