"""The edited dataset, the rows of a search and the training record agree."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor

import nirs4all
from nirs4all.api.core_tuning import Tuning
from tests._core_reads import searches

ROWS = np.arange(12)
X = np.c_[ROWS, ROWS**2] + .25
Y = np.c_[ROWS, ROWS + 100] + .25


def test_repeated_scans_stay_together(tmp_path):
    leaf = ROWS % 6
    data = nirs4all.dataset(X[leaf], leaf + .25, metadata={"leaf": leaf}, independent_unit_ids="leaf")
    result = nirs4all.run([KFold(2), KNeighborsRegressor(1)], data, random_state=1, verbose=0, save_charts=False, workspace_path=tmp_path)
    assert result.best.score() == pytest.approx(np.sqrt(14 / 3))


def test_score_selection_keeps_the_record():
    data = nirs4all.dataset(X, Y, target_names=["a", "b"], metadata={"sample_id": ROWS[::-1], "leaf": ROWS % 6}, independent_unit_ids="leaf")
    selected = Tuning({"score_data": {"dataset": data, "selector": {"sample": [2]}}})
    record = selected.rows_beside()["score_data"].to_dict()["dataset"]
    assert record["sample_ids"] == ["2"]
    assert record["target_names"] == ["a", "b"]
    assert record["metadata"]["leaf"] == [3]
    assert record["independent_unit_ids"] == ["3"]


def test_a_numeric_metadata_id_selects_the_same_scan_for_each_operation():
    model = DummyRegressor(strategy="constant", constant=0.).fit(X, Y[:, 0])
    data = nirs4all.dataset(X, Y[:, 0], metadata={"sample_id": ROWS[::-1], "y": ["A"] * 6 + ["B"] * 6})
    for sample in (2, "2"):
        selector = {"sample": [sample]}
        np.testing.assert_array_equal(data.x_rows([sample]), X[[9]])
        report = nirs4all.robustness(model, data, selector=selector)
        assert report["reference"]["metrics"][0]["metrics"]["rmse"] == 9.25
        calibration = nirs4all.calibrate(model, data, coverages=.5, training_ids=[], selector=selector)
        assert calibration["calibrators"][0]["[]"]["radii"][0]["value"] == 9.25
    report = nirs4all.robustness(model, data, selector={"y": "A"})
    assert report["reference"]["n_samples"] == 6
    selected = Tuning({"score_data": {"dataset": data, "selector": {"y": "A"}}})
    record = selected.rows_beside()["score_data"].to_dict()["dataset"]
    np.testing.assert_array_equal(np.ravel(record["y"]["values"]), Y[:6, 0])


def test_edited_name_reaches_run(tmp_path):
    data = nirs4all.dataset(X, Y, name="wheat")
    data.declare({"name": "soy"})
    result = nirs4all.run([KFold(2), Ridge()], data, verbose=0, save_charts=False, workspace_path=tmp_path)
    assert result.best.dataset == data.name == "soy"


@pytest.mark.parametrize("how", ["edit", "test_data", "score_data"])
def test_named_targets_follow_training_order(how, tmp_path):
    data = nirs4all.dataset(X, Y, target_names=["a", "b"])
    x = X + [.5, 0]
    table = pd.DataFrame(Y[:, ::-1] + .5, columns=["b", "a"])
    opts = {"verbose": 0, "random_state": 1, "save_charts": False, "workspace_path": tmp_path}
    if how == "edit":
        data.add_samples(x, {"partition": "test"})
        data.add_targets(table)
        np.testing.assert_array_equal(data.y({"partition": "test", "y": "raw"}), Y + .5)
    else:
        held = nirs4all.dataset(x, table)
        if how == "score_data":
            tuning = {"sampler": "grid", "n_trials": 1, "space": {"model.alpha": [.1]}, "metric": "rmse", "score_data": {"dataset": held, "selector": {}}}
            result = nirs4all.run([Ridge()], data, tuning=tuning, **opts)
            assert searches(result)[0]["trials"][0]["score"] < .02
            return
        opts["test_data"] = held
    result = nirs4all.run([KFold(2), LinearRegression()], data, **opts)
    assert result.best.score("test.rmse") < 1e-9
