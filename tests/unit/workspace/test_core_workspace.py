"""The workspace of Core, on runs of `nirs4all.run`."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace import open_workspace

X = np.random.default_rng(42).normal(size=(30, 4))
Y = 2 * X[:, 0] + np.sin(X[:, 1])


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    path = tmp_path_factory.mktemp("runs") / "project"
    for name, alpha in (("weak", 100.0), ("strong", 0.1)):
        nirs4all.run([KFold(3), Ridge(alpha)], (X, Y, {"train": 24}), name=name, workspace_path=path, save_charts=False, verbose=0)
    return path


def test_the_runs_are_listed_and_ranked(project):
    with open_workspace(project) as workspace:
        runs = workspace.find_runs()
        assert [(run["name"], run["status"]) for run in runs] == [("weak", "finished"), ("strong", "finished")]
        predictions = workspace.predictions()
        folds = [Ridge(0.1).fit(X[train], Y[train]).predict(X[test]) for train, test in KFold(3).split(X[:24])]
        rmse = np.sqrt(np.mean((np.concatenate(folds) - Y[:24]) ** 2))
        best, second = predictions.top(5)
        assert best["run_id"] == runs[1]["run_id"] and best["rank_score"] == pytest.approx(rmse, rel=1e-12)
        assert second["rank_score"] > rmse
        table = predictions.to_dataframe()
        assert isinstance(table, pd.DataFrame) and set(table["run_id"]) == {run["run_id"] for run in runs}


def test_a_stored_model_predicts_and_its_recipe_has_a_name(project, tmp_path):
    with open_workspace(project) as workspace:
        run = workspace.find_runs()[1]
        archive = workspace.export_model(run["run_id"], tmp_path / "strong.n4a")
        workspace.save_recipe("strong", from_run=run["run_id"], tags=["ridge"])
        assert [recipe["recipe_id"] for recipe in workspace.find_recipes(tags=["ridge"])] == ["strong"]
        steps = workspace.recipe("strong")["pipeline"]["dsl"]["pipeline"]
        assert steps[-1] == {"model": {"class": "python:sklearn.linear_model.Ridge", "params": {"alpha": 0.1}}}
    expected = Ridge(0.1).fit(X[:24], Y[:24]).predict(X[24:])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[24:]).y_pred), expected, rtol=1e-10)
