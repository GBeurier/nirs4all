"""The workspace of Core, on runs of `nirs4all.run`."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import open_workspace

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
        results = workspace.results()
        runs = results.runs
        assert list(zip(runs["name"], runs["status"], strict=True)) == [("strong", "finished"), ("weak", "finished")]  # The newest first.
        folds = [Ridge(0.1).fit(X[train], Y[train]).predict(X[test]) for train, test in KFold(3).split(X[:24])]
        rmse = np.sqrt(np.mean((np.concatenate(folds) - Y[:24]) ** 2))
        best, second = results.models.top(5)
        assert best.run == runs["run"][0] and best.score() == pytest.approx(rmse, rel=1e-12)
        assert second.score() > rmse
        table = results.models.table()
        assert isinstance(table, pd.DataFrame) and set(table["run"]) == set(runs["run"])
        assert list(workspace.results(run=best.run).runs["name"]) == ["strong"]


def test_a_stored_model_predicts_and_its_recipe_has_a_name(project, tmp_path):
    with open_workspace(project) as workspace:
        run = workspace.results().runs["run"][0]
        archive = workspace.results(run=run).best.export(tmp_path / "strong.n4a")
        workspace.save_recipe("strong", None, from_run=run, tags=["ridge"])
        assert list(workspace.find_recipes(tags=["ridge"])["recipe_id"]) == ["strong"]
        steps = workspace.recipe("strong")["recipe"]["dsl"]["pipeline"]
        assert steps[-1] == {"model": {"class": "python:sklearn.linear_model.Ridge", "params": {"alpha": 0.1}}}
    expected = Ridge(0.1).fit(X[:24], Y[:24]).predict(X[24:])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[24:]).predicted), expected, rtol=1e-10)
