"""The commands of Core read the workspace of a Python run. The expected scores come from scikit-learn alone."""

import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.cli.main import main


def test_best_models_and_statistics_of_a_workspace(tmp_path, capfd):
    generator = np.random.default_rng(8)
    x = generator.normal(size=(48, 4))
    y = 3.0 * x[:, 0] + generator.normal(scale=0.1, size=48)
    spectra, classes = make_classification(n_samples=48, n_features=5, class_sep=2.0, random_state=4)
    workspace = tmp_path / "project"
    for data, model in (((x, y), Ridge(1e6)), ((x, y), Ridge(1e-3)), ((spectra, classes), LogisticRegression())):
        nirs4all.run([KFold(3), model], (*data, {"train": 36}), workspace_path=workspace, save_charts=False, verbose=0)
    before = {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()}

    def command(name, *options):
        capfd.readouterr()
        assert main([name, "--workspace", str(workspace), *options]) == 0
        return json.loads(capfd.readouterr().out)

    assert [run["metrics"] for run in command("workspace-runs")] == [["rmse"], ["rmse"], ["balanced_accuracy"]]
    expected = [root_mean_squared_error(y[:36], cross_val_predict(Ridge(alpha), x[:36], y[:36], cv=KFold(3))) for alpha in (1e-3, 1e6)]
    assert expected[0] < expected[1]
    assert [row["rank_score"] for row in command("workspace-best", "--metric", "rmse")] == pytest.approx(expected, rel=1e-5)
    (tested,) = command("workspace-best", "--metric", "rmse", "--partition", "test", "--scope", "refit", "--count", "1")
    assert tested["rank_score"] == pytest.approx(root_mean_squared_error(y[36:], Ridge(1e-3).fit(x[:36], y[:36]).predict(x[36:])), rel=1e-5)
    statistics = {row["metric"]: row for row in command("workspace-statistics")}
    assert statistics["rmse"]["models"] == 2 and statistics["balanced_accuracy"]["models"] == 1
    assert statistics["rmse"]["mean"] == pytest.approx(np.mean(expected), rel=1e-5)
    # The scores of two metrics have no common order.
    assert main(["workspace-best", "--workspace", str(workspace)]) == 1
    assert "balanced_accuracy, rmse: name one with --metric" in capfd.readouterr().err
    assert {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()} == before
