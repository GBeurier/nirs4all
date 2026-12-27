"""The commands of Core read the workspace of a Python run. The expected scores come from scikit-learn alone."""

import json

import numpy as np
import pytest
from nirs4all_core import Predictions, RunResult, native_workspace, open_workspace
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.cli.main import main
from nirs4all.data import SpectroDataset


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


@pytest.mark.parametrize("case", ["other rows", "held-out rows", "other folds", "other dataset", "other target", "float32 target"])
def test_every_reader_gives_one_order(case, tmp_path, capfd):
    generator = np.random.default_rng(42)
    x = generator.normal(size=(30, 4))
    y = x[:, 0] + generator.normal(size=30) * 0.4
    cross, workspace = {"train": 24}, tmp_path / "project"
    large = 1e8 + np.round(y * 8) * 8  # numbers that float32 has too

    def without(row):
        target = y.copy()
        target[row] = np.nan
        return target

    # The first model of each case is the better one. Ridge(15) has the smaller error on its own rows, and not on the 22 of both.
    first, second = {
        "other rows": (([KFold(3), Ridge(10)], without(0), cross), ([KFold(3), Ridge(15)], without(15), cross)),
        "held-out rows": (([KFold(3), Ridge(10)], y, cross), ([Ridge(0.1)], y, {"train": slice(24), "val": slice(24, 30)})),
        "other folds": (([KFold(4), Ridge(0.1)], y, cross), ([KFold(3), Ridge(10)], y, cross)),
        "other dataset": (([KFold(3), Ridge(0.1)], y / 100, cross), ([KFold(3), Ridge(0.1)], y, cross)),
        "other target": (([KFold(3), Ridge(0.1)], large, cross), ([KFold(3), Ridge(10)], large + 3 * (np.arange(30) == 0), cross)),
        "float32 target": (([KFold(3), Ridge(0.1)], y, cross), ([KFold(3), Ridge(10)], y.astype(np.float32), cross)),
    }[case]
    fitted = {}
    for name, (steps, target, rows) in {"b": second, "a": first}.items():
        steps = [*steps[:-1], {"model": steps[-1], "name": name}]
        data = SpectroDataset(name) if case == "other dataset" else None
        if data is not None:
            data.add_samples(x[:24], {"partition": "train"})
            data.add_samples(x[24:], {"partition": "test"})
            data.add_targets(target)
        fitted[name] = nirs4all.run(steps, data or (x, target, rows), workspace_path=workspace, save_charts=False, verbose=0)

    def orders(read):
        yield [row["model_name"] for row in read.top(None)]
        yield [row["model_name"] for row in read.report()]
        yield [row["model_name"] for row in read.score_summary("model_name", score_scope="cv")]
        if case == "other target":
            with pytest.raises(ValueError, match="other true values"):
                read.best()
        else:
            yield [read.best()["cv"]["model_name"], "b"]

    def notices(read):
        return {row.get("rank_notice") for row in (*read.top(None), *read.report(), *read.score_summary("model_name", score_scope="cv"))}

    capfd.readouterr()
    assert main(["workspace-best", "--workspace", str(workspace)]) == 0
    ranked = json.loads(capfd.readouterr().out)
    assert [row["model_name"] for row in ranked] == ["a", "b"]
    with open_workspace(workspace) as stored:
        together = stored.predictions()
    ids = [run.run_id for run in fitted.values()]
    for read in (together, RunResult([run.pipeline for run in fitted.values()]).predictions):
        assert all(order == ["a", "b"] for order in orders(read))
        (said,) = notices(read)
        if case == "other dataset":  # the command ranks inside each one
            assert "mixes 2 datasets" in said and ranked[0].get("rank_notice") is None
        else:
            assert said == ranked[0].get("rank_notice") and (case != "other target" or "other true values" in said)
    if refusal := {"held-out rows": "no common sample", "other dataset": "needs one dataset", "other target": "other true values"}.get(case):
        with pytest.raises(ValueError, match=refusal):
            together.compare({"model_name": "a"}, {"model_name": "b"})
    else:
        assert together.compare({"model_name": "a"}, {"model_name": "b"})[0]["better"] == "first"

    bare = Predictions(native_workspace(workspace, "query", run_id=ids, arrays=False, read_only=True)["result"])
    with pytest.raises(ValueError, match="read the results with their arrays"):
        bare.compare({"model_name": "a"}, {"model_name": "b"})
    if case in ("held-out rows", "other folds", "other dataset"):
        assert all(order == ["a", "b"] for order in orders(bare))
        assert "y_pred" not in bare.top(1)[0]
        return
    for read in (bare.top, bare.best, bare.report, bare.score_summary):
        with pytest.raises(ValueError, match="read the results with their arrays"):
            read()
