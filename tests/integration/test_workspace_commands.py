"""The commands of Core read the workspace of a Python run. The expected scores come from scikit-learn alone."""

import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all import open_workspace
from nirs4all.cli.main import main
from nirs4all.data import SpectroDataset


def test_best_models_and_statistics_of_a_workspace(tmp_path, capfd):
    generator = np.random.default_rng(8)
    x = generator.normal(size=(48, 4))
    y = 3.0 * x[:, 0] + generator.normal(scale=0.1, size=48)
    spectra, classes = make_classification(n_samples=48, n_features=5, class_sep=2.0, random_state=4)
    workspace = tmp_path / "project"
    for name, data, model in (("numbers", (x, y), Ridge(1e6)), ("numbers", (x, y), Ridge(1e-3)), ("classes", (spectra, classes), LogisticRegression())):
        dataset = SpectroDataset(name)
        dataset.add_samples(data[0][:36], {"partition": "train"})
        dataset.add_samples(data[0][36:], {"partition": "test"})
        dataset.add_targets(data[1])
        nirs4all.run([KFold(3), model], dataset, workspace_path=workspace, save_charts=False, verbose=0)
    before = {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()}

    def command(*options):
        capfd.readouterr()
        assert main(["workspace-runs", "--workspace", str(workspace), *options]) == 0
        return json.loads(capfd.readouterr().out)

    assert [run["best"]["score"] for run in command()] == ["cv.balanced_accuracy", "cv.rmse", "cv.rmse"]
    expected = [root_mean_squared_error(y[:36], cross_val_predict(Ridge(alpha), x[:36], y[:36], cv=KFold(3))) for alpha in (1e-3, 1e6)]
    assert expected[0] < expected[1]
    assert [run["best"]["value"] for run in command("--dataset", "numbers", "--order", "best")] == pytest.approx(expected, rel=1e-5)
    with open_workspace(workspace) as opened:
        models = opened.results().models
        of_numbers = models.filter(dataset="numbers")
        assert [model.score() for model in of_numbers.top(5)] == pytest.approx(expected, rel=1e-5)
        with pytest.warns(UserWarning, match="ordered by the test score"):
            tested, = of_numbers.top(1, by="test.rmse")
        assert tested.score("test.rmse") == pytest.approx(root_mean_squared_error(y[36:], Ridge(1e-3).fit(x[:36], y[:36]).predict(x[36:])), rel=1e-5)
        statistics = of_numbers.summary()
        assert list(statistics["n"]) == [2] and statistics["cv.rmse.mean"][0] == pytest.approx(np.mean(expected), rel=1e-5)
        assert list(models.filter(dataset="classes").summary()["n"]) == [1]
        # The scores of two metrics have no common order.
        with pytest.raises(ValueError, match="different scores chose these models .cv.balanced_accuracy, cv.rmse."):
            models.summary()
    assert {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("case", ["other rows", "held-out rows", "other folds", "other dataset", "other target"])
def test_every_reader_gives_one_order(case, tmp_path):
    generator = np.random.default_rng(42)
    x = generator.normal(size=(30, 4))
    y = x[:, 0] + generator.normal(size=30) * 0.4
    cross, workspace = {"train": 24}, tmp_path / "project"

    def without(row):
        target = y.copy()
        target[row] = np.nan
        return target

    # The first model of each case is the better one.
    first, second = {
        "other rows": (([KFold(3), Ridge(10)], without(0), cross), ([KFold(3), Ridge(15)], without(15), cross)),
        "held-out rows": (([KFold(3), Ridge(10)], y, cross), ([Ridge(0.1)], y, {"train": slice(24), "val": slice(24, 30)})),
        "other folds": (([KFold(4), Ridge(0.1)], y, cross), ([KFold(3), Ridge(10)], y, cross)),
        "other dataset": (([KFold(3), Ridge(0.1)], y / 100, cross), ([KFold(3), Ridge(0.1)], y, cross)),
        "other target": (([KFold(3), Ridge(0.1)], y, cross), ([KFold(3), Ridge(10)], y + 3 * (np.arange(30) == 0), cross)),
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

    reference = fitted["b"].best.id
    with open_workspace(workspace) as stored:
        for models in (stored.results().models, fitted["b"].join(fitted["a"]).models):
            if case == "other folds":
                assert [model.name for model in models.top(5)] == ["a", "b"]
                assert list(models.report()["name"]) == ["a", "b"]
                assert list(models.summary(each="name")["name"]) == ["a", "b"]
                compared = models.compare(reference=reference)
                assert list(compared["better"]) == [True] and list(compared["n"]) == [24]
                continue
            if case == "held-out rows":  # the scores of `cv` and of `validation` are two rankings
                with pytest.warns(UserWarning, match="these are two rankings"):
                    assert list(models.sort().table(columns=["name"])["name"]) == ["a", "b"]
            elif case == "other dataset":  # each dataset has its own ranking
                assert sorted(model.name for model in models.top(1, each="dataset")) == ["a", "b"]
                with pytest.raises(ValueError, match="2 datasets"):
                    models.top(5)[0]
            else:  # other samples, or other measured values, are another dataset under the same name
                with pytest.raises(ValueError, match="does not have the same content in the two runs"):
                    models.top(5)[0]
                assert sorted(model.name for model in models.top(1, each="run")) == ["a", "b"]
            with pytest.raises(ValueError, match="two datasets" if case == "other dataset" else "does not have the same content in the two runs"):
                models.compare(reference=reference)
