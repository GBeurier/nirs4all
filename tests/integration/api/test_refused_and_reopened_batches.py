"""What a batch stores and gives back, and the calls that are refused before they store anything."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.inputs import read_dataset
from nirs4all.workspace import open_workspace

RNG = np.random.default_rng(21)
X = RNG.normal(size=(30, 6))
Y = X @ [2., -1., 0., .5, 1., 3.] + RNG.normal(scale=.4, size=30)
MODELS = {"Ridge": lambda: Ridge(.5), "PLSRegression": lambda: PLSRegression(2)}


def _dataset(name, shift):
    """24 training rows and 6 test rows. The rows of `far` have the reverse order."""
    order = np.arange(30)[::-1] if shift else np.arange(30)
    x, y = X[order], Y[order] + shift
    dataset = SpectroDataset(name)
    dataset.add_samples(x[:24], {"partition": "train"})
    dataset.add_samples(x[24:], {"partition": "test"})
    dataset.add_targets(y)
    return dataset, x, y


def test_a_reopened_batch_keeps_each_prediction_with_its_dataset_and_model(tmp_path):
    sets = {name: _dataset(name, shift) for name, shift in (("near", 0.), ("far", 50.))}
    pipelines = [[KFold(3), {"model": make()}] for make in MODELS.values()]
    nirs4all.run(pipelines, [dataset for dataset, _, _ in sets.values()], workspace_path=tmp_path, save_charts=False, verbose=0).close()
    seen = []
    with open_workspace(tmp_path) as stored:
        for run in stored.runs():
            rows = stored.experiment(run["run_id"]).predictions()
            (name,), (model,) = {row["dataset"] for row in rows}, {row["model_name"] for row in rows}
            _, x, y = sets[name]
            folds = {f"fold{number}": parts for number, parts in enumerate(KFold(3).split(x[:24]))}
            for row in rows:
                train, shown = {"final": (np.arange(24), np.arange(24, 30))}.get(row["fold_id"], folds.get(row["fold_id"], (None, None)))
                if train is None or row["partition"] == "train" or (row["partition"] == "test") != (row["fold_id"] == "final"):
                    continue
                places = np.asarray(row["sample_indices"])
                assert sorted(places) == list(shown)
                predicted = np.ravel(MODELS[model]().fit(x[train], y[train]).predict(x[places]))
                np.testing.assert_allclose(row["y_true"], y[places], rtol=1e-12)
                np.testing.assert_allclose(row["y_pred"], predicted, rtol=1e-8)
                score = row["test_score" if row["fold_id"] == "final" else "val_score"]
                assert score == pytest.approx(np.sqrt(np.mean((y[places] - predicted) ** 2)))
                seen.append((name, model, row["fold_id"]))
    finals = {(name, model) for name, model, fold in seen if fold == "final"}
    assert {name for name, _ in finals} == {"near", "far"}
    assert sorted(place for place in seen if place[2] != "final") == sorted((name, model, fold) for name in sets for model in MODELS for fold in ("fold0", "fold1", "fold2"))


@pytest.mark.parametrize("steps,data,error,words", [
    ([StandardScaler(), KFold(3)], (X, Y), ValueError, "needs exactly one terminal model"),
    (12345, (X, Y), ValueError, "12345, which is no step"),
    ([KFold(3), Ridge()], ("spectra", "targets"), TypeError, "X must be an array"),
])
def test_a_call_that_is_no_run_stores_nothing(tmp_path, steps, data, error, words):
    with pytest.raises(error, match=words):
        nirs4all.run(steps, data, workspace_path=tmp_path, save_charts=False, verbose=0)
    assert not [path for path in tmp_path.rglob("objects/**/*") if path.is_file()]
    if (tmp_path / "catalog.sqlite").exists():
        with open_workspace(tmp_path) as stored:
            assert not [run for run in stored.runs() if run.get("status") == "completed"]


def test_a_matrix_alone_is_a_set_of_test_rows():
    dataset = read_dataset(X)
    np.testing.assert_array_equal(dataset.x({"partition": "test"}), X)
    assert len(dataset.x({"partition": "train"})) == 0
