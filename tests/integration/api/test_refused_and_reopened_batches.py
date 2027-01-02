"""What a batch stores and gives back, and the calls that are refused before they store anything."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import open_workspace
from nirs4all.data import SpectroDataset
from nirs4all.data.inputs import read_dataset
from tests._core_reads import lines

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
    nirs4all.run(pipelines, [dataset for dataset, _, _ in sets.values()], workspace_path=tmp_path, save_charts=False, verbose=0, keep_predictions="all").close()
    seen = []
    with open_workspace(tmp_path) as stored:
        for run in stored.results().runs["run"]:
            rows = lines(stored.results(run=run))
            (name,), (model,) = {row["dataset"] for row in rows}, {row["name"] for row in rows}
            _, x, y = sets[name]
            # The training rows and the validation rows of each fit, and what it predicts for all the rows.
            fits = {f"fold{number}": parts for number, parts in enumerate(KFold(3).split(x[:24]))} | {"refit": (np.arange(24), np.arange(0))}
            made = {fold: np.ravel(MODELS[model]().fit(x[train], y[train]).predict(x)) for fold, (train, _) in fits.items()}

            def rmse(predicted, places, y=y):
                return np.sqrt(np.mean((y[places] - predicted[places]) ** 2))

            for row in rows:
                fold, partition = row["fold"], row["partition"]
                models = [fold] if fold in fits else ["fold0", "fold1", "fold2"]
                shown = range(24, 30) if partition == "test" else {place for one in models for place in fits[one][partition == "cv"]}
                places = np.asarray(row["positions"])
                assert sorted(places) == sorted(shown)
                # One model holds each validation row out. The averages of the other rows join all the folds, and `weighted_average` weighs them by their validation errors.
                if partition == "cv":
                    weights = np.array([np.isin(places, fits[one][1]) for one in models], dtype=float)
                else:  # A training row has the predictions of the folds that learned it.
                    weights = np.array([1 / rmse(made[one], fits[one][1]) if fold == "weighted_average" else 1. for one in models])[:, None]
                    weights = weights * np.array([np.isin(places, fits[one][0]) | (partition == "test") for one in models])
                predicted = np.average([made[one][places] for one in models], axis=0, weights=weights)
                np.testing.assert_allclose(row["measured"], y[places], rtol=1e-12)
                np.testing.assert_allclose(row["predicted"], predicted, rtol=1e-8)
                assert row["score"] == pytest.approx(np.sqrt(np.mean((y[places] - predicted) ** 2)))
                seen.append((name, model, fold, partition))
    places = [(fold, partition) for fold in ("fold0", "fold1", "fold2") for partition in ("train", "cv", "test")]
    places += [(mean, partition) for mean in ("average", "weighted_average") for partition in ("train", "test")]
    places += [("folds", "cv"), ("refit", "train"), ("refit", "test")]
    assert sorted(seen) == sorted((name, model, *place) for name in sets for model in MODELS for place in places)


@pytest.mark.parametrize("steps,data,error,words", [
    (12345, (X, Y), ValueError, "12345, which is no step"),
    ([KFold(3), Ridge()], ("spectra", "targets"), TypeError, "X must be an array"),
])
def test_a_call_that_is_no_run_stores_nothing(tmp_path, steps, data, error, words):
    with pytest.raises(error, match=words):
        nirs4all.run(steps, data, workspace_path=tmp_path, save_charts=False, verbose=0)
    assert not [path for path in tmp_path.rglob("objects/**/*") if path.is_file() and path.name != "lock"]
    if (tmp_path / "catalog.sqlite").exists():
        with open_workspace(tmp_path) as stored:
            assert "completed" not in list(stored.results().runs["status"])


def test_a_matrix_alone_is_a_set_of_test_rows():
    dataset = read_dataset(X)
    np.testing.assert_array_equal(dataset.x({"partition": "test"}), X)
    assert len(dataset.x({"partition": "train"})) == 0
