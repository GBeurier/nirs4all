"""Keras networks in a run: one that was trained before, the shares of a sigmoid, and the network of a search."""

import warnings

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import open_workspace
from tests._core_reads import lines, searches

pytestmark = pytest.mark.tensorflow


def test_a_trained_keras_network_gives_a_warning_and_a_new_one_does_not(tmp_path):
    keras = pytest.importorskip("keras")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 20)).astype(np.float32)
    y = (X[:, 0] + rng.normal(size=60)).astype(np.float32)

    def run(network, name):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = nirs4all.run([KFold(3), {"model": network, "train_params": {"epochs": 1, "batch_size": 16}}], (X, y),
                                  verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / name)
        return result.best.score(), [str(item.message) for item in caught if "trained before this run" in str(item.message)]

    keras.utils.set_random_seed(0)
    network = keras.Sequential([keras.Input((20,)), keras.layers.Dense(64, activation="relu"), keras.layers.Dense(1)])
    network.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
    fresh, silent = run(network, "fresh")
    assert silent == []

    network.fit(X, y, epochs=100, verbose=0)
    seen, messages = run(network, "trained")
    assert len(messages) == 1 and "Sequential" in messages[0]
    assert seen < 0.5 * fresh  # The score that the warning is about.


def test_the_probabilities_of_a_sigmoid_are_those_of_the_second_class(tmp_path):
    """The output p of the network is the share of the larger class number. The training is repeated here by hand."""
    keras = pytest.importorskip("keras")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(48, 5))
    y = np.where(X[:, 0] + 0.5 * rng.normal(size=48) > 0.3, 9, 4)
    network = keras.Sequential([keras.Input((5,)), keras.layers.Dense(1, activation="sigmoid", kernel_initializer="zeros")])
    network.compile(optimizer=keras.optimizers.SGD(0.5), loss="binary_crossentropy")
    step = {"model": network, "train_params": {"epochs": 40, "batch_size": 64, "validation_split": 0, "best_model_memory": False}}
    with nirs4all.run([KFold(3), step], (X, y), verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "work") as result:
        assert np.isfinite(result.best.score())

    def by_hand(train, rows):
        design, weights = np.column_stack([X, np.ones(48)]), np.zeros(6)
        for _ in range(40):
            weights -= 0.5 / len(train) * design[train].T @ (1 / (1 + np.exp(-design[train] @ weights)) - (y[train] == 9))
        return 1 / (1 + np.exp(-design[rows] @ weights))

    with open_workspace(tmp_path / "work") as workspace:
        for fold, (train, held) in enumerate(KFold(3).split(X)):
            row, = lines(workspace.results(), partition="cv", fold=f"fold{fold}")
            np.testing.assert_array_equal(np.ravel(row["measured"]), y[held])
            share = by_hand(train, held)
            np.testing.assert_allclose(np.reshape(row["probabilities"], (-1, 2)), np.column_stack([1 - share, share]), atol=1e-4)


def test_the_final_network_has_the_filters_of_its_trial(tmp_path):
    pytest.importorskip("keras")
    import joblib

    from nirs4all.operators.models.tensorflow.nicon import customizable_nicon

    rng = np.random.default_rng(43)
    X = rng.uniform(-0.2, 1, size=(24, 64))
    y = 2 * X[:, 0] + X[:, 1] + 4
    sizes = {"kernel_size1": 5, "kernel_size2": 5, "kernel_size3": 3, "strides1": 3, "strides2": 2, "strides3": 2, "filters2": 8, "filters3": 4, "dense_units": 4}
    step = {"model": customizable_nicon, "model_params": sizes, "train_params": {"epochs": 1, "batch_size": 4}, "finetune_params": {"n_trials": 1, "sampler": "random", "model_params": {"filters1": [3, 5]}}}
    with nirs4all.run([KFold(2), step], {"train_x": X[:20], "train_y": y[:20], "test_x": X[20:], "test_y": y[20:]}, verbose=0, save_charts=False, save_artifacts=False, random_state=0) as result:
        trial, = searches(result)[-1]["trials"]  # The search of the final model.
        filters = trial["params"]["filters1"]
        assert np.isfinite(trial["score"]) and filters in (3, 5) and result.best.search["params"] == {"filters1": filters}
        fitted = joblib.load(result.export_model(tmp_path / "network.joblib"))
        assert [layer.filters for layer in fitted.model.layers if hasattr(layer, "filters")][0] == filters
        final, = lines(result, partition="test", fold="refit")
        replayed = nirs4all.predict(result.export(tmp_path / "tuned.n4a"), X[20:])
    np.testing.assert_allclose(np.ravel(replayed.predicted), np.ravel(final["predicted"]), rtol=1e-6)
