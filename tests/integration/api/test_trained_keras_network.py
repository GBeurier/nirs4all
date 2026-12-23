"""A Keras network that was trained before the run keeps its weights in every fold, and the run says so."""

import warnings

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all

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
        return result.cv_best_score, [str(item.message) for item in caught if "trained before this run" in str(item.message)]

    keras.utils.set_random_seed(0)
    network = keras.Sequential([keras.Input((20,)), keras.layers.Dense(64, activation="relu"), keras.layers.Dense(1)])
    network.compile(optimizer=keras.optimizers.Adam(0.01), loss="mse")
    fresh, silent = run(network, "fresh")
    assert silent == []

    network.fit(X, y, epochs=100, verbose=0)
    seen, messages = run(network, "trained")
    assert len(messages) == 1 and "Sequential" in messages[0]
    assert seen < 0.5 * fresh  # The score that the warning is about.
