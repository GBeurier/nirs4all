"""The callbacks of the user in the training of a Keras network."""

import json

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all

keras = pytest.importorskip("keras")
pytestmark = pytest.mark.tensorflow

rng = np.random.default_rng(1)
X = rng.normal(size=(24, 4))
Y = 3 + X[:, 0]


class Journal(keras.callbacks.Callback):
    """Counts its epochs, and writes them when a training ends."""

    def __init__(self, path):
        super().__init__()
        self.path, self.epochs = path, 0

    def on_epoch_end(self, epoch, logs=None):
        self.epochs += 1

    def on_train_end(self, logs=None):
        with open(self.path, "a") as file:
            file.write(json.dumps(self.epochs) + "\n")


def network():
    return keras.Sequential([keras.layers.Input((4, 1)), keras.layers.Flatten(), keras.layers.Dense(1)])


def run(model=None, **options):
    recipe = [KFold(2), {"model": model or network(), "train_params": {"batch_size": 12, **options}}]
    return nirs4all.run(recipe, (X, Y), verbose=0, save_artifacts=False)


def test_each_fit_has_a_new_copy_of_a_callback(tmp_path):
    journal = Journal(str(tmp_path / "epochs"))
    run(epochs=3, custom_callbacks=[journal])
    assert (tmp_path / "epochs").read_text().split() == ["3", "3", "3"]  # Two folds and the final fit.
    assert journal.epochs == 0


@pytest.mark.parametrize("place", ["custom_callbacks", "fit"])
def test_an_early_stop_of_the_user_replaces_the_default_one(tmp_path, place):
    own = [Journal(str(tmp_path / "epochs")), keras.callbacks.EarlyStopping(monitor="val_loss", patience=1, min_delta=1e9)]
    run(epochs=30, patience=20, **{place: {"callbacks": own} if place == "fit" else own})
    assert (tmp_path / "epochs").read_text().split() == ["2", "2", "2"]


def test_the_callbacks_of_both_places_work_together(tmp_path):
    run(epochs=2, fit={"callbacks": Journal(str(tmp_path / "fit"))}, custom_callbacks=[Journal(str(tmp_path / "own"))])
    assert (tmp_path / "fit").read_text() == (tmp_path / "own").read_text() == "2\n2\n2\n"


@pytest.mark.parametrize("options", [{"custom_callbacks": [print]}, {"fit": {"callbacks": [print]}}])
def test_what_is_no_keras_callback_is_refused(options):
    with pytest.raises(Exception, match="`custom_callbacks` and `callbacks` of `fit` take objects of `keras.callbacks.Callback`"):
        run(epochs=1, **options)


def test_a_network_of_pytorch_takes_no_callback():
    pytest.importorskip("torch")
    from nirs4all.operators.models.pytorch.nicon import nicon

    with pytest.raises(Exception, match="takes callbacks of Keras, and the network"):
        run(nicon, epochs=1, custom_callbacks=[keras.callbacks.TerminateOnNaN()])
