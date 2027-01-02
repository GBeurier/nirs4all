"""A network learns with the loss of the user: a function, an object or a class."""

import numpy as np
import pytest
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all
from nirs4all.utils.backend import framework

rng = np.random.default_rng(1)
X = rng.normal(size=(60, 4))
Y = 3 + X[:, 0]


def quantile_loss(outputs, targets):
    """With nine tenths, the network learns a value that is larger than most targets."""
    error = targets - outputs
    return (0.9 * error * (error > 0) - 0.1 * error * (error < 0)).mean()


def keras_quantile_loss(targets, outputs):
    import keras

    error = targets - outputs
    return keras.ops.mean(keras.ops.maximum(0.9 * error, -0.1 * error))


@framework("jax")
def flax_constant(input_shape, params):
    import flax.linen as nn

    class Constant(nn.Module):
        @nn.compact
        def __call__(self, x, train=False):
            return 0 * x.reshape(len(x), -1)[:, :1] + self.param("value", nn.initializers.zeros, (1,))

    return Constant()


def torch_constant():
    import torch

    class Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return 0 * x[:, :1] + self.value

    return Constant()


def keras_constant():
    import keras

    return keras.Sequential([keras.layers.Input((4, 1)), keras.layers.Flatten(), keras.layers.Dense(1, kernel_constraint=lambda weights: 0 * weights, kernel_initializer="zeros")])


def learned(model, loss, **options):
    """The value of a network that answers the same number for each row."""
    recipe = [KFold(2), {"model": model, "train_params": {"epochs": 150, "batch_size": 60, "lr": 0.05, "loss": loss, **options}}]
    return nirs4all.run(recipe, (X, Y), verbose=0, save_artifacts=False)


@pytest.mark.parametrize(
    ("library", "make", "loss"),
    [("torch", torch_constant, quantile_loss), ("keras", keras_constant, keras_quantile_loss), ("flax", lambda: flax_constant, quantile_loss)],
)
def test_a_function_is_the_loss(library, make, loss, tmp_path):
    pytest.importorskip(library)
    if library == "torch":
        pytest.importorskip("torch")
    local = eval("lambda *pair: loss(*pair)", {"loss": loss})  # No import finds this one.
    found = []
    for given in (loss, local):
        result = learned(make(), given)
        found.append(float(np.ravel(result.predict(X)["y_pred"])[0]))
        path = result.export(tmp_path / "model.n4a")
        np.testing.assert_allclose(np.ravel(nirs4all.predict(path, X).y_pred), found[-1], rtol=1e-6)
    assert found[0] == pytest.approx(found[1], rel=1e-6)
    assert np.quantile(Y, 0.75) < found[0] < Y.max()


def test_an_object_or_a_class_is_the_loss():
    torch = pytest.importorskip("torch")
    by_name, by_object, by_class = (np.ravel(learned(torch_constant(), loss).predict(X)["y_pred"]) for loss in ("L1Loss", torch.nn.L1Loss(), torch.nn.L1Loss))
    np.testing.assert_array_equal(by_name, by_object)
    np.testing.assert_array_equal(by_name, by_class)


def test_a_keras_object_is_the_loss():
    keras = pytest.importorskip("keras")
    by_name, by_object = (np.ravel(learned(keras_constant(), loss).predict(X)["y_pred"]) for loss in ("mae", keras.losses.MeanAbsoluteError()))
    np.testing.assert_allclose(by_name, by_object, rtol=1e-6)


def test_a_loss_of_classes_reads_whole_numbers():
    torch = pytest.importorskip("torch")

    def smoothed(outputs, classes):
        assert classes.dtype == torch.int64 and classes.ndim == 1
        return torch.nn.functional.cross_entropy(outputs, classes, label_smoothing=0.1)

    recipe = [StratifiedKFold(3), {"model": torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4, 2)), "train_params": {"epochs": 60, "lr": 0.05, "loss": smoothed}}]
    result = nirs4all.run(recipe, (X, np.where(X[:, 0] > 0, "high", "low")), verbose=0, save_artifacts=False)
    assert result.cv_best["rank_score"] > 0.85


def test_a_search_compares_losses():
    pytest.importorskip("torch")
    recipe = [KFold(2), {"model": torch_constant(), "train_params": {"epochs": 100, "lr": 0.05}, "finetune_params": {"n_trials": 2, "approach": "grouped", "train_params": {"loss": ["mse", quantile_loss]}}}]
    assert nirs4all.run(recipe, (X, Y), verbose=0, save_artifacts=False).num_predictions > 0
