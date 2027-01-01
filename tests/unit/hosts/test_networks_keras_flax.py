"""TensorFlow and JAX networks in a run of Core, beside a training by hand."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.preprocessing import StandardScaler

from nirs4all.hosts import PythonHost
from nirs4all.utils.backend import framework, is_available

from .test_networks import CLASSES, FOLDS, ROWS, X, Y, data, descent, held_out, predicted

needs = {name: pytest.mark.skipif(not is_available(name), reason=f"needs {name}") for name in ("tensorflow", "jax")}


@framework("tensorflow")
def keras_line(input_shape, params):
    import keras

    layers = [keras.layers.Input(input_shape), keras.layers.Flatten()]
    if "width" in params:
        layers += [keras.layers.Dense(params["width"], activation="tanh"), keras.layers.Dropout(0.2)]
    start = "glorot_uniform" if "width" in params else "zeros"
    return keras.Sequential([*layers, keras.layers.Dense(params.get("outputs", 1), activation=params.get("activation"), kernel_initializer=start)])


@framework("jax")
def flax_line(input_shape, params):
    import flax.linen as nn

    from nirs4all.operators.models.jax.nicon import DynamicModel, Flatten

    hidden = [nn.Dense(params["width"]), nn.tanh] if "width" in params else []
    return DynamicModel(layers=[Flatten(), *hidden, nn.Dense(params.get("outputs", 1))])


FACTORIES = [pytest.param(keras_line, marks=needs["tensorflow"]), pytest.param(flax_line, marks=needs["jax"])]


def run(steps, y=Y):
    from nirs4all.hosts.jax import JaxHost
    from nirs4all.hosts.tensorflow import TensorFlowHost

    return run_pipeline(data(y), steps, host=PythonHost((TensorFlowHost(), JaxHost(), SklearnHost())))


@needs["tensorflow"]
@pytest.mark.parametrize("network", ["factory", "object", "compiled"])
def test_a_keras_network_learns_the_rows_of_each_fold(network):
    import keras

    model, options = keras_line, {"optimizer": "sgd", "lr": 0.05}
    if network != "factory":
        model = keras.Sequential([keras.layers.Input((6, 1)), keras.layers.Flatten(), keras.layers.Dense(1, kernel_initializer="zeros")])
    if network == "compiled":
        model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse")
        options = {}
    step = {"model": model, "params": {"epochs": 30, "batch_size": 64, "validation_split": 0, "best_model_memory": False, **options}}
    result = run([StandardScaler(), step])
    expected = np.empty(ROWS)
    for train, held in FOLDS:
        scaler = StandardScaler().fit(X[train])
        expected[held] = descent(scaler.transform(X[train]), Y[train], 30, 0.05)(scaler.transform(X[held]))
    np.testing.assert_allclose(held_out(result), expected, atol=2e-5)


@pytest.mark.parametrize("model", FACTORIES)
def test_the_final_network_starts_from_the_weights_of_the_named_fold(model):
    """With a learning rate of 0, the final network is the one of the fold."""
    step = {"model": model, "params": {"epochs": 5, "batch_size": 64, "lr": 0.05}, "refit_params": {"warm_start": True, "warm_start_fold": "fold1", "epochs": 1, "lr": 0.0}}
    result = run([step])
    numbers = predicted(result)
    for fold, (_, held) in enumerate(FOLDS):
        same = np.allclose(numbers[held], held_out(result)[held], atol=1e-5)
        assert same == (fold == 1)


@needs["jax"]
@pytest.mark.parametrize("loss", [None, "mse", "mae"])
def test_a_flax_network_starts_from_the_seed_of_each_fit(loss):
    import jax
    import jax.numpy as jnp
    import optax

    class Spy(PythonHost):
        def __call__(self, fields, x, y, state):
            import json

            call = json.loads(fields)
            if call["action"] == "fit":
                seeds.append((call["task"]["fold_id"], call["task"]["seed"]))
            return super().__call__(fields, x, y, state)

    from nirs4all.hosts.jax import JaxHost

    seeds: list = []
    result = run_pipeline(data(), [{"model": flax_line, "params": {"epochs": 5, "batch_size": 64, "lr": 0.05, **({"loss": loss} if loss else {})}}], host=Spy((JaxHost(), SklearnHost())))
    expected = np.empty(ROWS)
    network = flax_line((6, 1), {})
    error = jnp.abs if loss == "mae" else jnp.square
    for fold, seed in seeds[:3]:
        train, held = FOLDS[int(fold.rsplit(":", 1)[1])]
        rows, target = jnp.array(X[train][:, :, None], jnp.float32), jnp.array(Y[train][:, None], jnp.float32)
        _, start = jax.random.split(jax.random.PRNGKey(seed))
        params = network.init(start, jnp.ones((1, 6, 1)))["params"]
        adam = optax.adam(0.05)
        state = adam.init(params)
        for _ in range(5):
            gradient = jax.grad(lambda p, rows=rows, target=target: jnp.mean(error(network.apply({"params": p}, rows) - target)))(params)
            step, state = adam.update(gradient, state, params)
            params = optax.apply_updates(params, step)
        expected[held] = np.asarray(network.apply({"params": params}, jnp.array(X[held][:, :, None], jnp.float32)))[:, 0]
    np.testing.assert_allclose(held_out(result), expected, atol=1e-4)


@pytest.mark.parametrize("model", FACTORIES)
def test_the_seed_of_core_repeats_a_run(model):
    steps = [{"model": model, "params": {"epochs": 3, "batch_size": 5, "width": 4}}]
    first, second = run(steps), run(steps)
    np.testing.assert_array_equal(held_out(first), held_out(second))
    np.testing.assert_array_equal(predicted(first), predicted(second))


@pytest.mark.parametrize("model", FACTORIES)
@pytest.mark.parametrize("outputs", [1, 2])
@pytest.mark.parametrize("labels", [CLASSES, np.where(CLASSES == 7, "ripe", "green")], ids=["numbers", "text"])
def test_a_classifier_gives_the_classes_of_the_user(model, outputs, labels):
    end = {"activation": "softmax" if outputs == 2 else "sigmoid"} if model is keras_line else {}
    result = run([{"model": model, "params": {"epochs": 25, "batch_size": 4, "lr": 0.05, "outputs": outputs, **end}}], labels)
    answer = result.predict(X)
    found = np.array(answer.get("labels") or answer["outputs"][0]["predictions"][0]["values"]).reshape(-1)
    assert np.mean(found == labels) > 0.9
    block, = answer["classification_probabilities"]
    shares = np.array(block["values"])
    np.testing.assert_allclose(shares.sum(axis=1), 1)
    names = np.array(answer.get("class_labels") or [int(name) for name in block["class_labels"]])
    np.testing.assert_array_equal(names[shares.argmax(axis=1)], found)


@pytest.mark.parametrize("model", FACTORIES)
def test_a_saved_network_predicts_and_retrains_in_another_process(model, tmp_path):
    result = run([StandardScaler(), {"model": model, "params": {"epochs": 4, "width": 3}}])
    result.export(tmp_path / "model.n4a")
    np.save(tmp_path / "expected.npy", predicted(result))
    code = """
import sys, numpy as np
from nirs4all_core._native_pipeline import NativePipeline
from nirs4all.hosts import PythonHost
from tests.unit.hosts.test_networks import data, predicted
model = NativePipeline.load(f"{sys.argv[1]}/model.n4a", host=PythonHost())
expected = np.load(f"{sys.argv[1]}/expected.npy")
np.testing.assert_allclose(predicted(model), expected, rtol=0, atol=1e-12)
np.testing.assert_allclose(predicted(model.retrain(data())), expected, rtol=0, atol=1e-12)
"""
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=os.getcwd(), check=False)
    assert done.returncode == 0, done.stderr[-3000:]


@needs["tensorflow"]
def test_logits_are_read_with_the_loss_of_the_network():
    import keras

    from nirs4all.hosts.tensorflow import TensorFlowNetwork

    model = keras.Sequential([keras.layers.Input((6, 1)), keras.layers.Flatten(), keras.layers.Dense(2, kernel_initializer="zeros")])
    model.compile(optimizer=keras.optimizers.SGD(0.5), loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    result = run([{"model": model, "params": {"epochs": 100, "batch_size": 64, "validation_split": 0}}], CLASSES)
    design, truth, weights = np.column_stack([X, np.ones(ROWS)]), np.eye(2)[(CLASSES == 7).astype(int)], np.zeros((7, 2))
    for _ in range(100):  # A softmax regression by hand.
        powers = np.exp(design @ weights)
        weights -= 0.5 / ROWS * design.T @ (powers / powers.sum(axis=1, keepdims=True) - truth)
    powers = np.exp(design @ weights)
    shares = np.array(result.predict(X)["classification_probabilities"][0]["values"])
    np.testing.assert_allclose(shares, powers / powers.sum(axis=1, keepdims=True), atol=1e-4)
    network = TensorFlowNetwork(f"{__name__}.keras_line", {"epochs": 1, "outputs": 2})
    network.seed = 1
    network.fit(X, CLASSES)
    with pytest.raises(ValueError, match="End it with a softmax"):
        network.predict(X)  # This line stays at 0 for every class.
    network.model.set_weights([np.eye(6, 2), np.zeros(2)])
    with pytest.raises(ValueError, match="End it with a softmax"):
        network.predict(X)


@needs["tensorflow"]
def test_a_loss_on_logits_stays_on_logits():
    """Keras writes this option in the configuration of the loss, and the targets of a run are class numbers."""
    import keras

    from nirs4all.hosts.tensorflow import TensorFlowNetwork, _from_logits

    for loss in (keras.losses.CategoricalCrossentropy, keras.losses.SparseCategoricalCrossentropy):
        for logits in (True, False):
            model = keras.Sequential([keras.layers.Input((6, 1)), keras.layers.Flatten(), keras.layers.Dense(2)])
            model.compile(optimizer="adam", loss=loss(from_logits=logits))
            network = TensorFlowNetwork(f"{__name__}.keras_line", {"epochs": 1})
            network.classes_ = np.array([3, 7])
            assert _from_logits(network._settings(model, {})["loss"]) is logits


def test_a_library_of_another_distribution_has_a_version(monkeypatch):
    """`tensorflow-cpu` installs the module `tensorflow`."""
    from nirs4all.hosts import networks

    def absent(name):
        raise networks.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(networks.metadata, "version", absent)
    assert networks._version("numpy") == np.__version__


@needs["jax"]
def test_a_flax_network_has_one_optimizer_and_the_losses_of_its_task():
    with pytest.raises(ValueError, match="trains with Adam"):
        run([{"model": flax_line, "params": {"optimizer": "SGD"}}])
    with pytest.raises(ValueError, match="Unknown JAX loss 'mse' for a classification. Use 'crossentropy'"):
        run([{"model": flax_line, "params": {"loss": "mse", "outputs": 3}}], np.arange(ROWS) % 3)


@pytest.mark.parametrize("model", FACTORIES)
def test_the_rows_that_watch_do_not_train(model):
    from nirs4all.hosts.jax import JaxNetwork
    from nirs4all.hosts.tensorflow import TensorFlowNetwork

    made, options = (TensorFlowNetwork, {"optimizer": "sgd"}) if model is keras_line else (JaxNetwork, {})
    watch, y = np.arange(5), Y.copy()
    y[watch] += 1000

    def error(watch):
        network = made(f"{__name__}.{model.__name__}", {"epochs": 100, "lr": 0.05, "batch_size": 64, **options})
        network.seed = 1
        network.fit(X, y, *([] if watch is None else [watch]))
        return np.abs(np.ravel(network.predict(X)) - Y)[5:].max()

    assert error(watch) < 5 < error(None)


@framework("tensorflow")
def recorded(input_shape, params):
    """Notes the calls of a training, in place of a network of Keras."""
    calls = params["calls"]
    return SimpleNamespace(output_shape=(None, 1), loss="mae", compile=lambda **given: calls.append(given), fit=lambda x, y, **given: calls.append({**given, "rows": len(x)}))


def test_the_settings_of_a_step_reach_compile_and_fit_of_keras(monkeypatch):
    """Without TensorFlow: the classes of Keras are names here, and the network keeps what it receives."""
    from nirs4all.hosts.tensorflow import TensorFlowNetwork

    kinds = {name: type(name, (), {"__init__": lambda self, **given: vars(self).update(given)}) for name in ("EarlyStopping", "ReduceLROnPlateau", "Callback")}
    optimizers = SimpleNamespace(SGD=lambda learning_rate: ("SGD", learning_rate))
    library = SimpleNamespace(keras=SimpleNamespace(callbacks=SimpleNamespace(**kinds), optimizers=optimizers), random=SimpleNamespace(set_seed=lambda seed: None))
    monkeypatch.setitem(sys.modules, "tensorflow", library)
    calls: list[dict] = []
    options = {
        "compile": {"optimizer": "sgd", "learning_rate": 0.01, "loss": "mae"}, "fit": {"epochs": 1, "batch_size": 4},
        "early_stopping": {"patience": 3}, "reduce_lr_on_plateau": True, "reduce_lr_on_plateau_params": {"factor": 0.1, "min_lr": 0.0005}, "best_model_memory": False,
    }
    for watch, rows in ((np.arange(4), ROWS - 4), (None, ROWS)):  # A fold, whose rows are watched, and the last fit.
        calls.clear()
        TensorFlowNetwork(f"{__name__}.recorded", {**options, "calls": calls}).fit(X, Y, watch)
        compiled, fitted = calls
        assert (compiled["optimizer"], compiled["loss"]) == (("SGD", 0.01), "mae")
        assert (fitted["epochs"], fitted["batch_size"], fitted["rows"]) == (1, 4, rows)
        assert ("validation_data" in fitted) == (watch is not None)
        stop, rate = fitted["callbacks"]
        assert (type(stop).__name__, stop.patience, stop.restore_best_weights) == ("EarlyStopping", 3, True)
        assert (type(rate).__name__, rate.factor, rate.min_lr) == ("ReduceLROnPlateau", 0.1, 0.0005)
