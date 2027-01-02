"""Keras networks of TensorFlow in a run of Core: their training settings and their predictions."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from nirs4all.core.logging import get_logger
from nirs4all.utils.backend import is_gpu_available

from .networks import Network, NetworkHost, Rows, has_base, read_loss

logger = get_logger(__name__)

OPTIMIZERS = ("Adam", "SGD", "RMSprop", "Adagrad", "Adadelta", "Adamax", "Nadam")
#: The arguments of `model.compile` that a step can name without `compile`.
SETTINGS = ("optimizer", "loss", "metrics")
#: The arguments of `model.fit` with the values of a step that names none.
FIT = {"epochs": 100, "batch_size": 32, "verbose": 0}


class TensorFlowNetwork(Network):
    """A `keras.Model`. A fifth of the rows of each fit watches the training, unless `validation_split` says otherwise."""

    framework = "tensorflow"
    framework_module = "tensorflow"
    library = "tensorflow"
    training = frozenset({
        *FIT, *SETTINGS, "patience", "validation_split", "lr", "learning_rate", "compile", "fit", "early_stopping", "cyclic_lr", "cyclic_lr_params",
        "reduce_lr_on_plateau", "reduce_lr_on_plateau_params", "best_model_memory", "custom_callbacks",
    })

    @staticmethod
    def is_model(cls: type) -> bool:
        return has_base(cls, "keras", "Model")

    @staticmethod
    def is_trained(model: Any) -> bool:
        return int(getattr(getattr(model, "optimizer", None), "iterations", 0)) > 0

    def _channels_read(self, network: Any) -> int | None:
        declared = getattr(network, "input_shape", None)  # A network without an `Input` has none before its first rows.
        if not isinstance(declared, tuple):
            return None
        return declared[2] if len(declared) == 3 else 0 if len(declared) == 2 else None

    def _train(self, network: Any, rows: Rows, watch: Rows | None) -> Any:
        options = dict(self.options)
        fit = {**FIT, **options.pop("fit", {}), **{key: options.pop(key) for key in FIT if key in options}}
        if "validation_split" in fit:
            raise ValueError("`validation_split` is an option of the step: write it beside `fit`, and not inside it.")
        if watch is not None:
            options.setdefault("patience", 10)
            fit["validation_data"] = (watch[0], watch[1].astype(np.float32))
        if fit["verbose"] and not is_gpu_available("tensorflow"):
            logger.warning("No GPU detected. Training a TensorFlow network on the processor may be slow.")
        network.compile(**self._settings(network, options))
        network.fit(rows[0], rows[1].astype(np.float32), **{**fit, "callbacks": callbacks(options, fit.get("callbacks", []), int(fit["verbose"]))})
        self.logits = _from_logits(network.loss)
        return network

    def _settings(self, network: Any, options: dict[str, Any]) -> dict[str, Any]:
        """What `model.compile` receives: what the step names, then what the network had, then what fits the task."""
        named = {**options.get("compile", {}), **{key: options[key] for key in SETTINGS if key in options}}
        rate = named.pop("learning_rate", named.pop("lr", None))
        rate = options.get("learning_rate", options.get("lr", rate))
        classifies = hasattr(self, "classes_")
        one_output = (getattr(network, "output_shape", None) or [0])[-1] == 1
        if not getattr(network, "compiled", False):
            if rate is None and ("compile" not in options or options.get("cyclic_lr")):
                rate = 0.001
            kept: dict[str, Any] = {"optimizer": "adam", "loss": "mse", "metrics": ["mae", "mse"]}
            if classifies and not one_output:  # The targets are class numbers.
                kept |= {"loss": "sparse_categorical_crossentropy", "metrics": ["accuracy"]}
            elif classifies:
                kept |= {"loss": "binary_crossentropy", "metrics": ["accuracy", "auc"]}
        else:
            kept = {"metrics": ["accuracy"] if classifies else ["mae", "mse"], **{key: value for key, value in network._compile_config.config.items() if value is not None}}
            if rate is not None and "optimizer" not in named:
                kept["optimizer"] = type(kept["optimizer"]).from_config({**kept["optimizer"].get_config(), "learning_rate": rate})
            loss = kept.get("loss")
            if classifies and "sparse" not in str(loss).lower() and not one_output:
                if loss not in (None, "categorical_crossentropy") and "loss" not in named:
                    warnings.warn(f"The targets of a run are class numbers, so the network is trained with 'sparse_categorical_crossentropy' and not with {loss!r} of model.compile(). "
                                  "To choose the loss, write 'loss' in train_params.", stacklevel=2)
                chosen = _sparse_loss(from_logits=True) if _from_logits(loss) else "sparse_categorical_crossentropy"
                kept.update(loss=chosen, metrics=["accuracy"], weighted_metrics=None)
        settings = {**kept, **named}
        settings["loss"] = read_loss(settings.get("loss"))
        if rate is not None and isinstance(settings["optimizer"], str):
            settings["optimizer"] = _optimizer(settings["optimizer"], rate)
        return settings

    def _values(self, x: np.ndarray) -> np.ndarray:
        found = np.asarray(self.model.predict(x, verbose=0))
        return found.reshape(len(found), -1)

    def _class_numbers(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._probabilities(x).argmax(axis=1))

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        found, classes = self._values(x).astype(float), len(self.classes_)
        if found.shape[1] != 1 and found.shape[1] < classes:
            raise ValueError(f"The network has {found.shape[1]} outputs for {classes} classes. Give it one output per class.")
        if found.shape[1] == 1 and classes > 2:
            raise ValueError(f"The network has one output for {classes} classes. Give it one output per class, with a softmax.")
        if self.logits:
            found = np.exp(-np.logaddexp(0, -found)) if found.shape[1] == 1 else np.exp(found - found.max(axis=1, keepdims=True))
        elif not (found >= 0).all() or not ((found <= 1).all() if found.shape[1] == 1 else (found.sum(axis=1) > 0).all()):
            raise ValueError("The outputs of the network are not probabilities. End it with a softmax, or with a sigmoid for one output, or use a loss with `from_logits=True`.")
        if found.shape[1] == 1:
            return np.column_stack([1 - found, found])
        found = found[:, :classes]
        return np.asarray(found / found.sum(axis=1, keepdims=True))

    def _weights(self) -> Any:
        return self.model.get_weights()

    def _with_weights(self, network: Any, weights: Any) -> Any:
        network(self._layout(np.zeros((1, *self.given))))  # Makes the layers that wait for the rows.
        network.set_weights(weights)
        return network


def _from_logits(loss: Any) -> bool:
    """Whether a loss reads logits. Keras 3.16 keeps the option in the configuration alone."""
    settings = loss.get_config() if hasattr(loss, "get_config") else {}
    return bool(settings.get("from_logits", getattr(loss, "from_logits", False)))


def _sparse_loss(**options: Any) -> Any:
    from tensorflow import keras

    return keras.losses.SparseCategoricalCrossentropy(**options)


def _optimizer(name: str, rate: float) -> Any:
    from tensorflow import keras

    found = {known.lower(): known for known in OPTIMIZERS}.get(name.lower())
    if found is None:
        raise ValueError(f"Unknown optimizer `{name}`. Use one of {', '.join(OPTIMIZERS)}, or an optimizer object of Keras.")
    return getattr(keras.optimizers, found)(learning_rate=rate)


def callbacks(options: dict[str, Any], given: list[Any], verbose: int) -> list[Any]:
    """The callbacks of a training: an early stop, a changing learning rate, the best weights at the end, then new copies of those of the user."""
    from tensorflow import keras

    made: list[Any] = []
    own = [read_loss(callback) for callback in [*given, *options.get("custom_callbacks", [])]]
    for callback in own:
        if not isinstance(callback, keras.callbacks.Callback):
            raise ValueError(f"`custom_callbacks` and `callbacks` of `fit` take objects of `keras.callbacks.Callback`, and not {callback!r}.")
    stop = dict(options.get("early_stopping", {}))
    if (stop or options.get("patience")) and not any(isinstance(callback, keras.callbacks.EarlyStopping) for callback in own):
        made.append(keras.callbacks.EarlyStopping(**{"monitor": "val_loss", "patience": options.get("patience", 10), "restore_best_weights": True, "verbose": int(verbose > 0), **stop}))
    if options.get("cyclic_lr"):
        cycle = {"base_lr": 0.001, "max_lr": 0.006, "step_size": 2000, **options.get("cyclic_lr_params", {})}
        steps = iter(range(1, 2**62))

        def change_rate(batch: int, logs: Any) -> None:
            position = next(steps) / cycle["step_size"]
            distance = abs(position - 2 * np.floor(1 + position / 2) + 1)
            made[at].model.optimizer.learning_rate = cycle["base_lr"] + (cycle["max_lr"] - cycle["base_lr"]) * max(0.0, 1 - distance)

        at = len(made)
        made.append(keras.callbacks.LambdaCallback(on_train_batch_end=change_rate))
    if options.get("reduce_lr_on_plateau"):
        made.append(keras.callbacks.ReduceLROnPlateau(**{
            "monitor": "val_loss", "factor": 0.5, "patience": 5, "min_lr": 1e-7, "verbose": int(verbose > 0), **options.get("reduce_lr_on_plateau_params", {})}))
    if options.get("best_model_memory", True):
        made.append(_best_weights())
    return [*made, *own]


def _best_weights() -> Any:
    """Give the network the weights of its best epoch when the training ends."""
    from tensorflow import keras

    class BestWeights(keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.loss, self.weights = float("inf"), None

        def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
            loss = logs.get("val_loss", logs.get("loss"))
            if loss < self.loss:
                self.loss, self.weights = loss, self.model.get_weights()

        def on_train_end(self, logs: Any = None) -> None:
            if self.weights is not None:
                self.model.set_weights(self.weights)

    return BestWeights()


class TensorFlowHost(NetworkHost):
    """Runs the Keras networks of a recipe."""

    network = TensorFlowNetwork
    watched = 0.2
