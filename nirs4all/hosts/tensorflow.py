"""Keras networks of TensorFlow in a run of Core. The training is the one of `TensorFlowModelController`."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from .networks import Network, NetworkHost, Rows, has_base


class TensorFlowNetwork(Network):
    """A `keras.Model`. A fifth of the rows of each fit watches the training, unless `validation_split` says otherwise."""

    framework = "tensorflow"
    framework_module = "tensorflow"
    library = "tensorflow"
    training = frozenset({
        "epochs", "verbose", "batch_size", "patience", "validation_split", "optimizer", "lr", "learning_rate", "loss", "metrics", "compile", "fit", "early_stopping", "cyclic_lr", "cyclic_lr_params",
        "reduce_lr_on_plateau", "reduce_lr_on_plateau_params", "best_model_memory",
    })

    @staticmethod
    def is_model(cls: type) -> bool:
        return has_base(cls, "keras", "Model")

    @staticmethod
    def is_trained(model: Any) -> bool:
        return int(getattr(getattr(model, "optimizer", None), "iterations", 0)) > 0

    def _train(self, network: Any, rows: Rows, watch: Rows | None, task: Any) -> Any:
        from nirs4all.controllers.models.tensorflow_model import TensorFlowModelController

        options: dict[str, Any] = {"verbose": 0, **self.options}
        if "validation_split" in options.get("fit", {}):
            raise ValueError("`validation_split` is an option of the step: write it beside `fit`, and not inside it.")
        options["validation_split"] = 0.0  # Core drew the rows that watch, and Keras draws no others.
        if watch is not None:
            options.setdefault("patience", 10)
        if "early_stopping" in options:
            options["early_stopping"] = dict(options["early_stopping"])  # The training writes in it.
        if getattr(network, "compiled", False):
            options["compile"] = self._compiled(network, options)
        else:
            if "compile" not in options:
                options = {"optimizer": "adam", "learning_rate": options.pop("lr", 0.001), **options}
            if hasattr(self, "classes_") and network.output_shape[-1] != 1:  # The targets are class numbers.
                named = {**options.get("compile", {}), **options}
                options |= {key: value for key, value in {"loss": "sparse_categorical_crossentropy", "metrics": ["accuracy"]}.items() if key not in named}
        controller = TensorFlowModelController()
        prepared = [array for part in (rows, watch) if part is not None for array in controller._prepare_data(*part, {})]
        model = controller._train_model(network, *prepared, **options, task_type=task)
        self.logits = bool(getattr(model.loss, "from_logits", False))
        return model

    def _compiled(self, network: Any, options: dict[str, Any]) -> dict[str, Any]:
        """The settings of `model.compile(...)`, except those that the step names."""
        named = {**options.pop("compile", {}), **{key: options.pop(key) for key in ("optimizer", "loss", "metrics") if key in options}}
        rate = options.pop("learning_rate", options.pop("lr", named.pop("learning_rate", named.pop("lr", None))))
        classifies = hasattr(self, "classes_")
        kept = {"metrics": ["accuracy"] if classifies else ["mae", "mse"], **{key: value for key, value in network._compile_config.config.items() if value is not None}}
        if rate is not None and "optimizer" in named:
            named["learning_rate"] = rate
        elif rate is not None:
            kept["optimizer"] = type(kept["optimizer"]).from_config({**kept["optimizer"].get_config(), "learning_rate": rate})
        loss = kept.get("loss")
        if classifies and "sparse" not in str(loss).lower() and (getattr(network, "output_shape", None) or [0])[-1] != 1:
            if loss not in (None, "categorical_crossentropy") and "loss" not in named:
                warnings.warn(f"The targets of a run are class numbers, so the network is trained with 'sparse_categorical_crossentropy' and not with {loss!r} of model.compile(). "
                              "To choose the loss, write 'loss' in train_params.", stacklevel=2)
            kept.update(loss="sparse_categorical_crossentropy", metrics=["accuracy"], weighted_metrics=None)
        return {**kept, **named}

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
        network(np.zeros((1, *self._shape()), dtype=np.float32))  # Makes the layers that wait for the rows.
        network.set_weights(weights)
        return network


class TensorFlowHost(NetworkHost):
    """Runs the Keras networks of a recipe."""

    network = TensorFlowNetwork
    watched = 0.2
