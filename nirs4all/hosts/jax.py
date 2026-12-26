"""Flax networks of JAX in a run of Core. The training loop is the one of `JaxModelController`."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from .networks import Network, NetworkHost, has_base


class JaxNetwork(Network):
    """A `flax.linen.Module`."""

    framework = "jax"
    framework_module = "jax"
    library = "flax"
    training = frozenset({"epochs", "verbose", "batch_size", "patience", "validation_split", "optimizer", "lr", "learning_rate", "loss"})

    @staticmethod
    def is_model(cls: type) -> bool:
        return has_base(cls, "flax", "Module")

    def _train(self, network: Any, x: np.ndarray, y: np.ndarray, task: Any) -> Any:
        from nirs4all.controllers.models.jax.data_prep import JaxDataPreparation
        from nirs4all.controllers.models.jax_model import JaxModelController

        options = {key: value for key, value in self.options.items() if key != "validation_split"}
        if str(options.pop("optimizer", "adam")).lower() != "adam":
            raise ValueError(f"A JAX network trains with Adam. Remove `optimizer: {self.options['optimizer']!r}`, and write its learning rate as `lr`.")
        options["lr"] = options.pop("learning_rate", options.get("lr", 0.001))
        train, watch = self._watched(y)
        blocks = [JaxDataPreparation.prepare_data(x[rows], y[rows]) for rows in (train, watch) if rows is not None]
        controller = JaxModelController()
        if self.start is not None:  # The training makes its first weights itself: these replace them.
            make, weights = controller._create_train_state, self.start._weights()
            vars(controller)["_create_train_state"] = lambda *args: make(*args).replace(**weights)
        return controller._train_model(network, *(part for block in blocks for part in block), **options, task_type=task)

    def _continued(self, network: Any, start: Network) -> Any:
        super()._continued(network, start)
        return network

    def _values(self, x: np.ndarray) -> np.ndarray:
        from nirs4all.controllers.models.jax.data_prep import JaxDataPreparation
        from nirs4all.controllers.models.jax_model import JaxModelController

        return JaxModelController()._predict_model(self.model, JaxDataPreparation.prepare_features(x))

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        from nirs4all.controllers.models.jax.data_prep import JaxDataPreparation
        from nirs4all.controllers.models.jax_model import JaxModelController

        found = JaxModelController()._predict_proba_model(self.model, JaxDataPreparation.prepare_features(x))
        assert found is not None
        # A network with more outputs than classes learns the first ones.
        found = found[:, : len(self.classes_)]
        return np.asarray(found / found.sum(axis=1, keepdims=True))

    def _class_numbers(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._probabilities(x).argmax(axis=1))

    def _weights(self) -> Any:
        import jax

        return jax.tree_util.tree_map(np.asarray, {"params": self.model.state.params, "batch_stats": self.model.state.batch_stats})

    def _with_weights(self, network: Any, weights: Any) -> Any:
        from nirs4all.controllers.models.jax_wrapper import JaxModelWrapper

        return JaxModelWrapper(network, SimpleNamespace(**weights, apply_fn=network.apply), is_classification=hasattr(self, "classes_"))


class JaxHost(NetworkHost):
    """Runs the Flax networks of a recipe."""

    network = JaxNetwork
