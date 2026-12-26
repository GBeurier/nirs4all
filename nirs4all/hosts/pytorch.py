"""PyTorch networks in a run of Core. The training loop is the one of `PyTorchModelController`."""

from __future__ import annotations

import inspect
import io
from typing import Any

import numpy as np

from .networks import Network, NetworkHost, has_base


class TorchNetwork(Network):
    """A `torch.nn.Module`, on the processor or on the GPU."""

    framework = "pytorch"
    framework_module = "torch"
    library = "torch"
    training = frozenset({"epochs", "verbose", "batch_size", "patience", "validation_split", "optimizer", "lr", "learning_rate", "loss", "device"})

    @staticmethod
    def is_model(cls: type) -> bool:
        return has_base(cls, "torch", "Module")

    @staticmethod
    def is_trained(model: Any) -> bool:
        return is_trained(model)

    def _shape(self) -> tuple[int, ...]:
        return (1, self.features)

    def _new(self) -> Any:
        network = super()._new()
        if self.template is None or getattr(network, "framework", None) != "pytorch" or next(network.parameters(), None) is not None:
            return network
        if "input_shape" not in inspect.signature(type(network)).parameters:
            return network
        # A network that waits for the number of features before it makes its layers.
        from nirs4all.controllers.models.factory import ModelFactory

        return ModelFactory.reconstruct_object(network, force_params={"input_shape": self._shape()})

    def _layout(self, network: Any, x: np.ndarray) -> np.ndarray:
        import torch

        # A convolution reads channels. The other network objects read a table.
        channels = self.template is None or any(isinstance(layer, torch.nn.Conv1d) for layer in network.modules())
        return super()._layout(network, x) if channels else x.astype(np.float32)

    def _train(self, network: Any, x: np.ndarray, y: np.ndarray, task: Any) -> Any:
        import torch

        from nirs4all.controllers.models.torch.data_prep import PyTorchDataPreparation
        from nirs4all.controllers.models.torch_model import PyTorchModelController

        if not isinstance(network, torch.nn.Module):
            raise TypeError(f"The factory `{self.name}` gives a {type(network).__name__}, and not a torch.nn.Module.")
        options = {key: value for key, value in self.options.items() if key != "validation_split"}
        options["lr"] = options.pop("learning_rate", options.get("lr", 0.001))
        train, watch = self._watched(y)
        blocks = [PyTorchDataPreparation.prepare_data(x[rows], y[rows]) for rows in (train, watch) if rows is not None]
        classes = len(self.classes_) if hasattr(self, "classes_") else None
        return PyTorchModelController()._train_model(network, *(part for block in blocks for part in block), **options, task_type=task, num_classes=classes)

    def _values(self, x: np.ndarray) -> np.ndarray:
        from nirs4all.controllers.models.torch_model import PyTorchModelController

        return PyTorchModelController()._predict_model(self.model, x)

    def _has_probabilities(self) -> bool:
        # One output that learns the numbers of three classes or more has none.
        return hasattr(self.model, "_nirs4all_probabilities")

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        from nirs4all.controllers.models.torch_model import PyTorchModelController

        return np.asarray(PyTorchModelController()._predict_proba_model(self.model, x))

    def _weights(self) -> Any:
        import torch

        block = io.BytesIO()
        torch.save({name: value.cpu() for name, value in self.model.state_dict().items()}, block)
        # What the training loop writes on the network, and its predictions read.
        return {"state_dict": block.getvalue(), "notes": {key: value for key, value in vars(self.model).items() if key.startswith("_nirs4all_")}}

    def _with_weights(self, network: Any, weights: Any) -> Any:
        import torch

        network.load_state_dict(torch.load(io.BytesIO(weights["state_dict"]), map_location="cpu", weights_only=True))
        vars(network).update(weights["notes"])
        return network


def is_trained(model: Any) -> bool:
    """Whether a training left its mark, a gradient or a count of batches in this network."""
    return (
        any(hasattr(part, "_nirs4all_trained") for part in model.modules())
        or any(weight.grad is not None for weight in model.parameters())
        or any(name.endswith("num_batches_tracked") and bool(count > 0) for name, count in model.named_buffers())
    )


class TorchHost(NetworkHost):
    """Runs the PyTorch networks of a recipe."""

    network = TorchNetwork
