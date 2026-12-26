"""PyTorch networks in a run of Core: their training loop and their predictions."""

from __future__ import annotations

import copy
import inspect
import io
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np

from nirs4all.core.logging import get_logger

from .networks import Network, NetworkHost, Rows, build, column_targets, has_base

logger = get_logger(__name__)

LOSSES = {"mse": "MSELoss", "mae": "L1Loss", "crossentropy": "CrossEntropyLoss"}


class TorchNetwork(Network):
    """A `torch.nn.Module`, on the processor or on the GPU."""

    def __init__(self, name: str, params: Mapping[str, Any]) -> None:
        self.table = params.get("force_layout") == "2d"
        super().__init__(name, {key: value for key, value in params.items() if key != "force_layout"})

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
        return (self.channels, self.features)

    def _new(self) -> Any:
        network = super()._new()
        if self.template is None or getattr(network, "framework", None) != "pytorch" or next(network.parameters(), None) is not None:
            return network
        parameters = inspect.signature(type(network)).parameters
        if "input_shape" not in parameters:
            return network
        # A network that waits for the number of features before it makes its layers. It keeps its parameters under their names.
        own = {name: value for name, value in vars(network).items() if name in parameters}
        return build(type(network), {**own, "input_shape": self._shape()})

    def _layout(self, network: Any, x: np.ndarray) -> np.ndarray:
        import torch

        # A convolution reads channels. The other network objects read a table, as those of a step with `force_layout: 2d`.
        channels = not self.table and (self.template is None or any(isinstance(layer, torch.nn.Conv1d) for layer in network.modules()))
        return x.astype(np.float32).reshape(len(x), *self._shape()) if channels else x.astype(np.float32)

    def _train(self, network: Any, rows: Rows, watch: Rows | None) -> Any:
        import torch

        if not isinstance(network, torch.nn.Module):
            raise TypeError(f"The factory `{self.name}` gives a {type(network).__name__}, and not a torch.nn.Module.")
        options = {key: value for key, value in self.options.items() if key != "validation_split"}
        options["lr"] = options.pop("learning_rate", options.get("lr", 0.001))
        classes = len(self.classes_) if hasattr(self, "classes_") else None
        return train(network, column_targets(rows), None if watch is None else column_targets(watch), classes=classes, **options)

    def _values(self, x: np.ndarray) -> np.ndarray:
        found: np.ndarray = self._outputs(x).numpy()
        return found.reshape(-1, 1) if found.ndim == 1 else found

    def _class_numbers(self, x: np.ndarray) -> np.ndarray:
        found, classes = self._values(x), len(self.classes_)
        if found.shape[1] > 1:
            return np.asarray(found[:, :classes].argmax(axis=1))
        if self._has_probabilities():  # One output for two classes.
            return np.asarray(found[:, 0] > (0.5 if self.model._nirs4all_probabilities else 0.0)).astype(int)
        return np.asarray(np.clip(np.rint(found[:, 0]), 0, classes - 1)).astype(int)

    def _has_probabilities(self) -> bool:
        # One output that learns the numbers of three classes or more has none.
        return hasattr(self.model, "_nirs4all_probabilities")

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        import torch

        found, normalized = self._outputs(x).double(), self.model._nirs4all_probabilities
        found = found.reshape(len(found), -1)[:, : len(self.classes_)]
        if found.shape[1] == 1:
            second = (found.clamp(0, 1) if normalized else torch.sigmoid(found)).numpy()
            return np.column_stack([1 - second, second])
        return np.asarray((found / found.sum(1, keepdim=True) if normalized else torch.softmax(found, dim=1)).numpy())

    def _outputs(self, x: np.ndarray) -> Any:
        """What the network answers for these rows, in the memory of the processor."""
        import torch

        self.model.eval()
        with torch.no_grad():
            return self.model(torch.from_numpy(x).to(next(self.model.parameters()).device)).cpu()

    def _weights(self) -> Any:
        import torch

        block = io.BytesIO()
        torch.save({name: value.cpu() for name, value in self.model.state_dict().items()}, block)
        # What the training writes on the network, and its predictions read.
        return {"state_dict": block.getvalue(), "notes": {key: value for key, value in vars(self.model).items() if key.startswith("_nirs4all_")}}

    def _with_weights(self, network: Any, weights: Any) -> Any:
        import torch

        network.load_state_dict(torch.load(io.BytesIO(weights["state_dict"]), map_location="cpu", weights_only=True))
        vars(network).update(weights["notes"])
        return network


Block = tuple[np.ndarray, np.ndarray]


def train(
    network: Any, rows: Block, watched: Block | None, *, classes: int | None, lr: float, optimizer: Any = "Adam", loss: Any = None,
    epochs: int = 100, batch_size: int = 32, patience: int = 10, verbose: int = 0, device: str | None = None,
) -> Any:
    """Train a network, and stop when the loss of the watched rows has not improved for `patience` epochs.

    Args:
        network: The network, which this function changes.
        rows: Features and targets of the training rows. The targets have one column at least.
        watched: The same for the rows that watch the training. The network keeps the weights with their best loss.
        classes: Number of classes, or None for a regression.
        lr: Learning rate, when `optimizer` is a name.
        optimizer: Name of a class of `torch.optim`, a dictionary with its `type` and its options, or an optimizer.
        loss: Name of a class of `torch.nn`, `mse`, `mae`, `crossentropy`, or a function. By default, the one that fits the task.
        epochs: Largest number of passes over the rows.
        batch_size: Rows of one step.
        patience: Epochs without a better loss before the training stops.
        verbose: 1 reports an early stop, 2 the losses.
        device: Where to train, by default the GPU when there is one.

    Returns:
        The trained network.
    """
    import torch

    place = torch.device(device if device is not None else "cuda" if torch.cuda.is_available() else "cpu")
    if verbose > 0 and place.type == "cpu":
        logger.warning("No GPU detected. Training a PyTorch network on the processor may be slow.")
    network = network.to(place)
    loss_of = _loss(loss if loss is not None or classes is not None else "MSELoss")
    whole_labels = isinstance(loss_of, torch.nn.CrossEntropyLoss) and rows[1].shape[1] == 1

    def tensors(block: Block) -> list[Any]:
        x, y = (torch.from_numpy(part).to(place) for part in block)
        return [x, y.reshape(-1).long() if whole_labels else y]

    steps = _optimizer(optimizer, network, lr)
    loader = _batches(network, tensors(rows), batch_size)
    watch = None if watched is None else torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensors(watched)), batch_size=batch_size)
    chosen = classes is None  # The first outputs of a classifier say which loss it needs.
    best, best_weights, since = float("inf"), None, 0
    for epoch in range(epochs):
        network.train()
        total = 0.0
        for x, y in loader:
            steps.zero_grad()
            outputs = _outputs(network, x, y)
            if not chosen:
                loss_of, chosen = _classification_loss(network, outputs, loss_of, classes), True
            step_loss = loss_of(outputs, y)
            if hasattr(network, "kernel_regularization"):
                step_loss = step_loss + network.kernel_regularization()
            step_loss.backward()
            steps.step()
            total += step_loss.item()
        if watch is None:
            if verbose > 1 and (epoch + 1) % 10 == 0:
                logger.debug(f"Epoch {epoch + 1}/{epochs}, training loss {total / len(loader):.4f}")
            continue
        network.eval()
        with torch.no_grad():
            reached = sum(loss_of(_outputs(network, x, y), y).item() for x, y in watch) / len(watch)
        if verbose > 1 and (epoch + 1) % 10 == 0:
            logger.debug(f"Epoch {epoch + 1}/{epochs}, training loss {total / len(loader):.4f}, loss of the watched rows {reached:.4f}")
        if reached < best:
            best, best_weights, since = reached, copy.deepcopy(network.state_dict()), 0
        else:
            since += 1
        if since >= patience:
            if verbose > 0:
                logger.info(f"The training stopped early at epoch {epoch + 1}")
            break
    if best_weights is not None:
        network.load_state_dict(best_weights)
    # Stays with a copied or stored network, so that a later run can say that its weights saw data.
    network._nirs4all_trained = True
    return network


def _outputs(network: Any, x: Any, y: Any) -> Any:
    if hasattr(network, "set_targets"):  # A layer that learns from the targets, as the one of FCK-PLS.
        network.set_targets(y)
    return network(x)


def _optimizer(given: Any, network: Any, lr: float) -> Any:
    import torch

    if isinstance(given, str):
        return getattr(torch.optim, given)(network.parameters(), lr=lr)
    if isinstance(given, Mapping):
        options = {key: value for key, value in given.items() if key != "type"}
        return getattr(torch.optim, given.get("type", "Adam"))(network.parameters(), **options)
    return given


def _loss(given: Any) -> Any:
    import torch

    if not isinstance(given, str):
        return given
    found = getattr(torch.nn, LOSSES.get(given.lower(), given), None)
    if found is None:
        raise ValueError(f"Unknown PyTorch loss {given!r}. Use the name of a loss class of torch.nn, 'mse', 'mae' or 'crossentropy', or pass a function.")
    return found()


def _batches(network: Any, rows: list[Any], batch_size: int) -> Any:
    """The training rows in a new order for each epoch. A last row that would be alone joins the batch before it, when the network cannot learn from one row."""
    from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

    dataset, count = TensorDataset(*rows), len(rows[0])
    alone = batch_size == 1 or count % batch_size == 1
    if not alone or not _refuses_one_row(network, rows[0][:1], rows[1][:1]):
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)
    if batch_size == 1 or count == 1:
        raise ValueError(f"This network has a batch normalization that cannot learn from one row: with batch_size={batch_size} and {count} training rows, a batch has only one. "
                         "Set 'batch_size' in train_params to 2 or more, and give at least 2 training rows.")

    class JoinedLastRow(BatchSampler):
        def __iter__(self) -> Any:
            *batches, before, last = super().__iter__()
            return iter([*batches, before + last])

        def __len__(self) -> int:
            return super().__len__() - 1

    return DataLoader(dataset, batch_sampler=JoinedLastRow(RandomSampler(dataset), batch_size, drop_last=False))


def _refuses_one_row(network: Any, x: Any, y: Any) -> bool:
    """Whether a batch normalization of this network stops the training on a batch of one row. Neither the network nor the random numbers change."""
    import torch

    trial = copy.deepcopy(network).train()
    with torch.no_grad(), torch.random.fork_rng():
        try:
            _outputs(trial, x, y)
        except ValueError as error:
            return "more than 1 value per channel" in str(error)
    return False


def _classification_loss(network: Any, outputs: Any, loss: Any, classes: int | None) -> Any:
    """Choose the loss of a classifier from its first outputs, and record on the network how to read these outputs.

    Args:
        network: Network in training. It keeps whether its outputs are probabilities.
        outputs: Outputs of the first batch, with their gradient graph.
        loss: Loss written by the user, or None.
        classes: Number of classes of the training rows.

    Raises:
        ValueError: If the network has several outputs, but fewer than classes, or one output with ``CrossEntropyLoss``.
    """
    from torch import nn

    assert classes is not None
    width = outputs.shape[1] if outputs.ndim == 2 else 0
    if width != 1 and width < classes:
        raise ValueError(f"The network gives outputs of shape {tuple(outputs.shape)} for {len(outputs)} rows, and the training rows have {classes} classes. Give it one output "
                         "per class, with the loss 'CrossEntropyLoss'. For two classes, one output with the loss 'BCEWithLogitsLoss' is also possible.")
    if width == 1 and classes > 1 and isinstance(loss, nn.CrossEntropyLoss):
        raise ValueError(f"CrossEntropyLoss needs one output per class. The network has one output, and the training rows have {classes} classes. Give it one output per class"
                         f"{', or keep one output with the loss BCEWithLogitsLoss' if classes == 2 else ''}")
    if width > classes:
        warnings.warn(f"The network has {width} outputs and the training rows have {classes} classes: the predictions use the first {classes} outputs only.", UserWarning, stacklevel=2)
    one_output_for_all = width == 1 and classes > 2  # It can only learn the class number.
    if one_output_for_all and loss is None:
        loss = nn.MSELoss()
    # The last operation says it, also for a sigmoid that is written in forward().
    normalized = type(outputs.grad_fn).__name__.startswith(("Sigmoid", "Softmax"))
    measured = isinstance(loss, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss))
    if measured:
        warnings.warn(f"{type(loss).__name__} fits every output of the network to the class number (0, 1, 2...), as if it were a measured value. For a classification, "
                      "use 'CrossEntropyLoss' with one output per class, or 'BCEWithLogitsLoss' with one output for two classes.", UserWarning, stacklevel=2)
    if one_output_for_all:  # Its predictions are the nearest class numbers, without probabilities.
        return loss
    network._nirs4all_probabilities = normalized or (width == 1 and (measured or isinstance(loss, nn.BCELoss)))
    if loss is not None:
        return loss
    if width == 1:
        return nn.BCELoss() if normalized else nn.BCEWithLogitsLoss()
    # CrossEntropyLoss applies a softmax: a network that ends with its own softmax gives it the logarithms.
    return lambda values, y: nn.functional.cross_entropy(values.clamp_min(1e-12).log() if normalized else values, y.reshape(-1).long())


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
    options = ("force_layout",)
