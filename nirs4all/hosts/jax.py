"""Flax networks of JAX in a run of Core: their training loop and their predictions."""

from __future__ import annotations

import math
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np

from nirs4all.core.logging import get_logger
from nirs4all.utils.backend import is_gpu_available

from .networks import Network, NetworkHost, Rows, column_targets, has_base, read_loss

logger = get_logger(__name__)

LOSSES = {
    "mseloss": "mse", "mean_squared_error": "mse", "l1loss": "mae", "mean_absolute_error": "mae", "crossentropyloss": "crossentropy",
    "sparse_categorical_crossentropy": "crossentropy", "categorical_crossentropy": "crossentropy", "binary_crossentropy": "crossentropy",
}


class JaxNetwork(Network):
    """A `flax.linen.Module`. Its trained `model` is the network with its variables."""

    framework = "jax"
    framework_module = "jax"
    library = "flax"
    training = frozenset({"epochs", "verbose", "batch_size", "patience", "validation_split", "optimizer", "lr", "learning_rate", "loss"})

    @staticmethod
    def is_model(cls: type) -> bool:
        return has_base(cls, "flax", "Module")

    def _train(self, network: Any, rows: Rows, watch: Rows | None) -> Any:
        options = {key: value for key, value in self.options.items() if key != "validation_split"}
        if str(options.pop("optimizer", "adam")).lower() != "adam":
            raise ValueError(f"A JAX network trains with Adam. Remove `optimizer: {self.options['optimizer']!r}`, and write its learning rate as `lr`.")
        options["lr"] = options.pop("learning_rate", options.get("lr", 0.001))
        loss = loss_of(options.pop("loss", None), hasattr(self, "classes_"))
        start = None if self.start is None else self.start._weights()
        variables = train(network, column_targets(rows), None if watch is None else column_targets(watch), loss=loss, seed=self.seed or 0, start=start, **options)
        return SimpleNamespace(network=network, variables=variables)

    def _continued(self, network: Any, start: Network) -> Any:
        super()._continued(network, start)  # It compares the classes. The training receives the weights.
        return network

    def _values(self, x: np.ndarray) -> np.ndarray:
        found = np.asarray(self.model.network.apply(self.model.variables, x, train=False))
        return found.reshape(-1, 1) if found.ndim == 1 else found

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        import jax

        found = self._values(x)
        if found.shape[1] == 1:
            second = np.asarray(jax.nn.sigmoid(found))
            found = np.column_stack([1 - second, second])
        else:
            found = np.asarray(jax.nn.softmax(found, axis=-1))
        # A network with more outputs than classes learns the first ones.
        found = found[:, : len(self.classes_)]
        return np.asarray(found / found.sum(axis=1, keepdims=True))

    def _class_numbers(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._probabilities(x).argmax(axis=1))

    def _weights(self) -> Any:
        import jax

        return jax.tree_util.tree_map(np.asarray, self.model.variables)

    def _with_weights(self, network: Any, weights: Any) -> Any:
        return SimpleNamespace(network=network, variables=weights)


Block = tuple[np.ndarray, np.ndarray]


def train(
    network: Any, rows: Block, watched: Block | None, *, loss: Callable[[Any, Any], Any], seed: int, lr: float, epochs: int = 100, batch_size: int = 32,
    patience: int = 10, verbose: int = 0, start: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a network with Adam, and stop when the loss of the watched rows has not improved for `patience` epochs.

    Args:
        network: The network, which does not change.
        rows: Features and targets of the training rows. The targets have one column at least.
        watched: The same for the rows that watch the training. The result has the weights with their best loss.
        loss: A function of the outputs and the targets.
        seed: Seed of the first weights, the order of the rows and the dropout.
        lr: Learning rate.
        epochs: Largest number of passes over the rows.
        batch_size: Rows of one step.
        patience: Epochs without a better loss before the training stops.
        verbose: 1 reports an early stop, 2 the losses.
        start: Variables of a trained network, which replace the first weights.

    Returns:
        The variables of the trained network: its `params`, and its `batch_stats` when it has some.
    """
    import jax
    import jax.numpy as jnp
    import optax

    if verbose > 0 and not is_gpu_available("jax"):
        logger.warning("No GPU detected. Training a JAX network on the processor may be slow.")
    x, y = (jnp.array(part) for part in rows)
    key, draw = jax.random.split(jax.random.PRNGKey(seed))
    first = start or network.init(draw, jnp.ones((1, *x.shape[1:])))
    params, statistics = first["params"], {name: first[name] for name in ("batch_stats",) if name in first}
    adam = optax.adam(lr)
    state = adam.init(params)

    @jax.jit
    def step(params: Any, statistics: Any, state: Any, x: Any, y: Any, key: Any) -> Any:
        def objective(params: Any) -> Any:
            outputs, changed = network.apply({"params": params, **statistics}, x, train=True, mutable=list(statistics), rngs={"dropout": key})
            return loss(outputs, y), changed

        (reached, changed), gradients = jax.value_and_grad(objective, has_aux=True)(params)
        updates, state = adam.update(gradients, state, params)
        return optax.apply_updates(params, updates), {**statistics, **changed}, state, reached

    @jax.jit
    def watch(params: Any, statistics: Any, x: Any, y: Any) -> Any:
        return loss(network.apply({"params": params, **statistics}, x, train=False), y)

    held = None if watched is None else tuple(jnp.array(part) for part in watched)
    best, best_variables, since = float("inf"), None, 0
    batches = max(1, math.ceil(len(x) / batch_size))
    for epoch in range(epochs):
        key, order = jax.random.split(key)
        rows_now = jax.random.permutation(order, len(x))
        shuffled, total = (x[rows_now], y[rows_now]), 0.0
        for batch in range(batches):
            part = slice(batch * batch_size, (batch + 1) * batch_size)
            key, dropout = jax.random.split(key)
            params, statistics, state, reached = step(params, statistics, state, shuffled[0][part], shuffled[1][part], dropout)
            total += reached
        show = verbose > 1 and (epoch + 1) % 10 == 0
        if held is None:
            if show:
                logger.debug(f"Epoch {epoch + 1}/{epochs}, training loss {total / batches:.4f}")
            continue
        reached = watch(params, statistics, *held)
        if show:
            logger.debug(f"Epoch {epoch + 1}/{epochs}, training loss {total / batches:.4f}, loss of the watched rows {reached:.4f}")
        if reached < best:
            best, best_variables, since = reached, {"params": params, **statistics}, 0
        else:
            since += 1
        if since >= patience:
            if verbose > 0:
                logger.info(f"The training stopped early at epoch {epoch + 1}")
            break
    return best_variables or {"params": params, **statistics}


def loss_of(name: Any, classifies: bool) -> Callable[[Any, Any], Any]:
    """The training loss as a function of the outputs and the targets. An unknown loss, or one of the other task, is refused."""
    import jax.numpy as jnp
    import optax

    name = read_loss(name)
    if callable(name):
        return name

    def cross_entropy(outputs: Any, classes: Any) -> Any:
        if outputs.shape[-1] == 1:
            return jnp.mean(optax.sigmoid_binary_cross_entropy(outputs.reshape(-1), classes.reshape(-1)))
        return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(outputs, classes.reshape(-1).astype(jnp.int32)))

    losses: dict[str, Callable[[Any, Any], Any]] = {"crossentropy": cross_entropy} if classifies else {
        "mse": lambda outputs, targets: jnp.mean((outputs - targets) ** 2),
        "mae": lambda outputs, targets: jnp.mean(jnp.abs(outputs - targets)),
    }
    if name is None:
        return next(iter(losses.values()))
    known = LOSSES.get(str(name).lower(), str(name).lower())
    if known not in losses:
        raise ValueError(f"Unknown JAX loss {name!r} for a {'classification' if classifies else 'regression'}. Use {' or '.join(map(repr, losses))}.")
    return losses[known]


class JaxHost(NetworkHost):
    """Runs the Flax networks of a recipe."""

    network = JaxNetwork
