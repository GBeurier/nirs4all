"""What the hosts of PyTorch, TensorFlow and JAX share.

A recipe names a network in two ways. A factory is a function or a class with the decorator `framework`; it receives
the shape of the features and the parameters of the step. An object of the library, as `torch.nn.Sequential(...)`,
is a template: the recipe holds its bytes, and each fit starts from a new copy with the same first weights.

Core sends the rows of one fit, the parameters and the seed. The network stays in this process, on its device, until
Core asks for its bytes: the recipe of the network and its weights.
"""

from __future__ import annotations

import base64
import inspect
import os
import random
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from importlib import import_module, metadata
from typing import Any, ClassVar

import numpy as np
from nirs4all_core import SklearnHost
from sklearn.utils.metaestimators import available_if

#: The parameter that holds the bytes of a network object.
TEMPLATE = "template"
#: The part of the training rows that watches the training, when `patience` comes without `validation_split`.
WATCHED = 0.2
#: What a factory receives, and can ignore.
GIVEN = {"input_shape", "num_classes"}
NO_WATCH = "`patience` needs rows that watch the training: write a `validation_split` above 0, or remove `patience`."


class Network:
    """One network with its parameters. A subclass gives the training of its library.

    Args:
        name: Name of the factory, or of the class of the template.
        params: Parameters of the step: those of the training that `training` lists, and those of the factory.
    """

    framework: ClassVar[str]
    #: Distribution whose version the archive records.
    library: ClassVar[str]
    #: Parameters of the training.
    training: ClassVar[frozenset[str]]

    def __init__(self, name: str, params: Mapping[str, Any]) -> None:
        given = {key: value for key, value in params.items() if value is not None}
        self.name = name
        # The host fills an empty seed with the one of Core.
        self.seed: int | None = given.pop("random_state", given.pop("seed", None))
        self.template: str | None = given.pop(TEMPLATE, None)
        self.options = {key: given.pop(key) for key in sorted(self.training & given.keys())}
        self.params = given
        if self.template is not None and given:
            raise ValueError(f"The network `{name}` is an object, so `{next(iter(given))}` changes nothing in it. Give a factory to choose the layers, or one of the training parameters: "
                             f"{', '.join(sorted(self.training))}.")
        self.model: Any = None
        self.features = 0

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Train a new network on these rows. Whole numbers are classes."""
        if y.dtype.kind == "i":
            self.classes_, y = np.unique(y, return_inverse=True)
        self.features = x.shape[1]
        import_module(self.framework_module)
        with self._generators():
            network = self._new()
            self.model = self._train(network, self._layout(network, x), y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The values, or the classes of the training rows."""
        if hasattr(self, "classes_"):
            return np.asarray(self.classes_[self._class_numbers(self._layout(self.model, x))])
        return self._values(self._layout(self.model, x))

    @available_if(lambda self: hasattr(self, "classes_") and self._has_probabilities())
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """One column for each class."""
        return self._probabilities(self._layout(self.model, x))

    def __getstate__(self) -> dict[str, Any]:
        state = {**self.__dict__, "model": None}
        return state if self.model is None else state | {"weights": self._weights()}

    def __setstate__(self, state: dict[str, Any]) -> None:
        weights = state.pop("weights", None)
        self.__dict__.update(state)
        if weights is not None:
            import_module(self.framework_module)
            with self._generators():
                self.model = self._with_weights(self._new(), weights)

    # What a library gives.

    framework_module: ClassVar[str]

    @staticmethod
    def is_model(cls: type) -> bool:
        """Whether this class is a network of the library. Reads names, so it imports nothing."""
        raise NotImplementedError

    @staticmethod
    def is_trained(model: Any) -> bool:
        """Whether an earlier training left a trace in this object."""
        return False

    def _shape(self) -> tuple[int, ...]:
        """The shape of one row for a factory."""
        return (self.features, 1)

    def _layout(self, network: Any, x: np.ndarray) -> np.ndarray:
        """The rows in the shape that the network reads."""
        return x.astype(np.float32).reshape(len(x), *self._shape())

    def _train(self, network: Any, x: np.ndarray, y: np.ndarray) -> Any:
        """Train the network. For a classification, `classes_` exists and `y` holds positions in it."""
        raise NotImplementedError

    def _values(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _class_numbers(self, x: np.ndarray) -> np.ndarray:
        """The position of the class of each row in `classes_`."""
        return self._values(x).reshape(-1).astype(int)

    def _has_probabilities(self) -> bool:
        return True

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _weights(self) -> Any:
        """The weights in the memory of the processor, without a class of the library."""
        raise NotImplementedError

    def _with_weights(self, network: Any, weights: Any) -> Any:
        raise NotImplementedError

    # Shared steps.

    def _new(self) -> Any:
        """A new network, from the template or from the factory."""
        if self.template is not None:
            import cloudpickle

            return cloudpickle.loads(base64.b64decode(self.template))
        classes = {"num_classes": len(self.classes_)} if hasattr(self, "classes_") else {}
        return build(imported(self.name), {**self.params, "input_shape": self._shape(), **classes})

    def _watched(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The rows that train the network, and those that stop the training early.

        Both are rows of this fit: Core never sends the rows that it scores. Without `patience` and `validation_split`,
        all the rows train the network.
        """
        share, patience = self.options.get("validation_split"), self.options.get("patience")
        rows = np.arange(len(y))
        if share is None and patience is None:
            return rows, None
        if share == 0:
            if patience is not None:
                raise ValueError(NO_WATCH)
            return rows, None
        from sklearn.model_selection import train_test_split

        share = WATCHED if share is None else share
        counts = np.bincount(y) if hasattr(self, "classes_") else np.zeros(1)
        # Each class on both sides, when it has enough rows.
        by_class = counts.min() > 1 and min(share, 1 - share) * len(y) >= len(counts)
        train, watch = train_test_split(rows, test_size=share, stratify=y if by_class else None)
        return np.sort(train), np.sort(watch)

    @contextmanager
    def _generators(self) -> Iterator[None]:
        """The generators of the library with the seed of this fit. Those of the user come back after it."""
        restore = _generators_of_the_user()
        _seed(self.seed or 0)
        try:
            yield
        finally:
            restore()


class NetworkHost(SklearnHost):
    """Runs the networks of one library for Core."""

    network: ClassVar[type[Network]]

    def owns(self, operator: Any) -> bool:
        """Whether `operator` is a factory or a network of this library."""
        if getattr(operator, "framework", None) == self.network.framework:
            return True
        return self.network.is_model(operator if isinstance(operator, type) else type(operator))

    def reference(self, operator: Any) -> Any:
        """The name of a factory, or the class of a network with its bytes."""
        if inspect.isfunction(operator) or isinstance(operator, type):
            name = f"{operator.__module__}.{operator.__qualname__}"
            if imported(name) is not operator:
                raise ValueError(f"The network factory `{name}` cannot be imported by its name. Define it at the top level of a module, so that a saved model finds it again.")
            return f"python:{name}"
        import cloudpickle

        cls = type(operator)
        if self.network.is_trained(operator):
            warnings.warn(f"The network {cls.__name__} was trained before this run, and every fit starts from its weights. If it saw rows of this dataset, the validation and test scores "
                          "are too good. For an honest score, pass a new network or its factory.", UserWarning, stacklevel=2)
        name = f"{cls.__module__}.{cls.__qualname__}"
        if cls.__module__ == "__main__" or imported(name) is not cls:  # Only the bytes know this class in another process.
            name = f"{self.network.__module__}.{self.network.__qualname__}"
        return {"class": f"python:{name}", "params": {TEMPLATE: base64.b64encode(cloudpickle.dumps(operator)).decode("ascii")}}

    def _describe(self, name: str) -> dict[str, Any] | None:
        found = imported(name)
        if found is None or not self.owns(found):
            return None
        library = f"{self.network.library} {metadata.version(self.network.library)}"
        return {"roles": ["regressor", "classifier"], "capabilities": ["open_params", "predict_proba"], "inputs": {"y": "required"}, "params": [], "library": library}

    def _make(self, name: str, params: Mapping[str, Any]) -> Network:
        return self.network(name, params)


def build(factory: Any, values: Mapping[str, Any]) -> Any:
    """Call a factory of networks. Its argument `params`, when it has one, receives what no other argument takes."""
    parameters = inspect.signature(factory).parameters
    named = {name: value for name, value in values.items() if name in parameters and name != "params"}
    others = {name: value for name, value in values.items() if name not in named}
    if "params" in parameters:
        return factory(**named, params={**others.pop("params", {}), **others})
    if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values()):
        return factory(**values)
    if unknown := sorted(others.keys() - GIVEN):
        raise ValueError(f"{factory.__module__}.{factory.__qualname__} does not accept parameter(s) {unknown}; valid parameters: {sorted(parameters)}")
    return factory(**named)


def _seed(seed: int) -> None:
    """Seed the generators that a network draws from: those of Python and NumPy, and of the libraries that are loaded."""
    if (tensorflow := sys.modules.get("tensorflow")) is not None:
        tensorflow.random.set_seed(seed)
    if (torch := sys.modules.get("torch")) is not None:
        torch.manual_seed(seed)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    np.random.seed(seed)
    random.seed(seed)


def _generators_of_the_user() -> Callable[[], None]:
    """Keep the state of the generators of NumPy, Python and PyTorch, and return the function that puts it back."""
    numpy, python, torch = np.random.get_state(), random.getstate(), sys.modules.get("torch")
    processor = torch.get_rng_state() if torch is not None else None
    cards = torch.cuda.get_rng_state_all() if torch is not None and torch.cuda.is_initialized() else None

    def restore() -> None:
        np.random.set_state(numpy)
        random.setstate(python)
        if torch is not None:
            torch.set_rng_state(processor)
        if torch is not None and cards is not None:
            torch.cuda.set_rng_state_all(cards)

    return restore


def imported(name: str) -> Any:
    """The function or the class of a dotted name, or None."""
    module, _, attribute = name.rpartition(".")
    try:
        found = getattr(import_module(module), attribute, None) if module else None
    except (ImportError, TypeError, ValueError):
        return None
    return found if callable(found) else None


def has_base(cls: type, package: str, name: str) -> bool:
    """Whether a class comes from the class `name` of a package, by names only."""
    return any(base.__name__ == name and base.__module__.partition(".")[0] == package for base in cls.__mro__)
