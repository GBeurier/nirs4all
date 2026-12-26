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
import pickle
import warnings
from collections.abc import Iterator, Mapping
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
        #: A trained network whose weights the next fit starts from.
        self.start: Network | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        """Train a new network on these rows. Whole numbers are classes."""
        from nirs4all.core.task_type import TaskType

        task = TaskType.REGRESSION
        if y.dtype.kind == "i":
            self.classes_, y = np.unique(y, return_inverse=True)
            task = TaskType.MULTICLASS_CLASSIFICATION if len(self.classes_) > 2 else TaskType.BINARY_CLASSIFICATION
        self.features = x.shape[1]
        import_module(self.framework_module)
        with self._generators():
            network = self._new()
            if self.start is not None:
                network = self._continued(network, self.start)
            self.model = self._train(network, self._layout(network, x), y, task)
        self.start = None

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

    def _train(self, network: Any, x: np.ndarray, y: np.ndarray, task: Any) -> Any:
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

    def _continued(self, network: Any, start: Network) -> Any:
        """The new network with the weights of a trained one."""
        known, own = (getattr(one, "classes_", np.empty(0)).tolist() for one in (start, self))
        if known != own:
            raise ValueError(f"The fold of `warm_start_fold` has the classes {known}, and the final network learns {own}. Choose a fold with every class, or a splitter that keeps "
                             "them in each fold, such as StratifiedKFold.")
        return self._with_weights(network, start._weights())

    # Shared steps.

    def _new(self) -> Any:
        """A new network, from the template or from the factory."""
        if self.template is not None:
            import cloudpickle

            return cloudpickle.loads(base64.b64decode(self.template))
        from nirs4all.controllers.models.factory import ModelFactory

        classes = {"num_classes": len(self.classes_)} if hasattr(self, "classes_") else {}
        return ModelFactory.prepare_and_call(imported(self.name), {**self.params, "input_shape": self._shape(), **classes})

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
        from nirs4all.pipeline.random_state import init_global_random_state, save_generators

        restore = save_generators()
        init_global_random_state(self.seed or 0, loaded_only=True)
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
        return {"roles": ["regressor", "classifier"], "capabilities": ["open_params", "predict_proba", "warm_start"], "inputs": {"y": "required"}, "params": [], "library": library}

    def _make(self, name: str, params: Mapping[str, Any]) -> Network:
        return self.network(name, params)

    def _continued(self, made: Network, state: bytes) -> Network:
        made.start = pickle.loads(state)
        return made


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
