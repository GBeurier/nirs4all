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
import pickle
import random
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from importlib import import_module, metadata
from typing import Any, ClassVar

import numpy as np
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.utils.metaestimators import available_if

#: The features and the targets of some rows.
Rows = tuple[np.ndarray, np.ndarray]
#: The parameter that holds the bytes of a network object.
TEMPLATE = "template"
#: What a factory receives, and can ignore.
GIVEN = {"input_shape", "num_classes"}
#: The values of `force_layout`: a table of the channels one after another, or of the channels of each wavelength together, channels x wavelengths, and wavelengths x channels.
LAYOUTS = ("2d", "2d_interleaved", "3d", "3d_transpose")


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
    #: What a convolution of the library reads, in the words of `force_layout`.
    convolution: ClassVar[str] = "3d_transpose"
    #: What the run must say of the fit.
    _run_note: str | None = None

    def __init__(self, name: str, params: Mapping[str, Any]) -> None:
        given = {key: value for key, value in params.items() if value is not None}
        self.name = name
        # The host fills an empty seed with the one of Core.
        self.seed: int | None = given.pop("random_state", given.pop("seed", None))
        self.template: str | None = given.pop(TEMPLATE, None)
        self.forced: str | None = given.pop("force_layout", None)
        if self.forced not in (None, *LAYOUTS):
            raise ValueError(f"`force_layout` is {', '.join(LAYOUTS[:-1])} or {LAYOUTS[-1]}, and not {self.forced!r}.")
        self.options = {key: given.pop(key) for key in sorted(self.training & given.keys())}
        self.params = given
        if "custom_callbacks" in given:
            raise ValueError(f"`custom_callbacks` takes callbacks of Keras, and the network `{name}` is one of {self.framework}. Remove this option.")
        if self.template is not None and given:
            raise ValueError(f"The network `{name}` is an object, so `{next(iter(given))}` changes nothing in it. Give a factory to choose the layers, or one of the training parameters: "
                             f"{', '.join(sorted(self.training))}.")
        self.model: Any = None
        #: The shape of one row, as Core gives it and as the network reads it.
        self.given: tuple[int, ...] = ()
        self.shape: tuple[int, ...] = ()
        self.layout = self.forced or self.convolution
        #: The numbers of columns of the views of each source, when each view is a channel.
        self.views: Sequence[Sequence[int]] = ()
        #: A trained network whose weights the next fit starts from.
        self.start: Network | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, watch: np.ndarray | None = None, views: Sequence[Sequence[int]] = ()) -> None:
        """Train a new network on these rows. Whole numbers are classes.

        `watch` has the positions of the rows that only watch the training, to stop it early. Core draws them from the
        rows of the fit, for `validation_split` and `patience`. `views` has the numbers of columns of the views that
        `feature_augmentation` made of each source.
        """
        if y.dtype.kind == "i":
            self.classes_, y = np.unique(y, return_inverse=True)
        self._look(x, views)
        import_module(self.framework_module)
        with self._generators():
            self.shape = self._layout(x[:1]).shape[1:]
            network = self._new()
            if self.template is not None:
                self._follow(network)
            if self.start is not None:
                network = self._continued(network, self.start)
            x, train = self._layout(x), np.ones(len(x), dtype=bool)
            if watch is not None:
                train[watch] = False
            self.model = self._train(network, (x[train], y[train]), None if watch is None else (x[watch], y[watch]))
        self.start = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The values, or the classes of the training rows."""
        if hasattr(self, "classes_"):
            return np.asarray(self.classes_[self._class_numbers(self._layout(x))])
        return self._values(self._layout(x))

    @available_if(lambda self: hasattr(self, "classes_") and self._has_probabilities())
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """One column for each class."""
        return self._probabilities(self._layout(x))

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

    def _channels_read(self, network: Any) -> int | None:
        """The channels that a network object reads, 0 when it reads a table, or None when its layers do not say."""
        return None

    def _train(self, network: Any, rows: Rows, watch: Rows | None) -> Any:
        """Train the network on `rows`, and stop it early with `watch`. For a classification, `classes_` exists and `y` holds positions in it."""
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

    def _look(self, x: np.ndarray, views: Sequence[Sequence[int]]) -> None:
        """Choose the array that the network reads from these rows.

        An array of sources x columns for each row, as `{"merge": {"sources": "stack"}}` makes, has one channel for each
        source. In a row of numbers, each view of `feature_augmentation` is a channel, with the sources one after another.
        """
        self.given, self.views, self.layout, self._run_note = x.shape[1:], views, self.forced or self.convolution, None
        if self.layout != "2d" and (len({len(source) for source in views}) > 1 or any(len(set(source)) > 1 for source in views)):
            self._one_line(f"channels need views of one width, and theirs are {', '.join(str(width) for source in views for width in source)}")

    def _follow(self, network: Any) -> None:
        """Give a network object what its layers read."""
        read = None if self.forced else self._channels_read(network)
        if read == 0:
            self.layout, self.views, self._run_note = "2d", (), None
        elif read == 1 and self.views:
            self._one_line("its first layer reads one channel")

    def _one_line(self, reason: str) -> None:
        self._run_note = f"The network `{self.name}` reads the views of `feature_augmentation` one after another in one channel: {reason}."
        self.views = ()

    def _layout(self, x: np.ndarray) -> np.ndarray:
        """The rows in the shape that the network reads."""
        x = x.astype(np.float32)
        if self.layout == "2d":
            return x.reshape(len(x), -1)
        if x.ndim == 2:
            x = _channels(x, self.views) if self.views else x[:, np.newaxis]
        if self.layout == "3d":
            return x
        x = np.swapaxes(x, 1, 2)
        return x if self.layout == "3d_transpose" else x.reshape(len(x), -1)

    def _new(self) -> Any:
        """A new network, from the template or from the factory."""
        if self.template is not None:
            import cloudpickle

            return cloudpickle.loads(base64.b64decode(self.template))
        classes = {"num_classes": len(self.classes_)} if hasattr(self, "classes_") else {}
        return build(imported(self.name), {**self.params, "input_shape": self.shape, **classes})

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
    #: The part of the rows that watches a training without `validation_split` and `patience`.
    watched: ClassVar[float | None] = None
    #: The options of a step, beside its parameters, that change the network.
    options: ClassVar[tuple[str, ...]] = ("force_layout",)

    def owns(self, operator: Any) -> bool:
        """Whether `operator` is a factory or a network of this library."""
        if getattr(operator, "framework", None) == self.network.framework:
            return True
        return self.network.is_model(operator if isinstance(operator, type) else type(operator))

    def reference(self, operator: Any, role: str | None = None) -> Any:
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

    def _describe(self, name: str, made: Any = None) -> dict[str, Any] | None:
        found = imported(name)
        if found is None or not self.owns(found):
            return None
        library = f"{self.network.library} {_version(self.network.library)}"
        params: list[dict[str, Any]] = [{"name": name, "type": "any", "default": None} for name in self.options]
        params += [] if self.watched is None else [{"name": "validation_split", "type": "any", "default": self.watched}]
        capabilities = ["open_params", "predict_proba", "reads_views", "warm_start", "watched_training"]
        return {"roles": ["regressor", "classifier"], "capabilities": capabilities, "inputs": {"y": "required"}, "params": params, "library": library}

    def _make(self, name: str, params: Mapping[str, Any]) -> Network:
        return self.network(name, params)

    def _continued(self, made: Network, state: bytes) -> Network:
        made.start = pickle.loads(state)
        return made


def _version(library: str) -> str:
    """The version of a library. Several distributions can install it, as `tensorflow-cpu` for `tensorflow`."""
    try:
        return metadata.version(library)
    except metadata.PackageNotFoundError:
        return str(import_module(library).__version__)


def _channels(x: np.ndarray, views: Sequence[Sequence[int]]) -> np.ndarray:
    """The rows as views x columns. Each view has its columns of every source, in the order of the sources."""
    widths = [width for source in views for width in source]
    blocks = iter(np.split(x, np.cumsum(widths)[:-1], axis=1))
    sources = [[next(blocks) for _ in source] for source in views]
    return np.stack([np.hstack(view) for view in zip(*sources, strict=True)], axis=1)


def column_targets(rows: Rows) -> Rows:
    """These rows with their targets as columns of small floats."""
    x, y = rows
    return x, y.astype(np.float32).reshape(len(y), -1)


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


def write_loss(loss: Any) -> str | dict[str, str]:
    """A loss or a callback as the recipe holds it: its name, or its bytes when it is an object or when no import finds it."""
    name = f"{loss.__module__}.{getattr(loss, '__qualname__', '')}"
    if not name.startswith("__main__.") and imported(name) is loss:
        return f"python:{name}"
    import cloudpickle

    return {"pickle": base64.b64encode(cloudpickle.dumps(loss)).decode("ascii")}


def read_loss(written: Any) -> Any:
    """A new copy of the loss or of the callback that `write_loss` wrote. A class gives its object. Another value, as `mse`, stays as it is."""
    if isinstance(written, dict) and "pickle" in written:
        import cloudpickle

        written = cloudpickle.loads(base64.b64decode(written["pickle"]))
    elif isinstance(written, str) and written.startswith("python:"):
        written = imported(written.removeprefix("python:"))
    return written() if isinstance(written, type) else written


def has_base(cls: type, package: str, name: str) -> bool:
    """Whether a class comes from the class `name` of a package, by names only."""
    return any(base.__name__ == name and base.__module__.partition(".")[0] == package for base in cls.__mro__)
