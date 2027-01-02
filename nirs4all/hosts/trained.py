"""Operators that were trained before a run: the files of other programs, and fitted objects.

A recipe takes the file of a trained model or transformer as one of its steps, and `nirs4all.predict` takes it alone. The
run uses the operator as it is: no fold and no final training changes it. The exported `.n4a` holds its bytes, so the first
file is not needed any more.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import zipfile
from collections.abc import Callable, Mapping, Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.utils.metaestimators import available_if

from nirs4all.utils.backend import load_tensorflow

from .networks import Network, imported

#: The library that reads each kind of file.
SUFFIXES = {
    ".joblib": "joblib", ".pkl": "pickle", ".pickle": "pickle",
    ".h5": "tensorflow", ".hdf5": "tensorflow", ".keras": "tensorflow",
    ".pt": "pytorch", ".pth": "pytorch", ".ckpt": "pytorch",
}
#: The file that tells which library wrote a folder.
FOLDERS = {"predictor.pkl": "autogluon", "saved_model.pb": "tensorflow", "_CHECKPOINT_METADATA": "jax", "checkpoint": "jax"}
#: The keys that hold the weights in the file of a PyTorch training, and those that hold the whole network.
WEIGHTS, NETWORKS = ("state_dict", "model_state_dict"), ("model", "network")
#: The keys of a step whose values are no operators.
_NO_OPERATORS = {"params", "model_params", "train_params", "finetune_params", "refit_params", "tuning", "name", "metadata", "renderer"}


def find_onnx_runtime() -> None:
    """Tell Core where the ONNX Runtime of the package `onnxruntime` is. `ORT_DYLIB_PATH` chooses another one."""
    if "ORT_DYLIB_PATH" in os.environ or (package := find_spec("onnxruntime")) is None or package.origin is None:
        return
    files = (file for file in sorted((Path(package.origin).parent / "capi").glob("*onnxruntime.*")) if "providers" not in file.name)
    if (library := next(files, None)) is not None:
        os.environ["ORT_DYLIB_PATH"] = str(library)


def library_of_file(path: str | Path) -> str | None:
    """The library that reads this file or folder of a trained operator, or None."""
    if os.path.isdir(path):  # A long text of a recipe is no folder, and `Path.is_dir` raises an error for it.
        return next((library for name, library in FOLDERS.items() if Path(path, name).exists()), None)
    return SUFFIXES.get(Path(path).suffix.lower())


class TrainedOperator:
    """A trained model or transformer that a run uses without training it.

    Args:
        file: The file or the folder of the operator. Python runs the code that a pickle holds: open only a file that you trust.
        framework: The library that reads the file, when its name does not say it: `joblib`, `pickle`, `tensorflow`, `pytorch`,
            `autogluon` or `jax`.
        network: The class or the factory of the network, by its full name, for a file that has the weights alone.
        params: The parameters of this class or factory.
        sha256: The digest of the file. The run stops when the file is another one.
        name: The name of the operator in the results.
    """

    #: What the run must say of its rows.
    _run_note: str | None = None

    def __init__(
        self, file: str | None = None, framework: str | None = None, network: str | None = None, params: Mapping[str, Any] | None = None,
        sha256: str | None = None, name: str | None = None,
    ) -> None:
        self.file, self.framework, self.network, self.params, self.sha256, self.name = file, framework, network, params, sha256, name
        self._classes: np.ndarray | None = None
        self._held: Any = None
        self._block: bytes | None = None

    @classmethod
    def of_file(cls, file: str | Path, framework: str | None = None, network: Any = None, params: Mapping[str, Any] | None = None) -> TrainedOperator:
        """The operator of a file, which this reads."""
        path = Path(file)
        if not path.exists():
            raise FileNotFoundError(f"There is no model file `{file}`.")
        if network is not None and not isinstance(network, str):
            name = f"{network.__module__}.{network.__qualname__}"
            if imported(name) is not network:
                raise ValueError(f"The network `{name}` cannot be imported by its name. Define it at the top level of a module, so that a saved model finds it again.")
            network = name
        block = _packed(path)
        made = cls(str(file), framework or library_of_file(path), network, dict(params) if params else None, hashlib.sha256(block).hexdigest(), path.name)
        made._open(block)
        return made

    @classmethod
    def of(cls, operator: Any, name: str | None = None) -> TrainedOperator:
        """A fitted object as an operator that no run trains."""
        if isinstance(operator, TrainedOperator):
            return operator
        made = cls(name=name or type(operator).__name__)
        made._hold(operator)
        return made

    # Its state.

    def _open(self, block: bytes) -> None:
        self._block = block
        self._hold(_loaded(block, self.framework or library_of_file(self.file or ""), self.file or "", self.network, self.params))

    def _hold(self, operator: Any) -> None:
        adapter = _network_of(operator)
        self._held = operator if adapter is None else adapter
        if not any(hasattr(self._held, call) for call in ("predict", "transform", "get_mask")):
            where = f"`{self.file}` holds" if self.file else "This is"
            raise ValueError(f"{where} a {type(operator).__name__}, which has no `predict` and no `transform`.")

    @property
    def operator(self) -> Any:
        """The trained object, read from its file when needed."""
        if self._held is None:
            path = Path(str(self.file))
            if self.file is None or not path.exists():
                raise FileNotFoundError(f"There is no model file `{self.file}`.")
            block = _packed(path)
            if self.sha256 is not None and hashlib.sha256(block).hexdigest() != self.sha256:
                raise ValueError(f"The file `{self.file}` is not the one of the recipe: its content has changed. Write its path in the recipe again to use the new one.")
            self._open(block)
        return self._held

    def __getstate__(self) -> dict[str, Any]:
        import cloudpickle

        operator = self.operator
        state = {key: value for key, value in self.__dict__.items() if key not in ("_held", "_block")}
        return state | ({"_block": self._block} if self._block is not None else {"_object": cloudpickle.dumps(operator)})

    def __setstate__(self, state: dict[str, Any]) -> None:
        import cloudpickle

        held, block = state.pop("_object", None), state.pop("_block", None)
        self.__dict__.update(state, _held=None, _block=None)
        if block is not None:
            self._open(block)
        else:
            self._held = cloudpickle.loads(held)

    def __copy__(self) -> TrainedOperator:
        made = TrainedOperator.__new__(TrainedOperator)
        made.__dict__.update(self.__dict__)
        return made

    def __sklearn_clone__(self) -> TrainedOperator:
        return self

    def set_params(self, **params: Any) -> TrainedOperator:
        """Change what the constructor received."""
        for name, value in params.items():
            setattr(self, name, value)
        return self

    # What it is for scikit-learn and for Core.

    def __sklearn_tags__(self) -> Any:
        from sklearn.utils import Tags, TargetTags

        return Tags(estimator_type=self._kind(), target_tags=TargetTags(required=False), requires_fit=False)

    def _kind(self) -> str | None:
        from sklearn.base import is_classifier, is_regressor

        operator = self.operator
        if hasattr(operator, "__sklearn_tags__") or hasattr(operator, "_estimator_type"):
            return "classifier" if is_classifier(operator) else "regressor" if is_regressor(operator) else None
        return "classifier" if hasattr(operator, "classes_") else None

    # What a run calls.

    def fit(self, x: Any, y: Any = None) -> TrainedOperator:
        """Learn nothing."""
        return self

    def for_rows(self, x: np.ndarray, y: np.ndarray | None, class_names: list[list[str]] | None, views: Sequence[Sequence[int]] = ()) -> TrainedOperator:
        """The operator for a dataset, or an error when it cannot read these rows.

        Args:
            x: The rows that a fit receives.
            y: The numbers of their classes, for a classification.
            class_names: The names of these classes, when they have some.
            views: The numbers of columns of the views that `feature_augmentation` made of each source.
        """
        operator, made = self.operator, self.__copy__()
        if views and isinstance(operator, TrainedNetwork):
            operator = made._held = operator.on_views(x, views)
            made._run_note, made._block = operator.note, None  # The file does not know these views.
        wanted = getattr(operator, "n_features_in_", None)
        if wanted is not None and x.ndim == 2 and x.shape[1] != wanted:
            raise ValueError(f"`{self.name}` was trained on {wanted} columns, and receives {x.shape[1]}.")
        if y is None:
            return made
        if isinstance(operator, TrainedNetwork):
            codes = np.arange(len(class_names[0])) if class_names else np.unique(y)
            made._held, made._classes = operator.for_classes(x, codes), codes
            made._block = None  # The file does not know these classes.
            return made
        known = getattr(operator, "classes_", None)
        if known is None:
            return made
        if any(np.ndim(label) for label in known):
            raise ValueError(f"`{self.name}` predicts the classes of several targets: a run takes a trained classifier of one target.")
        known = np.asarray(known)
        if class_names:
            numbers = {name: number for number, name in enumerate(class_names[0])}
            if missing := [str(label) for label in known if str(label) not in numbers]:
                raise ValueError(f"`{self.name}` knows the class `{missing[0]}`, which this dataset does not have. Its classes are {', '.join(map(str, known))}, and those of the dataset "
                                 f"{', '.join(class_names[0])}.")
            made._classes = np.array([numbers[str(label)] for label in known])
        elif known.dtype.kind in "iufb" and np.array_equal(known, known.astype(int)):
            made._classes = known.astype(int)
        else:
            raise ValueError(f"`{self.name}` has the classes {', '.join(map(str, known))}, and those of the dataset are numbers.")
        return made

    @property
    def classes_(self) -> np.ndarray:
        """The classes in the order of the probabilities: their numbers in a run, else those of the operator."""
        if self._classes is not None:
            return self._classes
        return np.asarray(self.operator.classes_)

    @property
    def n_features_in_(self) -> int:
        """The number of columns of the training."""
        return int(self.operator.n_features_in_)

    @available_if(lambda self: hasattr(self.operator, "predict"))
    def predict(self, x: np.ndarray) -> np.ndarray:
        """The predictions. A classifier in a run gives the numbers of the classes."""
        found = np.asarray(self.operator.predict(_rows(self.operator, x)))
        if self._classes is None or isinstance(self.operator, TrainedNetwork):
            return found
        position = {label: at for at, label in enumerate(np.asarray(self.operator.classes_).tolist())}
        return np.asarray(self._classes[[position[label] for label in found.reshape(-1).tolist()]])

    @available_if(lambda self: hasattr(self.operator, "predict_proba"))
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """One column for each class."""
        return np.asarray(self.operator.predict_proba(_rows(self.operator, x)))

    def transform(self, x: np.ndarray) -> Any:
        """The columns of a transformer. Those of a model are its predictions, or its probabilities."""
        operator = self.operator
        for call in ("transform", "predict_proba", "predict"):
            if hasattr(operator, call):
                return getattr(operator, call)(_rows(operator, x))
        raise TypeError(f"`{self.name}` has no `transform`.")

    @available_if(lambda self: hasattr(self.operator, "inverse_transform"))
    def inverse_transform(self, x: np.ndarray) -> Any:
        """The values before the transform."""
        return self.operator.inverse_transform(x)

    @available_if(lambda self: hasattr(self.operator, "get_mask"))
    def get_mask(self, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """The rows that a filter keeps."""
        return np.asarray(self.operator.get_mask(x, y))


class TrainedNetwork:
    """A trained network with the calls of an estimator.

    Args:
        library: How the host of its library reads a network.
        model: The network.
        views: The numbers of columns of the views of each source, in the rows that it will read.
    """

    def __init__(self, library: type[Network], model: Any, views: Sequence[Sequence[int]] = ()) -> None:
        self._library, self._model, self._views = library, model, views
        self._made = self._network(library, model)

    @staticmethod
    def _network(library: type[Network], model: Any) -> Network:
        made = library(type(model).__name__, {})
        made.template = ""  # An object of the user, and not one of a factory: its layers say what they read.
        made.model = model
        if library.framework == "tensorflow":
            from .tensorflow import _from_logits

            loss = getattr(model, "loss", None)
            made.logits = loss is not None and _from_logits(loss)  # type: ignore[attr-defined]
        return made

    def __getstate__(self) -> dict[str, Any]:
        made, model = self._made, self._model
        state = {"library": self._library.framework, "classes": getattr(made, "classes_", None), "views": self._views}
        if self._library.framework == "tensorflow":
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.keras"
                model.save(path)
                return state | {"model": path.read_bytes()}
        import cloudpickle

        return state | {"model": cloudpickle.dumps(model)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        library = _networks()[state["library"]]
        if state["library"] == "tensorflow":
            model = _from_bytes(state["model"], "model.keras", _keras)
        else:
            import cloudpickle

            model = cloudpickle.loads(state["model"])
        self.__init__(library, model, state["views"])  # type: ignore[misc]
        if state["classes"] is not None:
            self._made.classes_ = state["classes"]

    def _layout(self, x: np.ndarray) -> np.ndarray:
        self._made._look(x, self._views)
        self._made._follow(self._model)
        return self._made._layout(x)

    def _raw(self, x: np.ndarray) -> np.ndarray:
        found = np.asarray(self._made._values(self._layout(np.asarray(x))))
        return found.reshape(len(found), -1)

    @property
    def note(self) -> str | None:
        """What a run must say of the rows that the network reads."""
        return self._made._run_note

    def on_views(self, x: np.ndarray, views: Sequence[Sequence[int]]) -> TrainedNetwork:
        """The network for rows such as `x`, with these views."""
        made = TrainedNetwork(self._library, self._model, views)
        made._layout(x[:1])
        return made

    def for_classes(self, x: np.ndarray, codes: np.ndarray) -> TrainedNetwork:
        """The network as a classifier of these classes."""
        outputs = self._raw(x[: min(len(x), 256)])
        if outputs.shape[1] != len(codes) and not (outputs.shape[1] == 1 and len(codes) == 2):
            raise ValueError(f"The trained network gives {outputs.shape[1]} outputs, and the dataset has {len(codes)} classes. A classifier has one output for each class, in the order of their names.")
        made = TrainedNetwork(self._library, self._model, self._views)
        made._made.classes_ = codes
        if self._library.framework == "pytorch" and not hasattr(self._model, "_nirs4all_probabilities"):
            inside = bool((outputs >= 0).all() and (outputs <= 1).all())
            self._model._nirs4all_probabilities = inside and (outputs.shape[1] == 1 or bool(np.allclose(outputs.sum(axis=1), 1, atol=1e-3)))
        return made

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The outputs of the network, or the numbers of the classes in a classification."""
        if not hasattr(self._made, "classes_"):
            return self._raw(x)
        return np.asarray(self._made.classes_[self._made._class_numbers(self._layout(np.asarray(x)))])

    def transform(self, x: np.ndarray) -> np.ndarray:
        """The outputs of the network as columns."""
        return self._raw(x)

    @available_if(lambda self: hasattr(self._made, "classes_") and self._made._has_probabilities())
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """One column for each class."""
        return np.asarray(self._made._probabilities(self._layout(np.asarray(x))))


class TrainedHost(SklearnHost):
    """Runs the trained operators of a recipe for Core."""

    def owns(self, operator: Any) -> bool:
        """Whether `operator` is a trained one, as `FrozenEstimator` of scikit-learn says it too."""
        cls = operator if isinstance(operator, type) else type(operator)
        return cls is TrainedOperator or cls.__name__ == "FrozenEstimator" and cls.__module__.startswith("sklearn.")

    def reference(self, operator: Any, role: str | None = None) -> Any:
        """The name of a trained operator, with its file."""
        if not isinstance(operator, (type, TrainedOperator)):
            operator = TrainedOperator.of(operator.estimator)
        written = super().reference(operator, role)
        # An object has no text. Its name goes to the results.
        return written | {"params": {"name": operator.name}} if isinstance(written, dict) and "params" not in written else written


def write_trained(value: Any) -> Any:
    """Read the files of trained operators that a recipe names, as `"scaler.joblib"` or `{"file": "weights.pt", "class": "my.Network"}`."""
    if isinstance(value, (str, Path)):
        return TrainedOperator.of_file(value) if library_of_file(value) else str(value) if isinstance(value, Path) else value
    if isinstance(value, Mapping):
        if "file" in value and (value.keys() != {"file"} or library_of_file(value["file"])):  # Core reads the others.
            if unread := sorted(value.keys() - {"file", "framework", "class", "params"}):
                raise ValueError(f"`{unread[0]}` has no effect beside `file`: a trained operator takes `file`, `framework`, `class` and `params`.")
            return TrainedOperator.of_file(value["file"], value.get("framework"), value.get("class"), value.get("params"))
        return {key: item if key in _NO_OPERATORS else write_trained(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(write_trained(item) for item in value)
    return value


def _rows(operator: Any, x: Any) -> Any:
    """The rows with the names of the columns that the operator learned, when it has some."""
    names = getattr(operator, "feature_names_in_", None)
    if names is None or hasattr(x, "columns") or np.ndim(x) != 2 or np.shape(x)[1] != len(names):
        return x
    import pandas as pd

    return pd.DataFrame(x, columns=names)


# The files.


def _packed(path: Path) -> bytes:
    """The bytes of a file, or those of a folder as a ZIP. The same folder always has the same bytes."""
    if path.is_file():
        return path.read_bytes()
    block = io.BytesIO()
    with zipfile.ZipFile(block, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(item for item in path.rglob("*") if item.is_file()):
            archive.writestr(zipfile.ZipInfo(file.relative_to(path).as_posix()), file.read_bytes(), zipfile.ZIP_DEFLATED)
    return block.getvalue()


def _from_bytes(block: bytes, name: str, read: Callable[[Path], Any]) -> Any:
    """What `read` makes of a file with these bytes."""
    with tempfile.TemporaryDirectory(prefix="nirs4all_trained_") as folder:
        path = Path(folder) / Path(name).name
        path.write_bytes(block)
        return read(path)


def _loaded(block: bytes, framework: str | None, name: str, network: str | None, params: Mapping[str, Any] | None) -> Any:
    """The operator in the bytes of a file or of a folder."""
    if framework in ("joblib", "pickle"):  # joblib reads both, and some programs write its format under the name `.pkl`.
        import joblib

        return joblib.load(io.BytesIO(block))
    if framework == "autogluon":
        return AutoGluonFolder(block)
    if framework == "pytorch":
        return _torch(block, name, network, params)
    if framework == "tensorflow":
        if block[:2] == b"PK" and not name.lower().endswith((".keras", ".h5", ".hdf5")):
            return SavedModel(block)
        if network is not None:
            return _with_keras_weights(block, name, network, params)
        try:
            return _from_bytes(block, name, _keras)
        except ValueError as error:
            if "No model config" in str(error) or name.endswith(".weights.h5"):
                raise ValueError(_alone(name)) from error
            raise
    if framework == "jax":
        raise ValueError(f"`{name}` is a JAX checkpoint, which holds the numbers of a network and not the network. Save the trained operator with "
                         "`result.export_model(\"model.joblib\")`, or the whole run with `result.export(\"model.n4a\")`.")
    known = ", ".join(sorted({*SUFFIXES.values(), "autogluon"}))
    raise ValueError(f"The name `{name}` does not say which library wrote this file. Write it beside the file, as `{{\"file\": \"{name}\", \"framework\": \"joblib\"}}`: {known}.")


def _alone(name: str) -> str:
    return (f"`{name}` holds the weights of a network without its layers. Write the class or the function that makes them, as "
            f"`{{\"file\": \"{name}\", \"class\": \"my_module.MyNetwork\", \"params\": {{}}}}`.")


def _keras(path: Path) -> Any:
    return load_tensorflow().keras.models.load_model(path, compile=False)


def _torch(block: bytes, name: str, network: str | None, params: Mapping[str, Any] | None) -> Any:
    import torch

    found = torch.load(io.BytesIO(block), map_location="cpu", weights_only=False)
    if isinstance(found, Mapping):
        whole = next((found[key] for key in NETWORKS if isinstance(found.get(key), torch.nn.Module)), None)
        if whole is not None:
            return whole
        weights = next((found[key] for key in (*WEIGHTS, *NETWORKS) if isinstance(found.get(key), Mapping)), found)
        if not weights or not all(isinstance(value, torch.Tensor) for value in weights.values()):
            raise ValueError(f"`{name}` holds no network and no weights of PyTorch: its keys are {', '.join(map(str, list(found)[:8]))}.")
        if network is None:
            raise ValueError(_alone(name))
        made = _build(network, params)
        made.load_state_dict(weights)
        return made
    return found


def _with_keras_weights(block: bytes, name: str, network: str, params: Mapping[str, Any] | None) -> Any:
    made = _build(network, params)

    def read(path: Path) -> Any:
        made.load_weights(path)
        return made

    return _from_bytes(block, name if name.endswith(".weights.h5") else "model.weights.h5", read)


def _build(network: str, params: Mapping[str, Any] | None) -> Any:
    factory = imported(network)
    if factory is None:
        raise ValueError(f"`{network}` cannot be imported. Write the full name of the class or of the function of the network, as `my_module.MyNetwork`.")
    try:
        return factory(**(params or {}))
    except TypeError as error:
        raise ValueError(f"`{network}` does not make a network with the parameters {dict(params or {})}: {error}. Write in `params` those of the trained network, its `input_shape` included.") from error


def _networks() -> dict[str, type[Network]]:
    from .jax import JaxNetwork
    from .pytorch import TorchNetwork
    from .tensorflow import TensorFlowNetwork

    return {library.framework: library for library in (TorchNetwork, TensorFlowNetwork, JaxNetwork)}


def _network_of(operator: Any) -> TrainedNetwork | None:
    """A network of PyTorch or Keras with the calls of an estimator."""
    for library in _networks().values():
        if library.framework != "jax" and library.is_model(type(operator)):
            return TrainedNetwork(library, operator)
    return None


class _Folder:
    """A model whose library reads a folder. It keeps the folder as a ZIP."""

    def __init__(self, block: bytes) -> None:
        self._block = block
        self._directory = tempfile.TemporaryDirectory(prefix="nirs4all_trained_")
        with zipfile.ZipFile(io.BytesIO(block)) as archive:
            archive.extractall(self._directory.name)
        self._read(self._directory.name)

    def _read(self, folder: str) -> None:
        raise NotImplementedError

    def __reduce__(self) -> Any:
        return type(self), (self._block,)


class AutoGluonFolder(_Folder):
    """The folder of a `TabularPredictor`."""

    def _read(self, folder: str) -> None:
        from autogluon.tabular import TabularPredictor

        self._predictor = TabularPredictor.load(folder)
        self.n_features_in_ = len(self._predictor.original_features)
        if self._predictor.problem_type != "regression":
            self.classes_ = np.asarray(self._predictor.class_labels)

    def _table(self, x: Any) -> Any:
        import pandas as pd

        return x if hasattr(x, "columns") else pd.DataFrame(x, columns=self._predictor.original_features)

    def predict(self, x: Any) -> np.ndarray:
        """The predictions."""
        return np.asarray(self._predictor.predict(self._table(x)))

    @available_if(lambda self: hasattr(self, "classes_"))
    def predict_proba(self, x: Any) -> np.ndarray:
        """One column for each class."""
        return np.asarray(self._predictor.predict_proba(self._table(x))[list(self.classes_)])


class SavedModel(_Folder):
    """The folder of a TensorFlow `SavedModel`."""

    def _read(self, folder: str) -> None:
        self._loaded = load_tensorflow().saved_model.load(folder)
        signatures = self._loaded.signatures
        if "serving_default" not in signatures:
            raise ValueError("This SavedModel has no signature `serving_default`, so nothing says how it predicts. Save the network as `.keras`.")
        self._call = signatures["serving_default"]
        (_, inputs) = self._call.structured_input_signature
        if len(inputs) != 1:
            raise ValueError(f"This SavedModel has {len(inputs)} inputs, and a step gives it one table.")
        ((self._input, self._spec),) = inputs.items()

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The outputs of the network."""
        import tensorflow

        rows = np.asarray(x)
        if self._spec.shape.rank == 3 and rows.ndim == 2:
            rows = rows[:, :, None]
        outputs = self._call(**{self._input: tensorflow.constant(rows, dtype=self._spec.dtype)})
        if len(outputs) != 1:
            raise ValueError(f"This SavedModel has {len(outputs)} outputs, and a step reads one.")
        found = np.asarray(next(iter(outputs.values())))
        return found.reshape(len(found), -1)
