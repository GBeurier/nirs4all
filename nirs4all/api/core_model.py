"""The models that Core fitted: their files, and the one that a function of nirs4all receives."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from nirs4all_core import _models
from nirs4all_core._models import Model
from nirs4all_core._results import Results

from nirs4all._sdk import PythonSdk

from ._trained import TrainedModel, trained_operator


def core_model(source: Any) -> Model | None:
    """The model that `source` is, holds or names, or None for an object of another program."""
    from .session import Session

    if isinstance(source, Session):
        source = source._trained()
    if isinstance(source, Results):
        return source._shortcut
    if isinstance(source, bytes):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.n4a"
            path.write_bytes(source)
            return core_model(path)
    if isinstance(source, (str, Path)):
        if not Path(source).exists():
            raise FileNotFoundError(f"There is no model file `{source}`.")
        operator = trained_operator(source)
        return _models.load_model(source, PythonSdk()) if operator is None else TrainedModel(operator)
    return source if isinstance(source, Model) else None


def load_model(path: str | Path) -> Model:
    """Read a fitted model from its file.

    Args:
        path: A ``.n4a`` file, an ``.onnx``, or the file or the folder that a library of Python wrote: ``.joblib``, ``.pkl``, ``.h5``,
            ``.hdf5``, ``.keras``, ``.pt``, ``.pth`` or ``.ckpt``, or the folder of AutoGluon or of a TensorFlow SavedModel. Python runs the
            code that such a file and the Python operators of a ``.n4a`` hold: open only a file that you trust.

    Returns:
        The model. A `.n4a` that holds results also gives its scores and predictions.

    Example:
        >>> model = nirs4all.load_model("model.n4a")
        >>> model.predict(X_new).predicted
    """
    return fitted_model(Path(path), "load_model")


def fitted_model(model: Any, function: str) -> Model:
    """The model of Core for a function that needs one. Another object is refused."""
    found = core_model(model)
    if found is None:
        raise ValueError(f"`{function}` reads the result of `nirs4all.run`, one of its models, or a `.n4a` file of `export` of nirs4all 1.11 or later.")
    return found


def export(model: Any, path: str | Path, contents: Any = "model") -> Path:
    """Write the ``.n4a`` file of a model with its recipe. See `Model.export`.

    Example:
        >>> nirs4all.export(result, "model.n4a", contents="results")
    """
    return fitted_model(model, "export").export(path, contents)


def refuse(options: Mapping[str, Any]) -> None:
    """Refuse an option that nothing would read."""
    for name, value in options.items():
        if name in ("verbose", "save_charts", "plots_visible", "save_artifacts") and value in (None, False):
            continue
        raise ValueError(f"A model of Core does not take the option `{name}`.")
