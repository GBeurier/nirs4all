"""Classes that nirs4all 1.10 still had, read from the archives that still name them. Private: no recipe and no import uses this."""

from __future__ import annotations

import io
import re
import zlib
from importlib import import_module
from inspect import signature
from pathlib import Path
from typing import Any

import numpy as np
from joblib.numpy_pickle import NumpyUnpickler
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.utils import check_array

from nirs4all.operators._removed_names import AOM_MODULES, REPLACEMENTS, current_step


class StandardNormalVariate(TransformerMixin, BaseEstimator):
    def __init__(self, axis: int = 1, with_mean: bool = True, with_std: bool = True, ddof: int = 0, copy: bool = True):  # A retrain clones the step.
        self.axis, self.with_mean, self.with_std, self.ddof, self.copy = axis, with_mean, with_std, ddof, copy

    def fit(self, X: Any, y: Any = None) -> Any:
        return self

    def transform(self, X: Any) -> np.ndarray:
        X = check_array(X, dtype=(np.float64, np.float32, np.float16))
        kernel = import_module("n4m.transform.scatter").SNV(with_mean=bool(self.with_mean), with_std=bool(self.with_std), ddof=self.ddof)
        return np.asarray(kernel.transform(X.T).T if self.axis == 0 else kernel.transform(X), dtype=X.dtype)  # the type of the input, as in 1.10


class SavitzkyGolay(StandardNormalVariate):
    def __init__(self, window_length: int = 11, polyorder: int = 3, deriv: int = 0, delta: float = 1.0, *, copy: bool = True):
        self.window_length, self.polyorder, self.deriv, self.delta, self.copy = window_length, polyorder, deriv, delta, copy

    def transform(self, X: Any) -> np.ndarray:
        X, params = np.asarray(X), {name: getattr(self, name) for name in ("window_length", "polyorder", "deriv", "delta")}
        return np.asarray(import_module("n4m.transform.smoothing").SavitzkyGolay(**params, mode="interp").transform(X), dtype=np.float32 if X.dtype == np.float32 else np.float64)


class ArchivedAomlib(RegressorMixin, BaseEstimator):
    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self._backend.predict(np.asarray(X, dtype=np.float64))).ravel()


# An archive can find a fitted transform by the name of its class: the two transforms keep that name.
_READ = {"StandardNormalVariate": StandardNormalVariate, "SavitzkyGolay": SavitzkyGolay, "AOMPLSAomlibRegressor": ArchivedAomlib}


class _ArchiveUnpickler(NumpyUnpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(AOM_MODULES) and name not in _READ:
            raise ValueError(f"This archive was exported by nirs4all {self.saved_by} and holds {name}. This class belonged to the Python copy of AOM, which nirs4all no longer has. "
                             + (f"Train again with n4m.{REPLACEMENTS[name]}." if name in REPLACEMENTS else "The class was removed."))
        return _READ[name] if module.startswith("nirs4all.operators.") and name in _READ else super().find_class(module, name)


def load_archived(path: Path, saved_by: str) -> Any:
    data = path.read_bytes()
    native = {"ensure_native_byte_order": True} if "ensure_native_byte_order" in signature(NumpyUnpickler.__init__).parameters else {}
    reader = _ArchiveUnpickler(str(path), io.BytesIO(zlib.decompress(data) if data[:1] == b"x" else data), **native)
    reader.saved_by = saved_by
    return reader.load()


def rename_steps(value: Any, fitted: bool = False) -> Any:
    """Name the ``n4m`` method, with the defaults of 1.10 written out, in a recorded recipe. A ``fitted`` one gets the private classes above."""
    name, params = (value.get("class"), value.get("params") or {}) if isinstance(value, dict) else (value, {})
    if isinstance(name, str) and (now := current_step(name, {} if fitted else params, archive=True)):
        return now if not fitted else _READ[old]() if (old := name.rpartition(".")[2]) in _READ else value
    if isinstance(value, dict):
        return {key: rename_steps(item, fitted) for key, item in value.items()}
    return [rename_steps(item, fitted) for item in value] if isinstance(value, list) else value


def before_1_11(saved_by: str | None) -> bool:
    return tuple(map(int, re.findall(r"\d+", saved_by or "0")[:2])) < (1, 11)


def read_recipe(value: Any, saved_by: str | None) -> Any:
    """The recorded recipe of an archive, with the defaults of n4m 1.10.0 written out when an SDK before 1.11 saved it."""
    from nirs4all.pipeline.config.stored_recipes import write_defaults

    return write_defaults(rename_steps(value), published=True) if before_1_11(saved_by) else rename_steps(value)


def published_model(value: Any) -> Any:
    """A model of 1.10.0 to train again: its ``n4m`` estimators are new ones, with the values that they had in 1.10.0."""
    from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component
    from nirs4all.pipeline.config.stored_recipes import write_defaults

    if isinstance(value, (list, tuple)):
        items = [published_model(item) for item in value]
        return value if all(new is old for new, old in zip(items, value, strict=True)) else type(value)(items)
    if isinstance(value, type) or not hasattr(value, "get_params"):
        return value
    cls = type(value)
    if cls.__module__.startswith(("n4m.", "pls4all.")):  # An option that 1.10.0 did not have is missing in the object.
        params = {key: serialize_component(vars(value)[key]) for key in signature(cls.__init__).parameters if key in vars(value)}
        return deserialize_component(write_defaults({"class": serialize_component(cls), "params": params}, published=True))
    for key, old in value.get_params(deep=False).items():
        if (new := published_model(old)) is not old:
            value.set_params(**{key: new})
    return value
