"""Classes that nirs4all 1.10 still had, read from the archives that still name them. Private: no recipe and no import uses this."""

from __future__ import annotations

import io
import zlib
from importlib import import_module
from inspect import signature
from pathlib import Path
from typing import Any

import numpy as np
from joblib.numpy_pickle import NumpyUnpickler
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.utils import check_array


class StandardNormalVariate(TransformerMixin, BaseEstimator):
    def fit(self, X: Any, y: Any = None) -> Any:
        return self

    def transform(self, X: Any) -> np.ndarray:
        X = check_array(X, dtype=(np.float64, np.float32, np.float16))
        kernel = import_module("n4m.transform.scatter").SNV(with_mean=bool(self.with_mean), with_std=bool(self.with_std), ddof=self.ddof)
        return np.asarray(kernel.transform(X.T).T if self.axis == 0 else kernel.transform(X), dtype=X.dtype)  # the type of the input, as in 1.10


class SavitzkyGolay(StandardNormalVariate):
    def transform(self, X: Any) -> np.ndarray:
        X, params = np.asarray(X), {name: getattr(self, name) for name in ("window_length", "polyorder", "deriv", "delta")}
        return np.asarray(import_module("n4m.transform.smoothing").SavitzkyGolay(**params, mode="interp").transform(X), dtype=np.float32 if X.dtype == np.float32 else np.float64)


class ArchivedAomlib(RegressorMixin, BaseEstimator):
    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self._backend.predict(np.asarray(X, dtype=np.float64))).ravel()


# An archive can find a fitted transform by the name of its class: the two transforms keep that name.
_READ = {"StandardNormalVariate": StandardNormalVariate, "SavitzkyGolay": SavitzkyGolay, "AOMPLSAomlibRegressor": ArchivedAomlib}
_OLD_STEPS: dict[Any, tuple[str, dict[str, Any]]] = {
    "nirs4all.operators.transforms.scalers.StandardNormalVariate": ("n4m:preprocessing.scatter.snv", {}),
    "nirs4all.operators.transforms.nirs.SavitzkyGolay": ("n4m:preprocessing.derivatives.savitzky_golay", {"window_length": 11, "polyorder": 3, "mode": "interp"}),
}
#: Models of the Python AOM copy with an equal in Methods, measured on the same operators, folds and penalties.
AOM_REPLACEMENTS = {
    "AOMRidgeRegressor": "AOMRidgeSuperblock, or AOMRidgeGlobal, AOMRidgeActiveSuperblock, AOMRidgeMKLSuperblock for another selection",
    "AOMRidgePLS": "AOMRidgePLSSuperblock(ridge_space='scores')",
    "AOMMultiKernelRidge": "AOMRidgeMKLSuperblock(block_scaling='trace')",
    **{f"{name}PLSRidge": f"AOMChainRidgePLS(policy='{policy}')" for name, policy in (("SingleChain", "single"), ("HardAOMChain", "hard"), ("SoftAOMChain", "soft"))},
}


class _ArchiveUnpickler(NumpyUnpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("nirs4all.operators.models._aom_nirs", "nirs4all.operators.models.sklearn.aom_", "nirs4all.operators.models.sklearn.pop_")) and name not in _READ:
            raise ValueError(f"This archive was exported by nirs4all {self.saved_by} and holds {name}. This class belonged to the Python copy of AOM, which nirs4all no longer has. "
                             + (f"Train again with n4m.roles.{AOM_REPLACEMENTS[name]}." if name in AOM_REPLACEMENTS else "The class was removed."))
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
    if isinstance(name, str) and name in _OLD_STEPS:
        method, defaults = _OLD_STEPS[name]  # n4m has no SNV of the columns: the retraining refuses the old name
        return _READ[name.rpartition(".")[2]]() if fitted else value if params.get("axis", 1) != 1 else {
            "class": method, "params": {**defaults, **{key: item for key, item in params.items() if key not in ("copy", "axis")}}}
    if isinstance(value, dict):
        return {key: rename_steps(item, fitted) for key, item in value.items()}
    return [rename_steps(item, fitted) for item in value] if isinstance(value, list) else value
