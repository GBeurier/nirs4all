"""The fitted model of a run alone, in the format of its library."""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


def unpickled(state: bytes | None, classes: Callable[[], Sequence[Any]] | None = None) -> Any:
    """The object of a fitted step: one of a Python library, or an estimator of n4m, whose state has numbers for the `classes`."""
    if state is None or state[:4] != b"N4ME":
        return None if state is None else pickle.loads(state)
    import numpy as np
    from n4m.roles import NativeEstimator

    made = NativeEstimator.from_n4me(state)
    names = classes() if classes is not None and hasattr(made, "classes_") else ()
    if any(isinstance(name, str) for name in names):
        made._label_names_ = np.asarray(names)
    return made


def write_model(model: Any, before: set[str], classes: Sequence[Any], path: Path) -> None:
    """Write a fitted model alone, and say what the file leaves out. `before` has the kinds of the steps before it."""
    _writer(path, model)(path)
    left = []
    if before - {"y_transform"}:
        left.append("it reads the rows that the steps before it give, which `transform` computes")
    if "y_transform" in before:
        left.append("its predictions are on the scale of the transformed target")
    if any(isinstance(name, str) for name in classes) and not hasattr(model, "to_n4me"):
        left.append(f"it gives the numbers 0 to {len(classes) - 1} for the classes {', '.join(map(str, classes))}")
    if left:
        warnings.warn(f"{path.name} holds the last model alone: {'; '.join(left)}. `export(\"model.n4a\")` writes the whole recipe.", UserWarning, stacklevel=3)


def _writer(path: Path, model: Any) -> Callable[[Path], Any]:
    """The function that writes `model` in the format that the name of the file says."""
    suffix = path.suffix.lower()
    # A host gives the network of its library in `model`.
    network = getattr(model, "model", model)
    if suffix in (".pkl", ".pickle"):
        return lambda file: file.write_bytes(pickle.dumps(model))
    if suffix in (".keras", ".h5") and hasattr(network, "get_weights"):
        return lambda file: network.save(file)
    if suffix in (".pt", ".pth") and hasattr(network, "state_dict"):
        import torch

        return lambda file: torch.save(network, file)
    if suffix == ".n4me" and hasattr(model, "to_n4me"):
        return lambda file: file.write_bytes(model.to_n4me(allow_training_rows=True))
    if suffix in (".json", ".ubj", ".cbm") and hasattr(model, "save_model"):
        return lambda file: model.save_model(file)
    if suffix not in ("", ".joblib"):
        raise ValueError(
            f"`{suffix}` cannot hold a {type(network).__name__}. Write `.joblib` or `.pkl` for any model, `.keras` or `.h5` for Keras, "
            "`.pt` for PyTorch, `.n4me` for n4m, `.json` for XGBoost and `.cbm` for CatBoost.")
    import joblib

    return lambda file: joblib.dump(model, file)
