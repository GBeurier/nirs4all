"""The fitted model of a run alone, in the format of its library."""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._native_pipeline import NativePipeline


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


def write_model(pipeline: NativePipeline, path: Path) -> None:
    """Write the last model of a fitted recipe, and say what the file leaves out."""
    package = pipeline._record["package"]
    graph = package["effective_plan"]["graph_plan"]["graph"]
    node = package["output_bindings"][0]["node_id"]
    model = pipeline.fitted_step(node)
    if model is None:
        raise ValueError(f"`{node}` keeps no fitted object. Write the whole recipe with `export(\"model.n4a\")`.")
    _writer(path, model)(path)
    kinds = {step["id"]: step["kind"] for step in graph["nodes"]}
    before, found = [node], set[str]()
    while before:
        target = before.pop()
        sources = {edge["source"]["node_id"] for edge in graph["edges"] if edge["target"]["node_id"] == target} - found
        found |= sources
        before.extend(sources)
    left = []
    if any(kinds[step] != "y_transform" for step in found):
        left.append("it reads the rows that the steps before it give, which `transform` computes")
    if any(kinds[step] == "y_transform" for step in found):
        left.append("its predictions are on the scale of the transformed target")
    names = pipeline.classes
    if any(isinstance(name, str) for name in names) and not hasattr(model, "to_n4me"):
        left.append(f"it gives the numbers 0 to {len(names) - 1} for the classes {', '.join(map(str, names))}")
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
