"""Models that another program trained: a fitted object, or its file."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core import _sklearn_host

from nirs4all.data.inputs import read_dataset
from nirs4all.hosts.trained import TrainedOperator, library_of_file

from .core_run import record_of
from .results import PredictResult


def trained(source: Any, *, framework: str | None = None, network: Any = None, params: Mapping[str, Any] | None = None) -> TrainedOperator:
    """Use a trained model or transformer in a recipe as it is: no fold and no final training changes it.

    The path of a file is enough in a recipe, as ``{"model": "ridge.joblib"}``. This function is for a fitted object, which
    a recipe would train again, and for a file that does not say enough by itself.

    Args:
        source: A fitted object, or the file or the folder of a trained one. Python runs the code that such a file holds:
            open only a file that you trust.
        framework: The library that reads the file, when its name does not say it: ``joblib``, ``pickle``, ``tensorflow``,
            ``pytorch`` or ``autogluon``.
        network: The class or the function that makes the network, for a file that holds the weights alone.
        params: The parameters of this class or function.

    Returns:
        The step for a recipe, which ``nirs4all.predict`` takes too.

    Example:
        >>> recipe = [nirs4all.trained(fitted_scaler), {"model": PLSRegression(5)}]
        >>> recipe = [{"model": nirs4all.trained("weights.pt", network=MyNetwork, params={"channels": 8})}]
    """
    if isinstance(source, (str, Path)):
        return TrainedOperator.of_file(source, framework, network, params)
    if framework is not None or network is not None or params:
        raise ValueError("`framework`, `network` and `params` say how to read a file, and this is an object.")
    return TrainedOperator.of(source)


def trained_operator(source: Any) -> TrainedOperator | None:
    """The trained operator that `source` is or names, or None for a model of nirs4all."""
    if isinstance(source, TrainedOperator):
        return source
    if isinstance(source, (str, Path)):
        return TrainedOperator.of_file(source) if library_of_file(source) else None
    module = type(source).__module__
    if isinstance(source, Mapping) or module.startswith(("nirs4all.", "nirs4all_core.")) and not module.startswith(("nirs4all.hosts.", "nirs4all.operators.")):
        return None
    return TrainedOperator.of(source) if hasattr(source, "predict") or callable(getattr(source, "state_dict", None)) else None


def predict_trained(model: TrainedOperator, data: Any, sample_ids: Any = None) -> PredictResult:
    """Predict new rows with a trained model alone. A classifier answers its own classes."""
    if isinstance(data, Mapping) and "X" in data and "schema" not in data:
        rows: dict[str, Any] = {"sample_ids": data.get("sample_ids"), "metadata": data.get("metadata"), "groups": data.get("groups")}
        x = data["X"]
    elif isinstance(data, (np.ndarray, list)) or hasattr(data, "columns"):
        rows, x = {}, data
    else:
        dataset = read_dataset(data)
        rows, x = {"sample_ids": record_of(dataset)["dataset"]["sample_ids"]}, dataset.x()
    if sample_ids is not None:
        rows["sample_ids"] = sample_ids
    if not hasattr(x, "columns"):
        x = np.atleast_2d(np.asarray(x, dtype=float))
    operator = model.operator
    if not hasattr(operator, "predict"):
        raise ValueError(f"`{model.name}` is a transformer: it has no `predict`. Use it as a step of a recipe, or call its `transform`.")
    names = rows.get("sample_ids")
    if names is not None and len(names) != len(x):
        raise ValueError(f"There are {len(names)} sample_ids for {len(x)} rows.")
    wanted = getattr(operator, "n_features_in_", None)
    if wanted is not None and np.shape(x)[1] != wanted:
        raise ValueError(f"`{model.name}` was trained on {wanted} columns, and receives {np.shape(x)[1]}.")
    given = {key: value for key, value in rows.items() if value is not None}
    found = _sklearn_host.SklearnHost.call_rows(model, "predict", [x], given)
    found = np.asarray(found)
    found = found[:, 0] if found.ndim == 2 and found.shape[1] == 1 else found
    scores = model.predict_proba(x) if hasattr(model, "predict_proba") else None
    classes = None if scores is None else [str(label) for label in model.classes_]
    return PredictResult(found, metadata={}, model_name=model.name or "", sample_ids=names, y_proba=scores, class_names=classes, raw_values=found)
