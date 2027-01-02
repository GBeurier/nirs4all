"""Models that another program trained: a fitted object, or its file."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from nirs4all_core import _sklearn_host
from nirs4all_core._models import Model
from nirs4all_core._predictions import Predictions, predictions

from nirs4all.data.inputs import read_dataset
from nirs4all.hosts.trained import TrainedOperator, library_of_file

from ._sdk import PythonSdk
from .core_run import item_of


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
    if isinstance(source, TrainedModel):
        return source.trained
    if isinstance(source, (str, Path)):
        return TrainedOperator.of_file(source) if library_of_file(source) else None
    module = type(source).__module__
    if isinstance(source, Mapping) or module.startswith(("nirs4all.", "nirs4all_core.")) and not module.startswith(("nirs4all.hosts.", "nirs4all.operators.")):
        return None
    return TrainedOperator.of(source) if hasattr(source, "predict") or callable(getattr(source, "state_dict", None)) else None


class TrainedModel(Model):
    """The model of `load_model` for the file of another program. It predicts, and no function trains it again."""

    def __init__(self, operator: TrainedOperator) -> None:
        super().__init__(PythonSdk(), {"name": operator.name, "operator": type(operator.operator).__name__, "steps": []})
        self.trained = operator

    @property
    def classes(self) -> list[Any] | None:
        """The names of the classes of a classifier."""
        found = getattr(self.trained, "classes_", None)
        return None if found is None else list(found)

    def predict(self, data: Any, sample_ids: Any = None, predictor: str | None = None) -> Predictions:
        """Predict new rows. A dataset with measured values gives the scores too."""
        if predictor not in (None, "refit"):
            raise ValueError(f"`{self.name}` is one trained model: it has no predictor `{predictor}`.")
        return predict_trained(self.trained, data, sample_ids)

    @property
    def _fitted(self) -> Any:
        raise ValueError(f"`{self.name}` is the model of another program, which can only predict. Use its file as a step of a recipe for the other functions.")


def predict_trained(model: TrainedOperator, data: Any, sample_ids: Any = None) -> Predictions:
    """Predict new rows with a trained model alone. A classifier answers its own classes."""
    targets = None
    if isinstance(data, Mapping) and "X" in data and "schema" not in data:
        rows: dict[str, Any] = {"sample_ids": data.get("sample_ids"), "metadata": data.get("metadata"), "groups": data.get("groups")}
        x, measured = data["X"], data.get("y")
    elif isinstance(data, (np.ndarray, list)) or hasattr(data, "columns"):
        rows, x, measured = {}, data, None
    else:
        dataset = read_dataset(data)
        rows, x = {"sample_ids": item_of(dataset)["dataset"]["dataset"]["sample_ids"]}, dataset.x()
        measured, targets = dataset.y({"y": "raw"}), dataset.target_names
        measured = measured if len(measured) == len(rows["sample_ids"]) else None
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
    found = np.asarray(_sklearn_host.SklearnHost.call_rows(model, "predict", [x], given))
    classes = getattr(model, "classes_", None)
    several = found.ndim == 2 and found.shape[1] > 1
    if several and classes is not None:  # Each target has its own classes, and its probabilities are no single matrix.
        found, classes = found.astype(str), None
    scores = model.predict_proba(x) if classes is not None and hasattr(model, "predict_proba") else None
    return predictions(found, names, measured=measured, probabilities=scores, classes=None if classes is None else list(classes), targets=targets if several or measured is not None else None,
                       metadata=given.get("metadata"), name=model.name, sdk=PythonSdk())
