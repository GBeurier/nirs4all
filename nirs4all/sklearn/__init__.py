"""A trained model of nirs4all as an estimator of scikit-learn, for the tools that call `predict` and `score`.

Example:
    >>> from nirs4all.sklearn import NIRSPipeline
    >>> model = NIRSPipeline.from_result(nirs4all.run(pipeline, dataset))
    >>> model.score(X_test, y_test)
    >>> shap.Explainer(model.predict, X_background)(X_test)
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import numpy as np
from nirs4all_core import NativePipeline, RunResult
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from nirs4all.api.core_model import core_model, name_of
from nirs4all.api.predict import predict
from nirs4all.api.results import PredictResult

__all__ = ["NIRSPipeline", "NIRSPipelineClassifier"]


class _TrainedModel(BaseEstimator):
    """What a regressor and a classifier share: a model that `nirs4all.run` trained.

    Args:
        model: The result of `nirs4all.run`, one of its rows, or a `.n4a` file.
    """

    def __init__(self, model: Any = None) -> None:
        self.model = model

    @classmethod
    def from_result(cls, result: RunResult, source: Mapping[str, Any] | None = None) -> Self:
        """The selected model of a result, or the one of the row `source`."""
        return cls(result if source is None else result.model_of(source))

    @classmethod
    def from_bundle(cls, path: str | Path) -> Self:
        """The model of a `.n4a` file."""
        if not Path(path).is_file():
            raise FileNotFoundError(f"There is no model file `{path}`.")
        return cls(core_model(path) or path)

    def fit(self, X: Any, y: Any = None) -> Self:
        """Refused: `nirs4all.run` trains, and `nirs4all.retrain` trains again on new data."""
        raise NotImplementedError(f"`{type(self).__name__}` has a trained model. Train with `nirs4all.run`, then use `{type(self).__name__}.from_result(result)`.")

    def __sklearn_is_fitted__(self) -> bool:
        return self.model is not None

    @property
    def model_name(self) -> str:
        """The name of the final model."""
        model = core_model(self.model)
        return name_of(model) if isinstance(model, NativePipeline) else ""

    def _answer(self, X: Any) -> PredictResult:
        if self.model is None:
            raise ValueError(f"`{type(self).__name__}` has no model: use `from_result(result)` or `from_bundle(path)`.")
        return predict(self.model, np.asarray(X))

    def predict(self, X: Any) -> np.ndarray:
        """The predictions for new rows."""
        return self._answer(X).values


class NIRSPipeline(RegressorMixin, _TrainedModel):
    """A trained regression model. `score` is R2."""


class NIRSPipelineClassifier(ClassifierMixin, _TrainedModel):
    """A trained classification model. `score` is the accuracy."""

    @property
    def classes_(self) -> np.ndarray:
        """The labels of the columns of `predict_proba`. A `.n4a` file keeps those that are text."""
        model = core_model(self.model)
        record = model._record if isinstance(model, NativePipeline) else {}
        if "results" in record:
            axis = record["results"]["manifest"]["classification_axes"][-1]
            labels = [name if axis["label_type"] == "str" else json.loads(name) for name in axis["label_names"]]
        else:
            labels = record["package"]["output_bindings"][-1]["class_labels"][-1] if record else []
        if not labels:
            raise AttributeError("This model does not say its classes. `nirs4all.predict` gives them in `class_names`.")
        return np.asarray(labels)

    def predict_proba(self, X: Any) -> np.ndarray:
        """The probability of each class of `classes_`."""
        found = self._answer(X).y_proba
        if found is None:
            raise AttributeError("This model gives no probabilities.")
        return np.asarray(found)
