"""A trained model of nirs4all as an estimator of scikit-learn, for the tools that call `predict` and `score`.

Example:
    >>> from nirs4all.sklearn import NIRSPipeline
    >>> model = NIRSPipeline.from_result(nirs4all.run(pipeline, dataset))
    >>> model.score(X_test, y_test)
    >>> shap.Explainer(model.predict, X_background)(X_test)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import numpy as np
from nirs4all_core._models import Model
from nirs4all_core._predictions import Predictions, _label
from nirs4all_core._results import Results
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from nirs4all.api.core_model import core_model
from nirs4all.api.predict import predict
from nirs4all.api.transform import transform

__all__ = ["NIRSPipeline", "NIRSPipelineClassifier"]


class _TrainedModel(BaseEstimator):
    """What a regressor and a classifier share: a model that `nirs4all.run` trained.

    Args:
        model: The result of `nirs4all.run`, one of its models, or a `.n4a` file.
    """

    def __init__(self, model: Any = None) -> None:
        self.model = model

    @classmethod
    def from_result(cls, result: Results, model: Model | None = None) -> Self:
        """The best model of a result, or the one of its models that `model` is."""
        if model is None and not len(result.models):
            raise ValueError("This result has no scored model to take.")
        return cls(result if model is None else model)

    @classmethod
    def from_bundle(cls, path: str | Path) -> Self:
        """The model of a `.n4a` file."""
        if not Path(path).is_file():
            raise FileNotFoundError(f"There is no model file `{path}`.")
        return cls(core_model(path))

    def fit(self, X: Any, y: Any = None) -> Self:
        """Refused: `nirs4all.run` trains, and `nirs4all.retrain` trains again on new data."""
        raise NotImplementedError(f"`{type(self).__name__}` has a trained model. Train with `nirs4all.run`, then use `{type(self).__name__}.from_result(result)`.")

    def __sklearn_is_fitted__(self) -> bool:
        return self.model is not None

    def __repr__(self, N_CHAR_MAX: int = 700) -> str:
        parts = ["not fitted"] if self.model is None else ["fitted", f"model={self.model_name!r}"]
        if classes := len(getattr(self, "classes_", ())):
            parts.append(f"n_classes={classes}")
        return f"{type(self).__name__}({', '.join(parts)})"

    @property
    def model_name(self) -> str:
        """The name of the final model."""
        model = core_model(self.model)
        return "" if model is None else model.name or ""

    def _answer(self, X: Any) -> Predictions:
        if self.model is None:
            raise ValueError(f"`{type(self).__name__}` has no model: use `from_result(result)` or `from_bundle(path)`.")
        return predict(self.model, np.asarray(X))

    def predict(self, X: Any) -> np.ndarray:
        """The predictions for new rows."""
        return self._answer(X).predicted

    def transform(self, X: Any) -> np.ndarray:
        """The rows that the model reads: `X` after the fitted steps. `nirs4all.transform` also gives them after one step."""
        tables = transform(self.model, np.asarray(X))
        if len(tables) > 1:
            raise ValueError(f"This pipeline has {len(tables)} models, which read different columns. `nirs4all.transform(model, X)` gives one table for each.")
        return np.asarray(tables[0].values)

    def get_transformers(self) -> list[dict[str, Any]]:
        """The steps before the model: `name`, `operator`, `params`, `kind`, `branch`, `node`, and in `fitted` the fitted object of the
        step: of its Python library, or an estimator of n4m. A step that learns nothing can have None there."""
        model: Any = core_model(self.model)
        return [] if model is None else [{**step, "fitted": model.fitted_step(step["node"])} for step in model._fitted_steps]


class NIRSPipeline(RegressorMixin, _TrainedModel):
    """A trained regression model. `score` is R2."""


class NIRSPipelineClassifier(ClassifierMixin, _TrainedModel):
    """A trained classification model. `score` is the accuracy."""

    @property
    def classes_(self) -> np.ndarray:
        """The labels of the columns of `predict_proba`, as `y` had them: a class `1` is a number, and a class `"1"` a text."""
        model = core_model(self.model)
        labels = None if model is None else model._facts.get("class_names")
        if not labels:
            raise AttributeError("This model does not say its classes. `nirs4all.predict` gives them in `classes`.")
        return np.asarray(labels)

    def predict(self, X: Any) -> np.ndarray:
        """The class of each new row, one of `classes_`."""
        found = super().predict(X)
        labels = getattr(self, "classes_", found)
        own = {_label(label): label for label in labels.tolist()} if labels.ndim == found.ndim == 1 else {}
        return np.asarray([own.get(name, name) for name in found]) if own else found

    def predict_proba(self, X: Any) -> np.ndarray:
        """The probability of each class of `classes_`."""
        found = self._answer(X).probabilities
        if found is None:
            raise AttributeError("This model gives no probabilities.")
        return np.asarray(found)
