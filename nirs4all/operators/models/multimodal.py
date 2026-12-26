"""One model on several sources, such as spectra, images and tables, each with its own transform."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA


class TensorPCA(TransformerMixin, BaseEstimator):
    """A PCA of images, series or other arrays, which gives one row of numbers for each sample.

    Args:
        n_components: How many components, or the share of the variance to keep.
        whiten: Whether the components get the same variance.
        random_state: The seed.
    """

    def __init__(self, n_components: int | float | None = None, *, whiten: bool = False, random_state: int | None = None) -> None:
        self.n_components = n_components
        self.whiten = whiten
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> TensorPCA:
        """Learn the components of arrays that have the samples on their first axis."""
        values = np.asarray(X, dtype=float)
        self.pca_ = PCA(n_components=self.n_components, whiten=self.whiten, random_state=self.random_state).fit(values.reshape(len(values), -1))
        self.input_shape_ = values.shape[1:]
        return self

    def transform(self, X: Any) -> np.ndarray:
        """The components of new samples."""
        values = np.asarray(X, dtype=float)
        if values.shape[1:] != self.input_shape_:
            raise ValueError(f"TensorPCA learned arrays of shape {self.input_shape_}, and these have {values.shape[1:]}")
        return np.asarray(self.pca_.transform(values.reshape(len(values), -1)))


class MultimodalRegressor(BaseEstimator):
    """A transform for each source, then one model on their columns side by side.

    In a recipe it stands for `{"branch": {"by_source": True, "steps": transformers}}`, `{"merge": "concat"}` and the model.

    Args:
        transformers: The transform of each source by its name, or None to read the source as it is.
        model: The model.
        name: The name of the model in the results.

    Example:
        >>> MultimodalRegressor({"nir": StandardScaler(), "markers": PCA(5)}, Ridge())
    """

    def __init__(self, transformers: Mapping[str, Any], model: Any, *, name: str | None = None) -> None:
        self.transformers = transformers
        self.model = model
        self.name = name

    def recipe_steps(self, before: list[Any], step: Mapping[str, Any]) -> list[Any]:
        """Write this model in the language of the recipes: a branch for each source, their merge, and the model."""
        steps = {source: [] if transform is None or isinstance(transform, str) and transform == "passthrough" else [transform] for source, transform in self.transformers.items()}
        name = step.get("name") or self.name or type(self.model).__name__
        return [*before, {"branch": {"by_source": True, "steps": steps}}, {"merge": "concat"}, {**step, "name": name, "model": self.model}]


class MultimodalClassifier(MultimodalRegressor):
    """The same as :class:`MultimodalRegressor`, with a classifier as its model."""
