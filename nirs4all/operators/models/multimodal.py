"""One model on several sources, such as spectra, images and tables, each with its own transform."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone, is_classifier
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_consistent_length, check_is_fitted, column_or_1d, has_fit_parameter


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
        check_is_fitted(self, "pca_")
        values = np.asarray(X, dtype=float)
        if values.shape[1:] != self.input_shape_:
            raise ValueError(f"TensorPCA learned arrays of shape {self.input_shape_}, and these have {values.shape[1:]}")
        return np.asarray(self.pca_.transform(values.reshape(len(values), -1)))


class _Multimodal(BaseEstimator):
    """A transform for each source, then one model on what they give."""

    def __init__(
        self, transformers: Mapping[str, Any], model: Any, *, fusion: str = "early", source_weights: Mapping[str, float] | None = None,
        missing_source_policy: str = "error",
    ) -> None:
        self.transformers = transformers
        self.model = model
        self.fusion = fusion
        self.source_weights = source_weights
        self.missing_source_policy = missing_source_policy

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The parameters, with `transformers__<source>__<parameter>` and `source_weights__<source>` for a search."""
        params: dict[str, Any] = super().get_params(deep=deep)
        for name, transformer in self.transformers.items() if deep else ():
            params[f"transformers__{name}"] = transformer
            params[f"source_weights__{name}"] = (self.source_weights or {}).get(name, 1.0)
            if hasattr(transformer, "get_params"):
                params |= {f"transformers__{name}__{key}": value for key, value in transformer.get_params().items()}
        return params

    def set_params(self, **params: Any) -> Self:
        """Set parameters by the names that `get_params` gives."""
        inside = {key: value for key, value in params.items() if key.startswith(("transformers__", "source_weights__"))}
        super().set_params(**{key: value for key, value in params.items() if key not in inside})
        for key, value in sorted(inside.items(), key=lambda item: item[0].count("__")):  # A transform before its own parameters.
            place, name, *rest = key.split("__", 2)
            if name not in self.transformers:
                raise ValueError(f"`{key}`: there is no source `{name}`. The sources are: {', '.join(self.transformers)}.")
            if place == "source_weights":
                if rest:
                    raise ValueError(f"`{key}`: the weight of a source is one number, `source_weights__{name}`.")
                self.source_weights = {**(self.source_weights or {}), name: value}
            elif rest:
                self.transformers[name].set_params(**{rest[0]: value})
            else:
                self.transformers = {**self.transformers, name: value}
        return self

    @property
    def reads_sources(self) -> tuple[str, ...]:
        """Core gives this model each source apart: `X` maps the name of a source to its block. It needs these ones only."""
        return tuple(self.transformers)

    @property
    def takes_sample_weights(self) -> bool:
        """Whether every part that learns reads the weights of the rows. Core asks it before a run."""
        return not self._reads_widths() and all(_takes_weights(part) for part in (*self.transformers.values(), self.model))

    def fit(self, X: Any, y: Any, *, source_masks: Mapping[str, np.ndarray] | None = None, sample_weight: np.ndarray | None = None) -> Self:
        """Learn the transforms and the model.

        Args:
            X: The block of each source by its name, or a list of the blocks in the order of `transformers`.
            y: The targets.
            source_masks: When samples lack a source: for each source, an array with True for each sample that has it.
            sample_weight: The weight of each sample, for every transform and the model.
        """
        if self.fusion not in ("early", "intermediate"):
            raise ValueError(f"`fusion` is 'early' or 'intermediate', and not {self.fusion!r}.")
        if self.missing_source_policy not in ("error", "zero_with_indicator"):
            raise ValueError(f"`missing_source_policy` is 'error' or 'zero_with_indicator', and not {self.missing_source_policy!r}.")
        if unknown := sorted(set(self.source_weights or {}) - set(self.transformers)):
            raise ValueError(f"`source_weights` names `{unknown[0]}`, which `transformers` does not have.")
        weights = {name: float((self.source_weights or {}).get(name, 1.0)) for name in self.transformers}
        if wrong := [name for name, weight in weights.items() if not 0 <= weight < np.inf]:
            raise ValueError(f"The weight of a source is a finite number from 0 up, and `source_weights` gives {weights[wrong[0]]} for `{wrong[0]}`.")
        blocks, y = self._blocks(X), np.asarray(y)
        check_consistent_length(y, *blocks.values())
        masks = self._masks(X, blocks, source_masks)
        if absent := [name for name, rows in masks.items() if not rows.any()]:
            raise ValueError(f"No training sample has the source `{absent[0]}`.")
        if sample_weight is not None and not self.takes_sample_weights:
            parts = [part for part in (*self.transformers.values(), self.model) if not _takes_weights(part)]
            named = ", ".join(sorted({f"`{type(part).__name__}`" for part in parts})) or "an early network"
            raise ValueError(f"These rows have weights, as the rows of an independent unit have, and {named} takes no `sample_weight`. Use a transform and a model that take it.")
        if sample_weight is not None and not all(rows.all() for rows in masks.values()):
            raise ValueError("Weighted rows need every source: some samples lack one.")
        fitted: dict[str, Any] = {}
        for name, transformer in self.transformers.items():
            passes = transformer is None or isinstance(transformer, str) and transformer == "passthrough"
            fitted[name] = None if passes else clone(transformer).fit(_rows(blocks[name], masks[name]), y[masks[name]], **_weights(transformer, sample_weight))
        encoded = self._encoded(blocks, masks, fitted, weights)
        if self.fusion == "early":
            model = clone(self.model).fit(np.hstack(encoded), y, **_weights(self.model, sample_weight))
        elif self._reads_widths():
            model = _fit_blocks(self.model, encoded, y)
        else:
            model = clone(self.model).fit(encoded, y, **_weights(self.model, sample_weight))
        # A fit that fails leaves the model as it was.
        self.transformers_, self.source_weights_, self.model_ = fitted, weights, model
        self.source_names_ = tuple(fitted)
        self.input_shapes_ = {name: np.shape(blocks[name])[1:] for name in fitted}
        self.output_widths_ = {name: block.shape[1] for name, block in zip(fitted, encoded, strict=True)}
        return self

    def predict(self, X: Any, *, source_masks: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
        """Predict new samples, which have the same sources."""
        features = self._features(X, source_masks)
        return np.asarray(self.model_.predict(features))

    def _features(self, X: Any, masks: Mapping[str, np.ndarray] | None) -> Any:
        check_is_fitted(self, "model_")
        blocks = self._blocks(X)
        for name, shape in self.input_shapes_.items():
            if np.shape(blocks[name])[1:] != shape:
                raise ValueError(f"The model learned samples of shape {shape} from the source `{name}`, and these have {np.shape(blocks[name])[1:]}.")
        encoded = self._encoded(blocks, self._masks(X, blocks, masks), self.transformers_, self.source_weights_)
        return np.hstack(encoded) if self.fusion == "early" or self._reads_widths() else encoded

    def _reads_widths(self) -> bool:
        """Whether the model is one of Methods that takes one matrix and the width of each block."""
        from n4m import roles

        return isinstance(self.model, roles.NativeRegressor) and self.model.input_requirements()["blocks"] != "none"

    def _blocks(self, X: Any) -> dict[str, Any]:
        if isinstance(X, Mapping):
            blocks = dict(X)
        elif isinstance(X, (list, tuple)) and len(X) == len(self.transformers) and all(np.ndim(block) > 1 for block in X):
            blocks = dict(zip(self.transformers, X, strict=True))
        else:
            blocks = {next(iter(self.transformers)): X} if len(self.transformers) == 1 else {}
        if absent := [name for name in self.transformers if name not in blocks]:
            raise ValueError(f"`transformers` names the source {absent[0]!r}, and the dataset has {sorted(blocks)}.")
        named = {name: blocks[name] for name in self.transformers}
        return {name: block if hasattr(block, "iloc") or issparse(block) else np.asarray(block) for name, block in named.items()}

    def _masks(self, X: Any, blocks: Mapping[str, Any], given: Mapping[str, np.ndarray] | None) -> dict[str, np.ndarray]:
        """Which samples have each source."""
        masks = {name: np.ones(np.shape(block)[0], dtype=bool) for name, block in blocks.items()}
        if given is None:
            return masks
        known = {*blocks, *X} if isinstance(X, Mapping) else set(blocks)
        if not isinstance(given, Mapping) or not set(blocks) <= set(given) <= known:
            raise ValueError(f"`source_masks` maps each source to its array, without another name: {', '.join(masks)}.")
        for name, rows in masks.items():
            mask = np.asarray(given[name])
            if mask.dtype != bool or mask.shape != rows.shape or np.ma.isMaskedArray(given[name]):
                raise ValueError(f"`source_masks` needs an array of {len(rows)} True or False for `{name}`, one for each sample.")
            if self.missing_source_policy == "error" and not mask.all():
                raise ValueError(f"{int((~mask).sum())} samples lack the source `{name}`: write `missing_source_policy='zero_with_indicator'` to train with them.")
            masks[name] = mask
        return masks

    def _encoded(self, blocks: Mapping[str, Any], masks: Mapping[str, np.ndarray], transformers: Mapping[str, Any], weights: Mapping[str, float]) -> list[np.ndarray]:
        """What each transform gives, with the weight of its source. A sample without a source has zeros, and one more column says so."""
        encoded = []
        for name, transformer in transformers.items():
            rows = masks[name]
            if not rows.any():
                encoded.append(np.zeros((len(rows), self.output_widths_[name])))
                continue
            made = _rows(blocks[name], rows)
            made = made if transformer is None else transformer.transform(made)
            found = np.asarray(made.toarray() if issparse(made) else made, dtype=float)
            if found.ndim != 2 and (self.fusion == "early" or self._reads_widths()):
                raise ValueError(f"The model reads one row of numbers for each sample, and the source `{name}` gives {found.shape[1:]}: use a transform such as `TensorPCA`.")
            if self.missing_source_policy == "zero_with_indicator":
                full = np.zeros((len(rows), found.shape[1] + 1))
                full[rows, :-1], full[:, -1] = found, rows
                found = full
            encoded.append(found * weights[name])
        return encoded


class MultimodalRegressor(RegressorMixin, _Multimodal):
    """A transform for each source, then one model on their columns.

    Args:
        transformers: The transform of each source by its name. `None` or `"passthrough"` keeps the source as it is. The model does not
            read a source of the dataset without a name here.
        model: The model.
        fusion: `"early"` puts the columns side by side for the model. `"intermediate"` gives the model a list of blocks, as `MBPLS` reads.
        source_weights: What multiplies the columns of a source, 1 by default. 0 leaves the source out.
        missing_source_policy: `"error"`, or `"zero_with_indicator"` for samples that lack a source: they have zeros there, and each source
            gets one more column that says which samples have it.

    Example:
        >>> MultimodalRegressor({"nir": StandardScaler(), "markers": PCA(5)}, Ridge())
    """

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.target_tags.multi_output = get_tags(self.model).target_tags.multi_output
        return tags


class MultimodalClassifier(ClassifierMixin, _Multimodal):
    """The same as :class:`MultimodalRegressor`, with a classifier as its model."""

    def fit(self, X: Any, y: Any, *, source_masks: Mapping[str, np.ndarray] | None = None, sample_weight: np.ndarray | None = None) -> Self:
        """Learn the transforms and the classifier from one column of classes. The arguments are those of the regressor."""
        if not is_classifier(self.model):
            raise ValueError(f"`model` is a classifier here, and `{type(self.model).__name__}` is none.")
        y = column_or_1d(y)
        check_classification_targets(y)
        return super().fit(X, y, source_masks=source_masks, sample_weight=sample_weight)

    @property
    def classes_(self) -> np.ndarray:
        """The classes, in the order of the columns of `predict_proba`."""
        return np.asarray(self.model_.classes_)

    @available_if(lambda self: hasattr(getattr(self, "model_", self.model), "predict_proba"))
    def predict_proba(self, X: Any, *, source_masks: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
        """The probability of each class."""
        features = self._features(X, source_masks)
        return np.asarray(self.model_.predict_proba(features))

    @available_if(lambda self: hasattr(getattr(self, "model_", self.model), "decision_function"))
    def decision_function(self, X: Any, *, source_masks: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
        """The score of each class, or of the second one of two classes."""
        features = self._features(X, source_masks)
        return np.asarray(self.model_.decision_function(features))


def _rows(block: Any, rows: np.ndarray) -> Any:
    return block.iloc[rows] if hasattr(block, "iloc") else block[rows]

    @available_if(lambda self: hasattr(getattr(self, "model_", self.model), "decision_function"))
    def decision_function(self, X: Any, *, source_masks: Mapping[str, np.ndarray] | None = None) -> np.ndarray:
        """The score of each class, or of the second one of two classes."""
        return np.asarray(self.model_.decision_function(self._features(X, source_masks)))


def _takes_weights(part: Any) -> bool:
    if part is None or isinstance(part, str):  # It learns nothing.
        return True
    return all(_takes_weights(step) for _, step in part.steps) if isinstance(part, Pipeline) else bool(has_fit_parameter(part, "sample_weight"))


def _weights(part: Any, weights: np.ndarray | None) -> dict[str, Any]:
    """How `fit` of a part receives the weights: a Pipeline takes them for each step."""
    if weights is None or part is None or isinstance(part, str):
        return {}
    if isinstance(part, Pipeline):
        return {f"{name}__{key}": value for name, step in part.steps for key, value in _weights(step, weights).items()}
    return {"sample_weight": weights}


def _fit_blocks(model: Any, blocks: list[np.ndarray], y: np.ndarray) -> Any:
    """Fit a model of Methods on blocks. Core gives it their widths."""
    from n4m import roles
    from nirs4all_core import N4mRolePipeline

    from nirs4all.hosts import PythonHost

    fitted = N4mRolePipeline.fit_recipe({"pipeline": [PythonHost().recipe(model)]}, np.hstack(blocks), y, blocks=[block.shape[1] for block in blocks])
    ((_, state, _),) = fitted.pipeline.export_states()
    return roles.NativeEstimator.from_n4me(state)
