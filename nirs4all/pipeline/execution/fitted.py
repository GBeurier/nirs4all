"""Captured Python-host fitted dependency graphs; replay never fits or opens a workspace."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np


@dataclass(frozen=True, eq=False)
class FittedNode:
    """One immutable dependency in the actual fitted raw-input execution graph."""

    operation: str
    inputs: tuple[FittedNode, ...] = ()
    state: Any = None
    artifact_id: str = ""
    target_transformer: Any = None
    target_processing: str = "numeric"
    input_dtype: Any = None

    def __deepcopy__(self, memo: dict[int, Any]) -> FittedNode:
        """Contexts may share already captured, read-only fitted dependencies."""
        return self

    def evaluate(self, X: np.ndarray, cache: dict[int, np.ndarray]) -> np.ndarray:
        """Evaluate this dependency using only its captured owner states."""
        key = id(self)
        if key in cache:
            return cache[key]
        if self.operation == "input":
            result = np.asarray(X)
            if result.ndim != 2 or result.shape[1] != self.state:
                raise ValueError(f"Fitted predictor expects a two-dimensional raw input with {self.state} features")
            if self.input_dtype is not None:
                result = result.astype(self.input_dtype, copy=False)
        elif self.operation == "source":
            values = self.inputs[0].evaluate(X, cache)
            widths = self.state["widths"]
            if values.ndim != 2 or values.shape[1] != sum(widths):
                raise ValueError(f"Fitted source {self.state['source_id']!r} does not match its captured source schema")
            index = self.state["index"]
            offset = sum(widths[:index])
            result = values[:, offset:offset + widths[index]]
        elif self.operation == "transform":
            result = self.state.transform(self.inputs[0].evaluate(X, cache))
        elif self.operation == "model":
            result = np.asarray(self.state.predict(self.inputs[0].evaluate(X, cache)))
            if self.target_transformer is not None and self.target_processing != "numeric":
                shape = result.shape
                values = result.reshape(-1, 1) if result.ndim == 1 else result
                result = self.target_transformer.transform(values, self.target_processing, "numeric", {}).reshape(shape)
        elif self.operation == "probability_features":
            producer = self.inputs[0]
            values = producer.state.predict_proba(producer.inputs[0].evaluate(X, cache))
            result = self.state.extract_features({"y_proba": values}, len(X))
        elif self.operation == "source_mean":
            from nirs4all.controllers.models.stacking.reconstructor import aggregate_test_fold_predictions
            from nirs4all.operators.models.meta import TestAggregation

            # Reconstructor source names may denote several same-named producers.
            # Keep its ordered, float64 accumulation/mean contract, including all
            # exact fitted identities instead of choosing an arbitrary model.
            values = np.asarray([node.evaluate(X, cache) for node in self.inputs], dtype=float)
            result = aggregate_test_fold_predictions(values, np.full(len(values), np.nan), TestAggregation.MEAN, "rmse")
        elif self.operation == "source_folds":
            from nirs4all.controllers.models.stacking.reconstructor import aggregate_test_fold_predictions
            from nirs4all.operators.models.meta import TestAggregation

            values = np.asarray([node.evaluate(X, cache) for node in self.inputs], dtype=float)
            result = aggregate_test_fold_predictions(
                values, np.asarray(self.state["scores"]), TestAggregation(self.state["aggregation"]), self.state["metric"],
            )
        elif self.operation == "concat":
            blocks = [node.evaluate(X, cache) for node in self.inputs]
            result = np.concatenate([block.reshape(len(X), -1) for block in blocks], axis=1)
            if self.state is not None:
                result = result.astype(self.state, copy=False)
        elif self.operation == "aggregate":
            from nirs4all.controllers.shared import PredictionAggregator
            from nirs4all.operators.data.merge import AggregationStrategy

            result = PredictionAggregator.aggregate(
                {name: node.evaluate(X, cache) for name, node in zip(self.state["names"], self.inputs, strict=True)},
                strategy=AggregationStrategy(self.state["strategy"]), model_scores=self.state["scores"],
                proba=self.state["proba"], metric=self.state["metric"],
            )
        else:
            raise ValueError(f"Unsupported fitted dependency operation: {self.operation!r}")
        cache[key] = np.asarray(result)
        return cache[key]


@dataclass
class FittedPredictor:
    """Self-contained Python-host predictor over an actually captured fitted graph."""

    root: FittedNode
    training_steps: list[Any] | None = None
    profile: str = field(default="nirs4all.python.fitted_predictor.v1", init=False)

    def fit(self, X: Any, y: Any = None) -> None:
        """Refuse refitting a captured predictor; replay its original training recipe."""
        raise NotImplementedError("A captured fitted predictor is predict-only; retrain its original training recipe")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict raw rows without fitting, selecting models, or reading a workspace."""
        return self.root.evaluate(np.asarray(X), {})

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Keep the fitted final classifier's probability columns and vocabulary."""
        return cast(np.ndarray, np.asarray(self.root.state.predict_proba(self.root.inputs[0].evaluate(np.asarray(X), {}))))

    @property
    def classes_(self) -> np.ndarray:
        """Expose the exact fitted final classifier column vocabulary."""
        return cast(np.ndarray, np.asarray(self.root.state.classes_))

    @property
    def class_labels_(self) -> np.ndarray:
        """Decode that numeric vocabulary with the captured original target codec."""
        classes = self.classes_
        if self.root.target_transformer is None:
            return classes
        return cast(np.ndarray, self.root.target_transformer.transform(classes.reshape(-1, 1), "numeric", "raw", {}).reshape(-1))
