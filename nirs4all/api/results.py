"""What `nirs4all.explain` returns."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ExplainResult:
    """How much each feature moves the predictions of a model.

    Attributes:
        values: One value per feature or group for a fitted profile, one row per sample for row explanations.
        feature_names: The names of these columns.
        base_value: The mean prediction of the background, or None for a fitted profile.
        visualizations: The files of the figures, by name.
        kind: The method.
        model_name: The name of the final model.
        n_samples: The number of explained samples.
        explanation: The complete record `nirs4all.explanation.v1`: rows, axis, groups, output, engine and settings.

    Example:
        >>> result = nirs4all.explain(model, X_test)
        >>> result.top_features[:5]
    """

    values: np.ndarray
    feature_names: list[str]
    base_value: float | np.ndarray | None
    explanation: dict[str, Any]
    kind: str = "auto"
    model_name: str = ""
    n_samples: int = 0
    visualizations: dict[str, Path] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of `values`."""
        return tuple(self.values.shape)

    def _summary(self) -> dict[str, Any]:
        """Core also summarizes values supplied directly to ExplainResult."""
        from nirs4all_core._native_pipeline import _invoke

        if "summary" in self.explanation:
            return self.explanation["summary"]
        return _invoke(None, "explanation-summary", {"values": self.values.tolist()})

    @property
    def mean_abs_shap(self) -> np.ndarray:
        """The mean of the absolute values of each feature."""
        self._require_rows()
        return np.asarray(self._summary()["mean_abs"])

    @property
    def top_features(self) -> list[str]:
        """The names of the features, the most important first."""
        return list(self.get_feature_importance())

    def get_feature_importance(self, top_n: int | None = None, normalize: bool = False) -> dict[str, float]:
        """The mean absolute value of the features, the largest first.

        Args:
            top_n: Only this number of features.
            normalize: Give shares, whose sum is 1.
        """
        summary = self._summary()
        importance = summary["shares" if normalize else "mean_abs"]
        if importance is None:
            raise ValueError("An infinite selectivity ratio has no share of a finite total.")
        return {self.feature_names[at]: float(importance[at]) for at in summary["order"][:top_n]}

    def _require_rows(self) -> None:
        if self.values.ndim == 1:
            raise ValueError(f"`{self.kind}` gives one profile for the model. Use `auto` for values per sample.")

    def get_sample_explanation(self, idx: int) -> dict[str, float]:
        """The value of each feature for one sample."""
        self._require_rows()
        if idx >= len(self.values):
            raise IndexError(f"There is no sample {idx}: {len(self.values)} samples are explained")
        return dict(zip(self.feature_names, map(float, self.values[idx]), strict=True))

    def to_explanation_v1(self) -> dict[str, Any]:
        """A copy of the record `nirs4all.explanation.v1`, which JSON can write."""
        return copy.deepcopy(self.explanation)

    def to_dataframe(self) -> pd.DataFrame:
        """One row per feature for a fitted profile, one row per sample otherwise."""
        if self.values.ndim == 1:
            return pd.DataFrame({"feature": self.feature_names, self.kind: self.values})
        return pd.DataFrame(self.values, columns=self.feature_names)

    def __repr__(self) -> str:
        return f"ExplainResult(shape={self.shape}, explainer={self.kind!r})"

    def __str__(self) -> str:
        shown: Sequence[str] = self.top_features[:5]
        if self.values.ndim == 1:
            return f"{self.model_name or 'Model'}: {self.kind}. Most important features: {', '.join(shown)}"
        return f"{self.model_name or 'Model'}: {self.n_samples} samples explained by {self.kind}. Most important features: {', '.join(shown)}"
