"""What `nirs4all.predict` and `nirs4all.explain` return. The result of a run is the `RunResult` of Core."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nirs4all_core import _scoring_targets
from nirs4all_io.rows import prediction_names


@dataclass(frozen=True)
class PredictionInterval:
    """The lower and upper limits at one coverage, with the shape of the predictions."""

    coverage: float
    lower: np.ndarray
    upper: np.ndarray


@dataclass
class PredictResult:
    """The predictions of a model for some rows.

    Attributes:
        y_pred: The predicted values, or the labels of a classifier. One column for each target when there are several.
        metadata: More about the predictions, as the names of the targets, `row_identity`, which tells
            :func:`nirs4all.predict_calibrated` the rows that nobody named, and `cut_points` when the model cuts its target
            into classes.
        model_name: The name of the final model.
        sample_ids: The names of the rows, when the user gave some.
        y_proba: One column of probabilities for each class, for a classifier that has them.
        class_names: The class of each column of `y_proba`, as written in `y_pred`.
        intervals: The limits of :func:`nirs4all.predict_calibrated`, by coverage.
        raw_values: The numbers that the model gives. For classes named by text, their positions in `class_names`.

    Examples:
        >>> result = nirs4all.predict("model.n4a", X_new)
        >>> result.to_dataframe()

        >>> calibrated = nirs4all.predict_calibrated(calibration, result)
        >>> calibrated.interval_coverages, calibrated.conformal_guarantee_status
        >>> calibrated.interval(0.9).lower
    """

    y_pred: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    model_name: str = ""
    sample_ids: list[str] | None = None
    y_proba: np.ndarray | None = None
    class_names: list[Any] | None = None
    intervals: dict[float, PredictionInterval] = field(default_factory=dict)
    raw_values: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.y_pred = np.asarray(self.y_pred)
        known = self.metadata.get("sample_ids")
        if self.sample_ids is not None or known is not None:
            self.sample_ids = prediction_names({"rows": len(self), "sample_ids": _names(self.sample_ids), "metadata": {"sample_ids": _names(known)}})

    def __len__(self) -> int:
        return len(self.y_pred)

    @property
    def values(self) -> np.ndarray:
        """The same as `y_pred`."""
        return self.y_pred

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of `y_pred`."""
        return tuple(self.y_pred.shape)

    @property
    def is_multioutput(self) -> bool:
        """Whether there are several targets."""
        return self.y_pred.ndim > 1 and self.y_pred.shape[1] > 1

    @property
    def interval_coverages(self) -> tuple[float, ...]:
        """The coverages that have intervals, from the smallest."""
        return tuple(sorted(self.intervals))

    @property
    def conformal_guarantee_status(self) -> dict[str, Any] | None:
        """What the intervals still promise, or None without intervals."""
        return self.metadata.get("conformal_guarantee_status")

    def interval(self, coverage: float) -> PredictionInterval:
        """The intervals at one of the calibrated coverages."""
        if coverage not in self.intervals:
            raise KeyError(f"There is no interval at the coverage {coverage}. The coverages are: {', '.join(map(str, self.interval_coverages)) or 'none'}")
        return self.intervals[coverage]

    def scoring_targets(self, raw_targets: Any, validity_mask: Any = None) -> dict[str, Any] | None:
        """The classes of new measured values, for a score of `y_pred`, when a step of the model cuts its target.

        The points of the cut are those of the training.

        Args:
            raw_targets: The measured values of the predicted rows, in their order.
            validity_mask: False for the values to leave out, as a missing or a masked one is.

        Returns:
            `values`, the class numbers, with NaN for a value left out, `validity_mask` and `task_type`. None when no
            step cuts the target: the measured values compare with `y_pred` as they are.
        """
        points = self.metadata.get("cut_points")
        if points is None:
            return None
        return _scoring_targets.scoring_targets(raw_targets, points, validity_mask, self.y_pred)

    def to_numpy(self) -> np.ndarray:
        """The same as `y_pred`."""
        return self.y_pred

    def to_list(self) -> list[Any]:
        """The values in one list, row after row."""
        return list(self.y_pred.ravel().tolist())

    def flatten(self) -> np.ndarray:
        """The values in one dimension, row after row."""
        return self.y_pred.ravel()

    def to_dataframe(self) -> pd.DataFrame:
        """One row for each sample: its name, its predictions and the limits of its intervals."""
        columns: dict[str, Any] = {} if self.sample_ids is None else {"sample_id": self.sample_ids}

        def add(name: str, values: np.ndarray) -> None:
            if np.shape(values) != self.shape:
                raise ValueError(f"{name} has the shape {np.shape(values)}, and the predictions have the shape {self.shape}")
            if self.is_multioutput:
                columns.update({f"{name}_{column}": values[:, column] for column in range(values.shape[1])})
            else:
                columns[name] = values.ravel()

        add("y_pred", self.y_pred)
        for coverage in self.interval_coverages:
            add(f"interval_{coverage}_lower", self.intervals[coverage].lower)
            add(f"interval_{coverage}_upper", self.intervals[coverage].upper)
        return pd.DataFrame(columns)

    def __repr__(self) -> str:
        intervals = f", coverages={self.interval_coverages}" if self.intervals else ""
        if self.intervals and (promised := self.conformal_guarantee_status):
            intervals += f", guarantee={promised['status']!r}"
        return f"PredictResult(shape={self.shape}, model={self.model_name!r}{intervals})"


def row_names(given: Any, rows: int) -> list[str]:
    """The names of the rows, which are nonempty texts, one for each row."""
    return prediction_names({"sample_ids": _names(given), "rows": rows})


def _names(given: Any) -> list[str] | None:
    if isinstance(given, (str, bytes, set, frozenset, dict)):
        raise ValueError("sample_ids must be a list with one name for each row")
    return None if given is None else [str(name) for name in given]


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
