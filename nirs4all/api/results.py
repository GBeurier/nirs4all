"""What `nirs4all.predict` and `nirs4all.explain` return. The result of a run is the `RunResult` of Core."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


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
        metadata: More about the predictions, as the names of the targets, and `cut_points` when the model cuts its
            target into classes.
        model_name: The name of the final model.
        sample_ids: The names of the rows, when the user gave some.
        y_proba: One column of probabilities for each class, for a classifier that has them.
        class_names: The class of each column of `y_proba`, as written in `y_pred`.
        intervals: The limits of :func:`nirs4all.predict_calibrated`, by coverage.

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

    def __post_init__(self) -> None:
        self.y_pred = np.asarray(self.y_pred)
        if self.sample_ids is not None:
            self.sample_ids = row_names(self.sample_ids, len(self))
        if (known := self.metadata.get("sample_ids")) is not None:
            known = row_names(known, len(self))
            if self.sample_ids not in (None, known):
                raise ValueError("sample_ids and metadata['sample_ids'] give other names to the same rows")
            self.sample_ids = known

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
            validity_mask: False for the values to leave out, as a missing one is.

        Returns:
            `values`, the class numbers, with NaN for a value left out, `validity_mask` and `task_type`. None when no
            step cuts the target: the measured values compare with `y_pred` as they are.
        """
        points = self.metadata.get("cut_points")
        if points is None:
            return None
        raw = np.asarray(raw_targets, dtype=float)
        if raw.size != self.y_pred.size or len(raw) != len(self):
            raise ValueError(f"the measured values have the shape {raw.shape}, and the predictions {self.shape}")
        mask = np.isfinite(raw)
        if validity_mask is not None:
            if np.shape(validity_mask) != raw.shape:
                raise ValueError(f"validity_mask has the shape {np.shape(validity_mask)}, and the measured values {raw.shape}")
            mask &= np.asarray(validity_mask, dtype=bool)
        columns = raw.reshape(len(raw), -1)
        cuts = points if len(points) == columns.shape[1] else points * columns.shape[1]
        classes = np.column_stack([np.digitize(column, cut) for column, cut in zip(columns.T, cuts, strict=True)]).reshape(raw.shape)
        several = max(map(len, points)) > 1
        return {"values": np.where(mask, classes, np.nan), "validity_mask": mask, "task_type": "multiclass_classification" if several else "binary_classification"}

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
    if isinstance(given, (str, bytes, set, frozenset, dict)):
        raise ValueError("sample_ids must be a list with one name for each row")
    names = [str(name) for name in given]
    if len(names) != rows:
        raise ValueError(f"sample_ids has {len(names)} names for {rows} rows")
    if any(not name.strip() for name in names):
        raise ValueError("sample_ids has an empty name")
    return names


@dataclass
class ExplainResult:
    """How much each feature moves the predictions of a model.

    Attributes:
        values: One row for each explained sample, one column for each feature or group of features.
        feature_names: The names of these columns.
        base_value: The mean prediction of the background, from which the values start.
        visualizations: The files of the figures, by name.
        explainer_type: The method.
        model_name: The name of the final model.
        n_samples: The number of explained samples.
        explanation: The complete record `nirs4all.explanation.v1`: rows, axis, groups, output, engine and settings.

    Example:
        >>> result = nirs4all.explain(model, X_test)
        >>> result.top_features[:5]
    """

    values: np.ndarray
    feature_names: list[str]
    base_value: float | np.ndarray
    explanation: dict[str, Any]
    explainer_type: str = "auto"
    model_name: str = ""
    n_samples: int = 0
    visualizations: dict[str, Path] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of `values`."""
        return tuple(self.values.shape)

    @property
    def mean_abs_shap(self) -> np.ndarray:
        """The mean of the absolute values of each feature."""
        return np.asarray(np.abs(self.values).mean(axis=0))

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
        importance = self.mean_abs_shap
        if normalize and importance.sum() > 0:
            importance = importance / importance.sum()
        order = np.argsort(importance)[::-1][:top_n]
        return {self.feature_names[at]: float(importance[at]) for at in order}

    def get_sample_explanation(self, idx: int) -> dict[str, float]:
        """The value of each feature for one sample."""
        if idx >= len(self.values):
            raise IndexError(f"There is no sample {idx}: {len(self.values)} samples are explained")
        return dict(zip(self.feature_names, map(float, self.values[idx]), strict=True))

    def to_explanation_v1(self) -> dict[str, Any]:
        """A copy of the record `nirs4all.explanation.v1`, which JSON can write."""
        return copy.deepcopy(self.explanation)

    def to_dataframe(self) -> pd.DataFrame:
        """The values, with one column for each feature."""
        return pd.DataFrame(self.values, columns=self.feature_names)

    def __repr__(self) -> str:
        return f"ExplainResult(shape={self.shape}, explainer={self.explainer_type!r})"

    def __str__(self) -> str:
        shown: Sequence[str] = self.top_features[:5]
        return f"{self.model_name or 'Model'}: {self.n_samples} samples explained by {self.explainer_type}. Most important features: {', '.join(shown)}"
