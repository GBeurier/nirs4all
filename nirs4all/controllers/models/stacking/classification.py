"""Probability features of a classification stack.

``FittedPredictor`` objects in archives written by release 1.6.1 name the classes
of this module, so their module path must not change.
"""

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset


def validate_scalar_prediction_targets(dataset: 'SpectroDataset') -> None:
    """Refuse unsupported multi-target joins before changing data or context.

    Legacy prediction stacking allocates one scalar feature per regression
    model. Classification probability columns represent classes, not targets.
    """
    if not dataset.is_classification:
        targets = np.asarray(dataset.y(None))
        if targets.ndim > 1 and targets.shape[1] > 1:
            raise NotImplementedError(
                "Legacy prediction stacking and prediction merges support only one target per sample. "
                "Multi-target predictions cannot be flattened or truncated; select a target explicitly."
            )

class StackingTaskType(Enum):
    """Task type for stacking.

    Attributes:
        REGRESSION: Regression task using y_pred as features.
        BINARY_CLASSIFICATION: Binary classification (2 classes).
        MULTICLASS_CLASSIFICATION: Multi-class classification (>2 classes).
        UNKNOWN: Could not determine task type.
    """

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    UNKNOWN = "unknown"

    @property
    def is_classification(self) -> bool:
        """Check if this is a classification task type."""
        return self in (
            StackingTaskType.BINARY_CLASSIFICATION,
            StackingTaskType.MULTICLASS_CLASSIFICATION
        )

    @property
    def n_classes(self) -> int | None:
        """Return expected number of classes or None for regression."""
        if self == StackingTaskType.BINARY_CLASSIFICATION:
            return 2
        elif self == StackingTaskType.MULTICLASS_CLASSIFICATION:
            return None  # Variable
        return None

@dataclass
class ClassificationInfo:
    """Information about classification task detected from predictions.

    Attributes:
        task_type: Detected task type (regression/binary/multiclass).
        n_classes: Number of classes if classification, else None.
        class_labels: Optional class labels if available.
        has_probabilities: Whether y_proba is available in predictions.
        proba_shape: Shape of probability arrays if available.
    """

    task_type: StackingTaskType
    n_classes: int | None = None
    class_labels: list[Any] | None = None
    has_probabilities: bool = False
    proba_shape: tuple[int, ...] | None = None

    @property
    def is_classification(self) -> bool:
        """Check if this is a classification task."""
        return self.task_type.is_classification

    @property
    def is_binary(self) -> bool:
        """Check if this is binary classification."""
        return self.task_type == StackingTaskType.BINARY_CLASSIFICATION

    @property
    def is_multiclass(self) -> bool:
        """Check if this is multiclass classification."""
        return self.task_type == StackingTaskType.MULTICLASS_CLASSIFICATION

    def get_n_features_per_model(self, use_proba: bool = False) -> int:
        """Get number of features per source model.

        Args:
            use_proba: Whether probability features are requested.

        Returns:
            Number of feature columns per source model.
            - Regression: 1 (y_pred)
            - Binary + use_proba: 1 (positive class probability)
            - Multiclass + use_proba: n_classes (all class probabilities)
            - Classification without use_proba: 1 (y_pred)
        """
        if not use_proba or not self.is_classification:
            return 1

        if self.is_binary:
            return 1  # Only positive class probability

        if self.is_multiclass and self.n_classes:
            return self.n_classes

        return 1  # Fallback

class ClassificationFeatureExtractor:
    """Extracts classification features from predictions.

    Handles extraction of probability features for binary and multiclass
    classification, with proper handling of different array shapes.
    """

    def __init__(
        self,
        classification_info: ClassificationInfo,
        use_proba: bool = False
    ):
        """Initialize extractor.

        Args:
            classification_info: Classification metadata.
            use_proba: Whether to extract probability features.
        """
        self.classification_info = classification_info
        self.use_proba = use_proba

    def extract_features(
        self,
        pred: dict[str, Any],
        n_samples: int
    ) -> np.ndarray:
        """Extract features from a single prediction entry.

        Args:
            pred: Prediction dictionary with y_pred and optionally y_proba.
            n_samples: Expected number of samples.

        Returns:
            Feature array of shape (n_samples,) or (n_samples, n_features).
        """
        if self.use_proba and self.classification_info.is_classification:
            return self._extract_proba_features(pred, n_samples)
        else:
            return self._extract_pred_features(pred, n_samples)

    def _extract_pred_features(
        self,
        pred: dict[str, Any],
        n_samples: int
    ) -> np.ndarray:
        """Extract y_pred as features.

        Args:
            pred: Prediction dictionary.
            n_samples: Expected number of samples.

        Returns:
            1D array of predictions.
        """
        y_pred = pred.get('y_pred', [])
        y_pred = np.asarray(y_pred)
        if y_pred.ndim > 2 or (y_pred.ndim == 2 and y_pred.shape[1] != 1):
            raise NotImplementedError(
                "Legacy stacking requires scalar y_pred per sample; multi-target predictions cannot be flattened. "
                "Use y_proba for classification probability features."
            )
        y_pred = y_pred.flatten()

        if len(y_pred) != n_samples:
            # Pad or truncate
            result = np.full(n_samples, np.nan)
            result[:min(len(y_pred), n_samples)] = y_pred[:n_samples]
            return result

        return y_pred

    def _extract_proba_features(
        self,
        pred: dict[str, Any],
        n_samples: int
    ) -> np.ndarray:
        """Extract probability features.

        For binary classification: returns positive class probability (1 column).
        For multiclass: returns all class probabilities (n_classes columns).

        Args:
            pred: Prediction dictionary.
            n_samples: Expected number of samples.

        Returns:
            Array of shape (n_samples,) for binary or (n_samples, n_classes) for multiclass.
        """
        y_proba = pred.get('y_proba')

        # Fallback to y_pred if no probabilities
        if y_proba is None or (hasattr(y_proba, 'size') and y_proba.size == 0):
            warnings.warn(
                f"use_proba=True but no y_proba available for model "
                f"{pred.get('model_name', 'unknown')}. Falling back to y_pred.", stacklevel=2
            )
            return self._extract_pred_features(pred, n_samples)

        y_proba = np.asarray(y_proba)

        if self.classification_info.is_binary:
            return self._extract_binary_proba(y_proba, n_samples)
        else:
            return self._extract_multiclass_proba(y_proba, n_samples)

    def _extract_binary_proba(
        self,
        y_proba: np.ndarray,
        n_samples: int
    ) -> np.ndarray:
        """Extract binary classification probability.

        Returns probability of the positive class (class 1).

        Args:
            y_proba: Probability array.
            n_samples: Expected number of samples.

        Returns:
            1D array of positive class probabilities.
        """
        if y_proba.ndim == 1:
            # Already 1D - assume it's positive class probability
            proba_1d = y_proba
        elif y_proba.ndim == 2:
            if y_proba.shape[1] == 2:
                # Standard (n_samples, 2) shape - take positive class
                proba_1d = y_proba[:, 1]
            elif y_proba.shape[1] == 1:
                # Single column - treat as positive class
                proba_1d = y_proba[:, 0]
            else:
                # More than 2 classes - should be multiclass, take positive
                warnings.warn(
                    f"Expected binary probabilities but got shape {y_proba.shape}. "
                    f"Using column 1 as positive class.", stacklevel=2
                )
                proba_1d = y_proba[:, 1] if y_proba.shape[1] > 1 else y_proba[:, 0]
        else:
            raise ValueError(f"Unexpected y_proba shape: {y_proba.shape}")

        # Handle size mismatch
        if len(proba_1d) != n_samples:
            result = np.full(n_samples, np.nan)
            result[:min(len(proba_1d), n_samples)] = proba_1d[:n_samples]
            return result

        return proba_1d

    def _extract_multiclass_proba(
        self,
        y_proba: np.ndarray,
        n_samples: int
    ) -> np.ndarray:
        """Extract multiclass classification probabilities.

        Returns all class probabilities as separate features.

        Args:
            y_proba: Probability array.
            n_samples: Expected number of samples.

        Returns:
            2D array of shape (n_samples, n_classes).
        """
        if y_proba.ndim == 1:
            # Convert 1D to 2D for consistency
            # Assume binary if 1D
            proba_2d = np.column_stack([1 - y_proba, y_proba])
        elif y_proba.ndim == 2:
            proba_2d = y_proba
        else:
            raise ValueError(f"Unexpected y_proba shape: {y_proba.shape}")

        # Handle size mismatch
        if proba_2d.shape[0] != n_samples:
            n_classes = proba_2d.shape[1]
            result = np.full((n_samples, n_classes), np.nan)
            n_copy = min(proba_2d.shape[0], n_samples)
            result[:n_copy, :] = proba_2d[:n_copy, :]
            return result

        return proba_2d

    def get_n_features(self) -> int:
        """Get number of features that will be extracted per model.

        Returns:
            Number of feature columns per source model.
        """
        return self.classification_info.get_n_features_per_model(self.use_proba)
