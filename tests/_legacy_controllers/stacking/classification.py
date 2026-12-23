"""Task type detection and feature names of the former stacking, for tests only."""

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from nirs4all.controllers.models.stacking.classification import (
    ClassificationFeatureExtractor,
    ClassificationInfo,
    StackingTaskType,
    validate_scalar_prediction_targets,
)

if TYPE_CHECKING:
    from nirs4all.data.predictions import Predictions
    from nirs4all.pipeline.config.context import ExecutionContext


class TaskTypeDetector:
    """Detects task type from prediction metadata.

    Uses prediction store metadata and y_proba presence to determine
    whether the stacking involves regression or classification.
    """

    def __init__(self, prediction_store: 'Predictions'):
        """Initialize detector.

        Args:
            prediction_store: Predictions storage with metadata.
        """
        self.prediction_store = prediction_store

    def detect(
        self,
        source_model_names: list[str],
        context: 'ExecutionContext'
    ) -> ClassificationInfo:
        """Detect task type from source model predictions.

        Examines predictions from source models to determine task type
        and gather classification metadata.

        Args:
            source_model_names: List of source model names to examine.
            context: Execution context with branch info.

        Returns:
            ClassificationInfo with detected task type and metadata.
        """
        from nirs4all.pipeline.config.context import ExecutionPhase

        branch_id = getattr(context.selector, 'branch_id', None)
        current_step = context.state.step_number
        runtime = context.custom.get("_runtime_context")
        partition = "train" if runtime is not None and runtime.phase == ExecutionPhase.REFIT else "val"

        # Check each source model for task type info
        task_types_found = []
        n_classes_found = []
        has_proba = False
        proba_shape = None

        for model_name in source_model_names:
            info = self._get_model_task_info(
                model_name, branch_id, current_step, partition=partition
            )
            if info:
                task_types_found.append(info['task_type'])
                if info.get('n_classes'):
                    n_classes_found.append(info['n_classes'])
                if info.get('has_proba'):
                    has_proba = True
                    if info.get('proba_shape'):
                        proba_shape = info['proba_shape']

        # Determine overall task type
        task_type = self._resolve_task_type(task_types_found)

        # Determine number of classes
        n_classes = None
        if n_classes_found:
            n_classes = max(n_classes_found)  # Use max to handle any inconsistency

        return ClassificationInfo(
            task_type=task_type,
            n_classes=n_classes,
            class_labels=None,  # Could be extracted from metadata if available
            has_probabilities=has_proba,
            proba_shape=proba_shape
        )

    def _get_model_task_info(
        self,
        model_name: str,
        branch_id: int | None,
        max_step: int,
        partition: str = "val",
    ) -> dict[str, Any] | None:
        """Get task type info for a single model.

        Args:
            model_name: Name of the source model.
            branch_id: Branch ID filter.
            max_step: Maximum step index (exclusive).

        Returns:
            Dictionary with task_type, n_classes, has_proba, proba_shape
            or None if no predictions found.
        """
        predictions = self.prediction_store.filter_predictions(
            model_name=model_name, partition=partition, load_arrays=True,
            branch_id=branch_id if branch_id is not None else None,
        )

        # Filter by step
        predictions = [p for p in predictions if p.get('step_idx', 0) < max_step]

        # Filter out averaged predictions
        predictions = [
            p for p in predictions
            if str(p.get('fold_id', '')) not in {'avg', 'w_avg'}
        ]

        if not predictions:
            return None

        # Take first prediction for task type info
        pred = predictions[0]

        task_type_str = pred.get('task_type', 'regression')
        task_type = self._string_to_task_type(task_type_str)

        # Check for probabilities
        y_proba = pred.get('y_proba')
        has_proba = y_proba is not None and (
            hasattr(y_proba, 'size') and y_proba.size > 0
        )

        proba_shape = None
        n_classes = None

        if has_proba:
            y_proba = np.asarray(y_proba)
            proba_shape = y_proba.shape
            if y_proba.ndim == 2:
                n_classes = y_proba.shape[1]
            elif y_proba.ndim == 1:
                n_classes = 2  # Binary with single probability column
        elif task_type.is_classification:
            # Try to infer n_classes from y_true/y_pred
            y_true = pred.get('y_true')
            if y_true is not None:
                y_true = np.asarray(y_true)
                n_classes = len(np.unique(y_true))

        return {
            'task_type': task_type,
            'n_classes': n_classes,
            'has_proba': has_proba,
            'proba_shape': proba_shape
        }

    def _string_to_task_type(self, task_type_str: str) -> StackingTaskType:
        """Convert task type string to StackingTaskType enum.

        Args:
            task_type_str: Task type string from predictions.

        Returns:
            StackingTaskType enum value.
        """
        task_type_str = task_type_str.lower()

        if 'binary' in task_type_str:
            return StackingTaskType.BINARY_CLASSIFICATION
        elif 'multiclass' in task_type_str or 'classification' in task_type_str:
            # Need to check more carefully
            if 'binary' not in task_type_str:
                return StackingTaskType.MULTICLASS_CLASSIFICATION
            return StackingTaskType.BINARY_CLASSIFICATION
        elif 'regression' in task_type_str:
            return StackingTaskType.REGRESSION

        return StackingTaskType.UNKNOWN

    def _resolve_task_type(
        self,
        task_types: list[StackingTaskType]
    ) -> StackingTaskType:
        """Resolve conflicting task types from multiple models.

        Args:
            task_types: List of task types from different models.

        Returns:
            Resolved task type.

        Note:
            All source models should have the same task type.
            If mixed, we warn and use the most common.
        """
        if not task_types:
            return StackingTaskType.UNKNOWN

        # Filter out unknown
        known_types = [t for t in task_types if t != StackingTaskType.UNKNOWN]

        if not known_types:
            return StackingTaskType.UNKNOWN

        # Check for consistency
        unique_types = set(known_types)

        if len(unique_types) == 1:
            return known_types[0]

        # Mixed types - warn and use most common
        from collections import Counter
        counter = Counter(known_types)
        most_common = counter.most_common(1)[0][0]

        warnings.warn(
            f"Mixed task types detected in source models: {unique_types}. "
            f"Using most common: {most_common.value}. "
            f"All source models should have the same task type for proper stacking.", stacklevel=2
        )

        return most_common

class FeatureNameGenerator:
    """Generates meaningful feature names for meta-model.

    Creates descriptive feature names that include model name and,
    for classification with probabilities, class information.
    """

    def __init__(
        self,
        classification_info: ClassificationInfo,
        use_proba: bool = False,
        pattern: str = "{model_name}_pred"
    ):
        """Initialize generator.

        Args:
            classification_info: Classification metadata.
            use_proba: Whether probability features are used.
            pattern: Base pattern for feature names.
        """
        self.classification_info = classification_info
        self.use_proba = use_proba
        self.pattern = pattern

    def generate_names(
        self,
        source_model_names: list[str]
    ) -> list[str]:
        """Generate feature names for all source models.

        Args:
            source_model_names: List of source model names.

        Returns:
            List of feature column names.
        """
        names = []

        for model_name in source_model_names:
            model_names = self._generate_model_names(model_name)
            names.extend(model_names)

        return names

    def _generate_model_names(self, model_name: str) -> list[str]:
        """Generate feature names for a single source model.

        Args:
            model_name: Source model name.

        Returns:
            List of feature names (1 for regression, may be more for classification).
        """
        if not self.use_proba or not self.classification_info.is_classification:
            # Single prediction feature
            return [self._format_name(model_name, suffix="_pred")]

        if self.classification_info.is_binary:
            # Single probability feature (positive class)
            return [self._format_name(model_name, suffix="_proba_1")]

        # Multiclass - one feature per class
        n_classes = self.classification_info.n_classes or 2
        names = []
        for class_idx in range(n_classes):
            names.append(
                self._format_name(model_name, suffix=f"_proba_{class_idx}")
            )
        return names

    def _format_name(self, model_name: str, suffix: str = "") -> str:
        """Format a single feature name.

        Args:
            model_name: Source model name.
            suffix: Suffix to append (only used with default pattern).

        Returns:
            Formatted feature name.
        """
        # Use simple format if pattern is default
        default_pattern = "{model_name}_pred"
        if self.pattern == default_pattern:
            return f"{model_name}{suffix}"

        # Custom pattern: use pattern as-is, only add class suffix for multiclass
        try:
            base = self.pattern.format(model_name=model_name)
            # Only append class suffix for multiclass proba (e.g., _proba_0, _proba_1)
            if suffix.startswith("_proba_") and suffix != "_proba_1":
                return f"{base}{suffix}"
            return base
        except KeyError:
            return f"{model_name}{suffix}"

    def get_feature_importance_mapping(
        self,
        source_model_names: list[str]
    ) -> dict[str, list[str]]:
        """Get mapping from source models to their feature names.

        Useful for feature importance analysis.

        Args:
            source_model_names: List of source model names.

        Returns:
            Dictionary mapping model name to list of feature names.
        """
        mapping = {}

        for model_name in source_model_names:
            feature_names = self._generate_model_names(model_name)
            mapping[model_name] = feature_names

        return mapping

@dataclass
class MetaFeatureInfo:
    """Information about generated meta-features.

    Used for tracking feature importance and providing interpretable results.

    Attributes:
        feature_names: List of all feature column names.
        source_models: List of source model names.
        feature_to_model: Mapping from feature name to source model.
        classification_info: Classification metadata.
        n_features_per_model: Number of features from each model.
    """

    feature_names: list[str]
    source_models: list[str]
    feature_to_model: dict[str, str]
    classification_info: ClassificationInfo
    n_features_per_model: dict[str, int] = field(default_factory=dict)

    def get_model_for_feature(self, feature_name: str) -> str | None:
        """Get source model name for a feature.

        Args:
            feature_name: Feature column name.

        Returns:
            Source model name or None if not found.
        """
        return self.feature_to_model.get(feature_name)

    def aggregate_importance_by_model(
        self,
        feature_importances: dict[str, float]
    ) -> dict[str, float]:
        """Aggregate feature importances by source model.

        Sums importance scores for all features from the same source model.

        Args:
            feature_importances: Mapping from feature name to importance score.

        Returns:
            Mapping from model name to aggregated importance.
        """
        model_importance = dict.fromkeys(self.source_models, 0.0)

        for feature_name, importance in feature_importances.items():
            model_name = self.get_model_for_feature(feature_name)
            if model_name is not None:
                model_importance[model_name] += importance

        return model_importance

def build_meta_feature_info(
    source_model_names: list[str],
    classification_info: ClassificationInfo,
    use_proba: bool = False,
    name_pattern: str = "{model_name}_pred"
) -> MetaFeatureInfo:
    """Build MetaFeatureInfo from source models and classification info.

    Args:
        source_model_names: List of source model names.
        classification_info: Classification metadata.
        use_proba: Whether probability features are used.
        name_pattern: Pattern for feature names.

    Returns:
        MetaFeatureInfo with all mappings populated.
    """
    generator = FeatureNameGenerator(
        classification_info=classification_info,
        use_proba=use_proba,
        pattern=name_pattern
    )

    feature_names = generator.generate_names(source_model_names)
    feature_to_model_mapping = generator.get_feature_importance_mapping(source_model_names)

    # Invert to get feature->model mapping
    feature_to_model = {}
    n_features_per_model = {}

    for model_name, features in feature_to_model_mapping.items():
        n_features_per_model[model_name] = len(features)
        for feature in features:
            feature_to_model[feature] = model_name

    return MetaFeatureInfo(
        feature_names=feature_names,
        source_models=source_model_names,
        feature_to_model=feature_to_model,
        classification_info=classification_info,
        n_features_per_model=n_features_per_model
    )


__all__ = [
    "ClassificationFeatureExtractor",
    "ClassificationInfo",
    "FeatureNameGenerator",
    "MetaFeatureInfo",
    "StackingTaskType",
    "TaskTypeDetector",
    "build_meta_feature_info",
    "validate_scalar_prediction_targets",
]
