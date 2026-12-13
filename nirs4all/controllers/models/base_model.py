"""
Simplified Base Model Controller - Clean, readable implementation

This is a complete rewrite following the user's pseudo-code specification.
The controller is designed to be simple, clean, and readable with the
logic properly separated into 3 files maximum.

Key features:
- Simple execute() method with clear train/prediction mode logic
- Externalized prediction storage, model utils, and naming logic
- Clean separation between training, finetuning, and prediction
- Framework-specific models (sklearn, tensorflow) handle their own details
"""

import copy
import multiprocessing
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Optional, Union, cast

import numpy as np
from joblib import Parallel, delayed

from nirs4all.controllers.controller import OperatorController
from nirs4all.core import metrics as evaluator
from nirs4all.core.exceptions import NAError
from nirs4all.core.logging import get_logger
from nirs4all.core.task_type import TaskType
from nirs4all.data.ensemble_utils import EnsembleUtils
from nirs4all.data.fit_influence import FitInfluencePolicy, FitInfluenceResolution, resolve_fit_influence
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.config.context import ExecutionContext, ExecutionPhase
from nirs4all.pipeline.storage.artifacts.artifact_persistence import ArtifactMeta

from ...optimization.optuna import FinetuneResult, OptunaManager
from .utilities import ModelControllerUtils as ModelUtils

logger = get_logger(__name__)
import contextlib

from nirs4all.pipeline.storage.artifacts.types import ArtifactType

from .components import IndexNormalizer, ModelIdentifierGenerator, PartitionScores, PredictionDataAssembler, PredictionTransformer, ScoreCalculator
from .pipeline_cv import is_aom_estimator, make_pipeline_fold_splitter, pipeline_cv_policy_enabled, pipeline_cv_policy_required

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.data.types import Layout
    from nirs4all.pipeline.config.context import RuntimeContext
    from nirs4all.pipeline.runner import PipelineRunner
    from nirs4all.pipeline.steps.parser import ParsedStep


def _methods_fit_requirements(operator: Any) -> dict[str, str]:
    """Read the public role contract, including generic selector envelopes."""
    from nirs4all.pipeline.config.component_serialization import _selector_role

    requirements = getattr(operator, "fit_input_requirements", None)
    if callable(requirements):
        return dict(requirements())
    role = _selector_role(operator)
    return dict(role.input_requirements()) if role is not None else {}


def n4m_fit_inputs(
    operator: Any,
    dataset: 'SpectroDataset',
    fit_ids: Sequence[int] | np.ndarray,
    context: ExecutionContext,
) -> dict[str, Any]:
    """Resolve Methods fit inputs in the order of the stored sample IDs in X.

    The controllers pass step-level `fit_inputs` and the current source,
    processing, or fit-influence weights through the local execution context.
    """
    from nirs4all.pipeline.config.component_serialization import _n4m_role_method_id

    requirements = _methods_fit_requirements(operator)
    declared = context.custom.get("fit_inputs", {})
    if not isinstance(declared, Mapping):
        raise ValueError("Methods fit_inputs must be a mapping")
    source = context.custom.get("_current_source_idx")
    processing = context.custom.get("_methods_processing")
    selected_sources = range(dataset.n_sources) if source is None else (source,)
    ids = [int(sample) for sample in fit_ids]
    method = type(operator).__name__

    aom = (_n4m_role_method_id(operator) or "").startswith("aom_pop.")
    policy = context.custom.get("use_pipeline_folds_for_aom", "auto")
    if declared.get("fold_ids") == "pipeline" or (aom and pipeline_cv_policy_required(policy)):
        if requirements.get("fold_ids", "none") == "none":
            raise ValueError(f"{method} cannot accept the requested pipeline fold_ids")
        requirements = {**requirements, "fold_ids": "required"}
    result: dict[str, Any] = {}
    for name, need in requirements.items():
        if need == "none" or name in {"y", "labels"}:
            continue
        value: Any = None
        if name == "axis":
            axes = []
            for idx in selected_sources:
                try:
                    headers = dataset.float_headers(idx)
                except ValueError:
                    break
                if headers.size == 0 or not np.isfinite(headers).all():
                    break
                repeats = len(dataset.features_processings(idx)) if processing is None else 1
                axes.append(np.repeat(headers, repeats) if context.selector.layout == "2d_interleaved" else np.tile(headers, repeats))
            if axes and len(axes) == len(selected_sources):
                value = np.concatenate(axes)
        elif name == "blocks":
            layout = context.selector.layout
            if source is None and dataset.n_sources > 1 and (layout == "3d_transpose" or (layout == "3d" and len(dataset.features_processings(0)) > 1)):
                raise ValueError(f"{method} blocks require a source-contiguous layout")
            widths = dataset.num_features
            value = declared.get("blocks")
            if value is None and source is None and isinstance(widths, list):
                value = [width * len(dataset.features_processings(idx)) for idx, width in enumerate(widths)]
        elif name in {"groups", "external_parameter", "feature_groups"}:
            value = declared.get(name)
            if isinstance(value, str):
                if value not in dataset.metadata_columns:
                    raise ValueError(f"{method} fit input {name!r} refers to missing metadata column {value!r}")
                origins = dataset._indexer.get_origins_for_samples(ids)
                value = dataset._metadata.get_column(value, np.asarray(origins, dtype=int))
                if name == "feature_groups":
                    if not len(value) or np.ndim(value[0]) != 1 or any(not np.array_equal(row, value[0]) for row in value):
                        raise ValueError(f"{method} needs the same per-feature group IDs on each fit row")
                    value = value[0]
            elif name == "groups" and value is None:
                group_origins = np.asarray(dataset._indexer.get_origins_for_samples(ids), dtype=int).tolist()
                selector = {"sample": group_origins}
                indexed_groups = dict(zip(
                    dataset.index_column("sample", selector), dataset.index_column("group", selector), strict=True,
                ))
                value = [indexed_groups.get(origin) for origin in group_origins]
                if any(group is None for group in value):
                    value = None
            if name in {"groups", "external_parameter"} and value is not None and np.shape(value) != (len(ids),):
                raise ValueError(f"{method} fit input {name!r} needs one value per fit row")
            if name == "groups" and value is not None:
                labels = {group: code for code, group in enumerate(dict.fromkeys(value))}
                value = np.asarray([labels[group] for group in value], dtype=np.int32)
        elif name == "fold_ids":
            if aom and not pipeline_cv_policy_enabled(policy):
                if need == "required":
                    raise ValueError(f"{method} requires fold_ids but pipeline folds are disabled")
                continue
            if not aom and need == "optional":
                continue
            folds = getattr(dataset, "_nirs4all_aom_pipeline_folds", None) or dataset.folds
            fold_origins = np.asarray(dataset._indexer.get_origins_for_samples(ids), dtype=int)
            if aom:
                # A child or resampled row belongs to its parent's validation fold.
                parents, inverse = np.unique(fold_origins, return_inverse=True)
                splitter = make_pipeline_fold_splitter(folds, n_samples=len(parents), train_indices=parents.tolist())
                if splitter is not None:
                    value = splitter.fold_ids[inverse]
            else:
                by_row: dict[int, int] = {}
                active = set(fold_origins)
                for fold, (_, validation) in enumerate(folds):
                    for sample in active.intersection(validation):
                        by_row[sample] = fold if sample not in by_row else -1
                assignment = [by_row.get(origin, -1) for origin in fold_origins]
                if len(set(assignment)) >= 2 and -1 not in assignment:
                    value = np.asarray(assignment, dtype=np.int32)
        elif name == "sample_weight":
            value = context.custom.get("_methods_sample_weight")
        elif name == "X_target":
            target_partition = declared.get("target_partition")
            target_source = declared.get("target_source")
            if target_partition is not None:
                if target_partition in {"train", "test", "all", "val", "validation"}:
                    raise ValueError(f"{method} needs a separate target reference partition")
                target_ids = dataset._indexer.x_indices({"partition": target_partition}, include_augmented=False).tolist()
                if set(target_ids).intersection(dataset._indexer.get_origins_for_samples(ids)):
                    raise ValueError(f"{method} target reference partition overlaps the fit rows")
            else:
                target_ids = ids
                if target_source is None and dataset.n_sources == 2:
                    target_source = 1 - (source or 0)
                if target_source is not None and target_source == (source or 0):
                    raise ValueError(f"{method} needs a different source for paired X_target")
            if target_source is not None and (type(target_source) is not int or not 0 <= target_source < dataset.n_sources):
                raise ValueError(f"{method} target_source must identify an available source")
            if target_ids and (target_partition is not None or target_source is not None):
                chosen_source = target_source if target_source is not None else source
                layout = "3d" if processing is not None else context.selector.layout
                value = dataset.x_rows(target_ids, layout=cast('Layout', layout), concat_source=chosen_source is None)
                if isinstance(value, list):
                    value = value[chosen_source or 0]
                if processing is not None:
                    value = value[:, processing, :]
                elif value.ndim > 2:
                    value = value.reshape(len(value), -1)
        else:
            value = declared.get(name)
        if value is not None:
            result[name] = value
        elif need == "required":
            raise ValueError(f"{method} requires Methods fit input {name!r}, but it is unavailable for the fit rows")
    return result


class BaseModelController(OperatorController, ABC):
    """Abstract base controller for machine learning model training and prediction.

    This controller provides a unified interface for training, finetuning, and predicting
    with machine learning models across different frameworks (scikit-learn, TensorFlow, PyTorch).
    It implements cross-validation, fold averaging, hyperparameter optimization, and
    comprehensive prediction tracking.

    The controller delegates framework-specific operations to subclasses while handling:
        - Cross-validation fold management
        - Model identification and naming
        - Prediction storage and tracking
        - Score calculation and aggregation
        - Fold-averaged predictions (simple and weighted)

    Attributes:
        optuna_manager (OptunaManager): Manager for hyperparameter optimization.
        identifier_generator (ModelIdentifierGenerator): Component for model naming.
        prediction_transformer (PredictionTransformer): Component for prediction scaling.
        prediction_assembler (PredictionDataAssembler): Component for assembling prediction records.
        score_calculator (ScoreCalculator): Component for calculating evaluation scores.
        index_normalizer (IndexNormalizer): Component for normalizing sample indices.
        prediction_store (Predictions): External storage for predictions.
        verbose (int): Verbosity level for logging.
    """

    priority = 15

    def __init__(self):
        super().__init__()
        self.optuna_manager = OptunaManager()

        # Initialize components for modular operations
        self.identifier_generator = ModelIdentifierGenerator()
        self.prediction_transformer = PredictionTransformer()
        self.prediction_assembler = PredictionDataAssembler()
        self.score_calculator = ScoreCalculator()
        self.index_normalizer = IndexNormalizer()

    @classmethod
    def use_multi_source(cls) -> bool:
        return True

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        return True

    # Abstract methods that subclasses must implement for their frameworks
    @abstractmethod
    def _get_model_instance(self, dataset: 'SpectroDataset', model_config: dict[str, Any], force_params: dict[str, Any] | None = None) -> Any:
        """Create model instance from configuration using framework-specific builder.

        Args:
            dataset: SpectroDataset containing training data and metadata.
            model_config: Model configuration dictionary with architecture and parameters.
            force_params: Optional parameters to override config values (used in finetuning).

        Returns:
            Framework-specific model instance ready for training.
        """
        pass

    @abstractmethod
    def _train_model(self, model: Any, X_train: Any, y_train: Any,
                     X_val: Any = None, y_val: Any = None, **kwargs) -> Any:
        """Train the model using framework-specific training logic.

        Args:
            model: Model instance to train.
            X_train: Training features.
            y_train: Training targets.
            X_val: Optional validation features.
            y_val: Optional validation targets.
            **kwargs: Additional framework-specific training parameters.

        Returns:
            Trained model instance.
        """
        pass

    @abstractmethod
    def _predict_model(self, model: Any, X: Any) -> np.ndarray:
        """Generate predictions using framework-specific prediction logic.

        Args:
            model: Trained model instance.
            X: Input features for prediction.

        Returns:
            NumPy array of predictions.
        """
        pass

    def predict_fitted_model(self, model: Any, X: Any) -> np.ndarray:
        """Predict with an already-fitted framework model.

        This public adapter is intended for persistence/replay code that owns a
        fitted model artifact but not a full pipeline execution context. It
        preserves each framework controller's input preparation and output
        normalization.

        Args:
            model: Fitted framework-specific model artifact.
            X: Input features for prediction.

        Returns:
            NumPy array of predictions.
        """
        return np.asarray(self._predict_model(model, X))

    @abstractmethod
    def _prepare_data(self, X: Any, y: Any, context: 'ExecutionContext') -> tuple[Any, Any]:
        """Prepare data in framework-specific format (e.g., tensors, DataFrames).

        Args:
            X: Input features to prepare.
            y: Target values to prepare.
            context: Execution context with preprocessing and partition information.

        Returns:
            Tuple of (prepared_X, prepared_y) in framework-specific format.
        """
        pass

    @abstractmethod
    def _clone_model(self, model: Any) -> Any:
        """Clone model using framework-specific cloning method.

        Each framework has its own best practice for cloning models:
        - sklearn: use sklearn.base.clone()
        - tensorflow/keras: use keras.models.clone_model()
        - pytorch: use copy.deepcopy() or custom cloning

        Args:
            model: Model instance to clone.

        Returns:
            Cloned model instance with same architecture but fresh weights.
        """
        pass

    @abstractmethod
    def _evaluate_model(self, model: Any, X_val: Any, y_val: Any, metric: str | None = None, direction: str = "minimize") -> float:
        """Evaluate model performance for hyperparameter optimization.

        When ``metric`` is provided, uses ``nirs4all.core.metrics.eval()`` to
        compute the named metric.  The Optuna study direction handles
        minimize/maximize, so the raw metric value is returned.

        When ``metric`` is None, falls back to legacy behavior (MSE for
        regression, -balanced_accuracy for classification).

        Args:
            model: Trained model instance to evaluate.
            X_val: Validation features.
            y_val: Validation targets.
            metric: Optional metric name (e.g. 'rmse', 'r2', 'accuracy').
            direction: Optimization direction ('minimize' or 'maximize').

        Returns:
            Metric value (raw when metric is specified, minimize-oriented when not).
        """
        pass

    def _predict_proba_model(self, model: Any, X: Any) -> np.ndarray | None:
        """Get class probabilities for classification models.

        Returns probability distributions for each sample. Used for soft voting
        in fold averaging for classification tasks.

        Args:
            model: Trained model instance.
            X: Input features for prediction.

        Returns:
            NumPy array of shape (n_samples, n_classes) with class probabilities,
            or None if the model doesn't support probability predictions.

        Note:
            Default implementation returns None. Subclasses should override
            this method for classification support.
        """
        return None

    def save_model(self, model: Any, filepath: str) -> None:
        """Optional: Save model in framework-specific format.

        Default implementation delegates to artifact_serialization.persist().
        Subclasses can override to use framework-specific formats:
        - TensorFlow: .h5 or .keras format
        - PyTorch: .ckpt or .pt format
        - sklearn: .joblib format

        Args:
            model: Trained model to save.
            filepath: Path to save (without extension, will be added by implementation).
        """
        from nirs4all.pipeline.storage.artifacts.artifact_persistence import persist
        persist(model, filepath, name="model")

    def load_model(self, filepath: str) -> Any:
        """Optional: Load model from framework-specific format.

        Default implementation delegates to joblib.load().
        Subclasses can override to use framework-specific loading.

        Args:
            filepath: Path to load from.

        Returns:
            Loaded model instance.
        """
        import joblib
        return joblib.load(filepath)

    @staticmethod
    def _get_model_features(dataset: 'SpectroDataset', context: 'ExecutionContext', layout: 'Layout') -> np.ndarray:
        """Read the declared source of a source-local model, or the ordinary joined features."""
        source_index = context.custom.get("_current_source_idx")
        features = dataset.x(context.selector, layout=layout, concat_source=source_index is None)
        if source_index is not None and isinstance(features, list):
            features = features[source_index]
        assert isinstance(features, np.ndarray)
        return features

    def _get_xy_from_materialized_sample_partition(
        self,
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        layout: 'Layout',
        partition_sample_ids: list[int],
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Extract splits when branch-local features have already been materialized.

        Separation-branch preprocessing can rewrite the feature block to contain
        only the branch rows while targets and folds remain addressed by the
        original global sample IDs. In that state, features must be sliced by
        local positions and targets by global sample IDs.
        """
        branch_sample_ids = [int(sid) for sid in partition_sample_ids]
        id_to_local_pos = {sid: pos for pos, sid in enumerate(branch_sample_ids)}

        train_context = context.with_partition('train')
        test_context = context.with_partition('test')

        train_sample_ids = dataset._indexer.x_indices(  # noqa: SLF001
            train_context.selector, include_augmented=True, include_excluded=False
        )
        test_sample_ids = dataset._indexer.x_indices(  # noqa: SLF001
            test_context.selector, include_augmented=True, include_excluded=False
        )

        train_positions = [id_to_local_pos[int(sid)] for sid in train_sample_ids if int(sid) in id_to_local_pos]
        test_positions = [id_to_local_pos[int(sid)] for sid in test_sample_ids if int(sid) in id_to_local_pos]

        feature_context = context.with_partition(None)
        feature_context.selector["sample"] = list(range(len(branch_sample_ids)))
        X_all_raw = self._get_model_features(dataset, feature_context, layout)
        assert isinstance(X_all_raw, np.ndarray)
        X_all = X_all_raw
        X_train = X_all[train_positions]
        X_test = X_all[test_positions]

        target_context = context.with_partition(None)
        target_context.selector["sample"] = branch_sample_ids
        target_context.selector['y'] = target_context.state.y_processing
        y_all = dataset.y(target_context.selector)
        y_train = y_all[train_positions]
        y_test = y_all[test_positions]

        if dataset.task_type and dataset.task_type.is_classification:
            y_train_unscaled = y_train
            y_test_unscaled = y_test
        else:
            target_context.selector['y'] = 'numeric'
            y_all_unscaled = dataset.y(target_context.selector)
            y_train_unscaled = y_all_unscaled[train_positions]
            y_test_unscaled = y_all_unscaled[test_positions]

        return X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled

    def get_xy(self, dataset: 'SpectroDataset', context: 'ExecutionContext') -> tuple[Any, Any, Any, Any, Any, Any]:
        """Extract train/test splits with scaled and unscaled targets.

        For classification tasks, both scaled and unscaled targets are transformed.
        For regression tasks, scaled targets are used for training while unscaled
        (numeric) targets are used for evaluation.

        In prediction mode, uses all available data (partition=None) instead of splitting.

        Also handles sample_partitioner branches, which restrict data to a subset of samples.

        Args:
            dataset: SpectroDataset with partitioned data.
            context: Execution context with partition and preprocessing info.

        Returns:
            Tuple of (X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled).
        """
        # Use layout from context (set by controller, may include force_layout)
        from typing import cast
        layout = cast('Layout', context.selector.layout if hasattr(context, 'selector') and hasattr(context.selector, 'layout') else self.get_preferred_layout())

        # Check if we're in prediction/explain mode
        mode = context.state.mode

        # Check for sample partition (from sample_partitioner branches)
        sample_partition = context.custom.get("sample_partition")
        partition_sample_indices = None
        if sample_partition:
            partition_sample_indices = set(sample_partition.get("sample_indices", []))

        if mode in ("predict", "explain"):
            # In prediction mode, use all available data (no partition split)
            pred_context = context.with_partition(None)

            # A workspace replay receives raw, source-contiguous columns just
            # like an exported bundle. The replay applies the saved model layout.
            if context.custom.get("cv_replay_bounds") and layout in ("3d", "3d_transpose"):
                layout = "2d"
            X_all_raw = self._get_model_features(dataset, pred_context, layout)
            assert isinstance(X_all_raw, np.ndarray)
            X_all = X_all_raw

            # Build selector for y with processing from state
            pred_context.selector['y'] = pred_context.state.y_processing
            y_all = dataset.y(pred_context.selector)

            # If sample partition is active, filter to partition samples
            if partition_sample_indices:
                all_sample_ids = dataset._indexer.x_indices(
                    pred_context.selector, include_augmented=True, include_excluded=False
                )
                mask = np.array([int(sid) in partition_sample_indices for sid in all_sample_ids], dtype=bool)
                X_all = X_all[mask]
                y_all = y_all[mask]

            # Return empty training data and all data as "test" for prediction
            empty_X = np.array([]).reshape(0, X_all.shape[1] if len(X_all.shape) > 1 else 0)
            empty_y = np.array([])

            # For unscaled targets
            if dataset.task_type and dataset.task_type.is_classification:
                y_all_unscaled = y_all
            else:
                # For regression, get numeric (unscaled) targets
                pred_context.selector['y'] = 'numeric'
                y_all_unscaled = dataset.y(pred_context.selector)
                if partition_sample_indices:
                    y_all_unscaled = y_all_unscaled[mask]

            return empty_X, empty_y, X_all, y_all, empty_y, y_all_unscaled

        # Normal training mode: split into train/test
        train_context = context.with_partition('train')
        test_context = context.with_partition('test')

        if partition_sample_indices and dataset.num_samples == len(partition_sample_indices):
            assert sample_partition is not None
            return self._get_xy_from_materialized_sample_partition(
                dataset,
                context,
                layout,
                [int(sid) for sid in sample_partition.get("sample_indices", [])],
            )

        X_train_raw = self._get_model_features(dataset, train_context, layout)
        X_test_raw = self._get_model_features(dataset, test_context, layout)
        assert isinstance(X_train_raw, np.ndarray) and isinstance(X_test_raw, np.ndarray)
        X_train = X_train_raw
        X_test = X_test_raw

        # Build selectors for y with processing from state
        train_context.selector['y'] = train_context.state.y_processing
        y_train = dataset.y(train_context.selector)

        test_context.selector['y'] = test_context.state.y_processing
        y_test = dataset.y(test_context.selector)

        # If sample partition is active, filter train and test data
        if partition_sample_indices:
            # Get sample IDs for train partition
            train_sample_ids = dataset._indexer.x_indices(
                train_context.selector, include_augmented=True, include_excluded=False
            )
            train_mask = np.array([int(sid) in partition_sample_indices for sid in train_sample_ids], dtype=bool)
            X_train = X_train[train_mask]
            y_train = y_train[train_mask]

            # Get sample IDs for test partition
            test_sample_ids = dataset._indexer.x_indices(
                test_context.selector, include_augmented=True, include_excluded=False
            )
            test_mask = np.array([int(sid) in partition_sample_indices for sid in test_sample_ids], dtype=bool)
            X_test = X_test[test_mask]
            y_test = y_test[test_mask]

        # For classification tasks, use the transformed targets for evaluation
        # For regression tasks, use the original "numeric" targets
        if dataset.task_type and dataset.task_type.is_classification:
            # Use the same y context as the model training (transformed targets)
            y_train_unscaled = dataset.y(train_context.selector)
            y_test_unscaled = dataset.y(test_context.selector)
            # Apply partition mask if active
            if partition_sample_indices:
                y_train_unscaled = y_train_unscaled[train_mask]
                y_test_unscaled = y_test_unscaled[test_mask]
        else:
            # Use numeric targets for regression
            train_context.selector['y'] = 'numeric'
            test_context.selector['y'] = 'numeric'

            y_train_unscaled = dataset.y(train_context.selector)
            y_test_unscaled = dataset.y(test_context.selector)
            # Apply partition mask if active
            if partition_sample_indices:
                y_train_unscaled = y_train_unscaled[train_mask]
                y_test_unscaled = y_test_unscaled[test_mask]
        return X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled

    def _remap_folds_to_positions(
        self,
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        mode: str
    ) -> list[tuple[list[int], list[int]]]:
        """Convert fold sample IDs to positional indices for the current active samples.

        Folds are stored with absolute sample IDs (from the indexer), which remain
        valid even after sample filtering excludes samples. This method converts
        those sample IDs to positional indices into the current X_train array.

        Also handles:
        - Branch-specific outlier exclusion masks from outlier_excluder branches
        - Sample partitioning from sample_partitioner branches

        Args:
            dataset: SpectroDataset with the fold information.
            context: Execution context with partition info.
            mode: Execution mode ('train', 'predict', 'explain').

        Returns:
            List of (train_indices, val_indices) tuples with positional indices.
        """
        raw_folds = dataset.folds

        if not raw_folds:
            return []

        # In predict/explain mode, folds are not used for training, just return as-is
        if mode in ("predict", "explain"):
            return raw_folds

        # Get current active sample IDs for train partition (respecting indexer exclusions)
        train_context = context.with_partition("train")
        active_sample_ids = dataset._indexer.x_indices(  # noqa: SLF001
            train_context.selector, include_augmented=True, include_excluded=False
        )

        # Check for sample partition (from sample_partitioner branches)
        # When active, we need to filter active_sample_ids to only those in the partition
        sample_partition = context.custom.get("sample_partition")
        partition_sample_ids_set = None
        if sample_partition:
            partition_sample_ids_set = set(sample_partition.get("sample_indices", []))
            # Filter active_sample_ids to only those in the partition
            active_sample_ids = np.array([
                sid for sid in active_sample_ids
                if int(sid) in partition_sample_ids_set
            ])

        # Build a mapping from sample ID to positional index
        id_to_pos = {int(sid): pos for pos, sid in enumerate(active_sample_ids)}

        # Check for branch-specific outlier exclusion (from outlier_excluder branches)
        outlier_exclusion = context.custom.get("outlier_exclusion")
        excluded_sample_ids_set = set()
        if outlier_exclusion:
            # The outlier_exclusion stores:
            # - mask: boolean array where True = keep, False = exclude
            # - sample_indices: the sample IDs corresponding to the mask
            mask = outlier_exclusion.get("mask")
            sample_indices = outlier_exclusion.get("sample_indices", [])
            if mask is not None and len(sample_indices) > 0:
                # Get sample IDs that are excluded by this branch's outlier detection
                for i, sid in enumerate(sample_indices):
                    if i < len(mask) and not mask[i]:
                        excluded_sample_ids_set.add(int(sid))

        # Resolve once for all folds, preserving the active matrix's row order.
        # Per-sample frame filtering here costs a full index scan per row/fold.
        origins_by_id = dict(zip(
            active_sample_ids.tolist(),
            dataset._indexer.get_origins_for_samples(active_sample_ids.tolist()),  # noqa: SLF001
            strict=True,
        ))

        def augmented_train_positions(train_ids) -> list[int]:
            """Return synthetic children for this fold train set, never for validation."""
            train_origin_ids = {
                int(sid)
                for sid in train_ids
                if int(sid) in id_to_pos and int(sid) not in excluded_sample_ids_set
            }
            if not train_origin_ids:
                return []
            positions: list[int] = []
            for sid in active_sample_ids:
                sample_id = int(sid)
                origin_id = origins_by_id.get(sample_id)
                if origin_id is not None and sample_id != origin_id and origin_id in train_origin_ids:
                    positions.append(id_to_pos[sample_id])
            return positions

        # Remap each fold's sample IDs to positional indices. The splitter stores
        # base IDs only, but the training matrix includes augmented rows after all
        # base rows. Include synthetic children in the fold train slice while
        # keeping validation base-only to avoid leakage.
        remapped_folds = []
        for train_ids, val_ids in raw_folds:
            # For train indices: filter to partition and exclude outlier_excluder samples
            train_indices = [
                id_to_pos[int(sid)] for sid in train_ids
                if int(sid) in id_to_pos and int(sid) not in excluded_sample_ids_set
            ]
            train_indices.extend(augmented_train_positions(train_ids))
            # For val indices: filter to partition (keep all samples in partition for evaluation)
            val_indices = [id_to_pos[int(sid)] for sid in val_ids if int(sid) in id_to_pos]
            remapped_folds.append((train_indices, val_indices))

        return remapped_folds

    def _remap_aom_pipeline_folds_to_positions(
        self,
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        mode: str
    ) -> list[tuple[list[int], list[int]]]:
        """Remap auxiliary AOM pipeline folds carried by refit splitters."""

        raw_folds = getattr(dataset, "_nirs4all_aom_pipeline_folds", None)
        if not raw_folds:
            return []

        current_folds = dataset.folds
        try:
            dataset.set_folds(raw_folds)
            return self._remap_folds_to_positions(dataset, context, mode)
        finally:
            dataset.set_folds(current_folds)

    def _get_partition_sample_indices(
        self,
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        mode: str,
        include_augmented: bool = False,
    ) -> tuple[list[int], list[int]]:
        """Get sample IDs for train and test partitions.

        For OOF reconstruction and stacking, we need the actual sample IDs
        (not positional indices) to match predictions stored in the prediction store.

        Args:
            dataset: SpectroDataset with partition info.
            context: Execution context with partition info.
            mode: Execution mode ('train', 'predict', 'explain').

        Returns:
            Tuple of (train_sample_ids, test_sample_ids) as lists.
        """
        if mode in ("predict", "explain"):
            # In predict mode, there's no train/test split - all data is "test"
            pred_context = context.with_partition(None)
            all_ids = dataset._indexer.x_indices(
                pred_context.selector, include_augmented=include_augmented, include_excluded=False
            )
            return [], list(all_ids)

        # Get sample IDs for train and test partitions
        train_context = context.with_partition("train")
        test_context = context.with_partition("test")

        train_sample_ids = dataset._indexer.x_indices(
            train_context.selector, include_augmented=include_augmented, include_excluded=False
        )
        test_sample_ids = dataset._indexer.x_indices(
            test_context.selector, include_augmented=include_augmented, include_excluded=False
        )

        # Check for sample partition filtering
        sample_partition = context.custom.get("sample_partition")
        train_ids: np.ndarray | list[Any] = train_sample_ids
        test_ids: np.ndarray | list[Any] = test_sample_ids
        if sample_partition:
            partition_sample_ids_set = set(sample_partition.get("sample_indices", []))
            train_ids = [sid for sid in train_sample_ids if int(sid) in partition_sample_ids_set]
            test_ids = [sid for sid in test_sample_ids if int(sid) in partition_sample_ids_set]

        return list(train_ids), list(test_ids)

    def execute(
        self,
        step_info: 'ParsedStep',
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        runtime_context: 'RuntimeContext',
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, bytes]] | None = None,
        prediction_store: 'Predictions | None' = None
    ) -> tuple['ExecutionContext', list['ArtifactMeta']]:
        """Execute model training, finetuning, or prediction.

        This is the main entry point for model execution. It handles:
            - Extracting model configuration
            - Restoring task type in predict/explain modes
            - Delegating to finetune() or train() based on configuration
            - Managing prediction storage

        Args:
            step_info: Parsed step containing model configuration and operator.
            dataset: SpectroDataset with features and targets.
            context: Execution context with step_id, partition info, etc.
            runtime_context: Runtime context managing execution state.
            source: Data source index (default: -1).
            mode: Execution mode ('train', 'finetune', 'predict', 'explain').
            loaded_binaries: Optional list of (name, bytes) tuples for prediction mode.
            prediction_store: External Predictions storage instance.

        Returns:
            Tuple of (updated_context, list_of_artifact_metadata).
        """
        # Extract for compatibility with existing code
        step = step_info.original_step
        operator = step_info.operator

        self.prediction_store = prediction_store
        model_config = self._extract_model_config(step, operator)
        self.verbose = model_config.get('train_params', {}).get('verbose', 0)

        # Skip non-target model steps during prediction: when a pipeline has
        # multiple model steps, only the target model should be executed.
        if mode in ("predict", "explain") and runtime_context.artifact_provider is not None:
            target_step = None
            if hasattr(runtime_context, 'target_model') and runtime_context.target_model:
                target_step = runtime_context.target_model.get("step_idx")
            if target_step is not None and runtime_context.step_number != int(target_step) and not runtime_context.artifact_provider.has_artifacts_for_step(runtime_context.step_number):
                return context, []

        # In predict/explain mode, restore task_type from target_model if not set
        if mode in ("predict", "explain") and dataset.task_type is None and hasattr(runtime_context, 'target_model') and runtime_context.target_model:
            task_type_str = runtime_context.target_model.get('task_type', 'regression')
            dataset.set_task_type(task_type_str)

        # A paired target source supplies fit metadata. The predictor uses the primary source.
        original_context = context
        requirements = getattr(operator, "fit_input_requirements", None)
        if callable(requirements) and requirements().get("X_target") in {"required", "optional"}:
            inputs = model_config.get("fit_inputs", {})
            if not isinstance(inputs, Mapping):
                raise ValueError("Methods fit_inputs must be a mapping")
            if (context.custom.get("_current_source_idx") is None
                    and not inputs.get("target_partition")
                    and (dataset.n_sources == 2 or inputs.get("target_source") is not None)):
                context = context.copy()
                context.custom["_current_source_idx"] = 0

        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled = self.get_xy(dataset, context)

        # --- NA guard for model inputs --- (may replace NaNs in X per na_policy)
        X_train, X_test = self._check_na_inputs(
            dataset, step, operator, mode, X_train, y_train, X_test, y_test
        )

        # Get actual sample IDs for train and test partitions (for stacking/OOF reconstruction)
        train_sample_ids, test_sample_ids = self._get_partition_sample_indices(dataset, context, mode)
        if len(train_sample_ids) != len(X_train) or len(test_sample_ids) != len(X_test):
            train_sample_ids, test_sample_ids = self._get_partition_sample_indices(dataset, context, mode, include_augmented=True)

        # Convert fold sample IDs to positional indices
        # Folds now store absolute sample IDs, which remain valid even after sample filtering
        # We need to convert them to positional indices into the current X_train array
        folds = self._remap_folds_to_positions(dataset, context, mode)

        if self.verbose > 0:
            logger.debug(f"Model config: {model_config}")

        updated_context, artifacts = self._dispatch_execution(
            dataset, model_config, context, runtime_context, prediction_store,
            X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
            loaded_binaries, mode,
            train_sample_ids=train_sample_ids, test_sample_ids=test_sample_ids
        )
        if context is not original_context:
            updated_context.custom.pop("_current_source_idx", None)
        return updated_context, artifacts

    def _check_na_inputs(
        self,
        dataset: 'SpectroDataset',
        step: Any,
        operator: Any,
        mode: str,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
    ) -> tuple[Any, Any]:
        """Guard model inputs against NaN values according to the step's na_policy.

        For X, an explicit ``na_policy="replace"`` fills NaNs even when the
        model accepts them. Otherwise NaNs are tolerated when the model declares
        ``allow_nan`` or the step sets ``na_policy="ignore"``; an :class:`NAError`
        is raised for unsupported NaNs. NaN targets are always an error.

        Args:
            dataset: SpectroDataset (checked for the ``_may_contain_nan`` flag).
            step: Original step (dict carrying ``na_policy``/``fill_value`` or other).
            operator: Model operator instance (inspected for ``_tags``).
            mode: Execution mode ('train', 'finetune', 'predict', 'explain').
            X_train: Training features (returned NaN-filled when na_policy=='replace').
            y_train: Training targets (checked for NaN).
            X_test: Test features (returned NaN-filled when na_policy=='replace').
            y_test: Test targets (checked for NaN in train mode only).

        Returns:
            Tuple of (X_train, X_test), with NaNs replaced when na_policy=='replace'.
        """
        if not dataset._may_contain_nan:
            return X_train, X_test

        # Extract na_policy from step configuration
        na_policy = None
        model_fill_value = 0
        if isinstance(step, dict):
            na_policy = step.get("na_policy")
            model_fill_value = step.get("fill_value", 0)

        # Check X for NaN
        for X_arr, label in [(X_train, "X_train"), (X_test, "X_test")]:
            if X_arr is not None and X_arr.size > 0 and np.any(np.isnan(X_arr)):
                if na_policy == "replace":
                    if label == "X_train":
                        X_train = np.where(np.isnan(X_train), model_fill_value, X_train)
                    else:
                        X_test = np.where(np.isnan(X_test), model_fill_value, X_test)
                elif getattr(operator, '_tags', {}).get('allow_nan', False):
                    pass  # Model natively handles NaN
                elif na_policy == "ignore":
                    pass  # NaN samples handled downstream
                else:
                    raise NAError(
                        f"Model '{operator.__class__.__name__}' received NaN in {label}. "
                        f"Set na_policy on this step or handle NAs upstream."
                    )

        # Check y for NaN (always an error — NaN targets must be removed upstream)
        if y_train is not None and y_train.size > 0 and np.any(np.isnan(y_train)):
            raise NAError(
                f"Model '{operator.__class__.__name__}' received NaN target values in y_train. "
                f"Remove NaN targets upstream (e.g., YOutlierFilter)."
            )
        if mode == "train" and y_test is not None and y_test.size > 0 and np.any(np.isnan(y_test)):
            raise NAError(
                f"Model '{operator.__class__.__name__}' received NaN target values in y_test. "
                f"Remove NaN targets upstream (e.g., YOutlierFilter)."
            )

        return X_train, X_test

    def _dispatch_execution(
        self, dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
        loaded_binaries, mode,
        train_sample_ids=None, test_sample_ids=None
    ) -> tuple['ExecutionContext', list['ArtifactMeta']]:
        """Route execution to finetune, train, or predict based on mode and config.

        Honors the REFIT-phase guard: during refit the finetune path is skipped
        (BUG-4) so an already-optimized model is not re-tuned. Propagates
        ``random_state`` into ``finetune_params`` for Optuna reproducibility.

        Args:
            dataset: SpectroDataset with features and targets.
            model_config: Model configuration dictionary.
            context: Execution context.
            runtime_context: Runtime context (carries the execution phase).
            prediction_store: External Predictions storage.
            X_train, y_train, X_test, y_test: Train/test features and scaled targets.
            y_train_unscaled, y_test_unscaled: Unscaled targets for evaluation.
            folds: Positional fold indices (possibly empty).
            loaded_binaries: Optional model binaries for prediction mode.
            mode: Execution mode ('train', 'finetune', 'predict', 'explain').
            train_sample_ids: Sample IDs for train partition.
            test_sample_ids: Sample IDs for test partition.

        Returns:
            Tuple of (updated_context, list_of_artifact_metadata).
        """
        finetune_params = model_config.get('finetune_params')
        is_refit = runtime_context.phase == ExecutionPhase.REFIT

        # Propagate random_state into finetune_params for Optuna reproducibility
        if finetune_params and runtime_context.random_state is not None and 'seed' not in finetune_params:
            finetune_params = {**finetune_params, 'seed': runtime_context.random_state}

        if not is_refit and (mode == "finetune" or (mode == "train" and finetune_params)):
             return self._execute_finetune(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
                finetune_params, loaded_binaries,
                train_sample_ids=train_sample_ids, test_sample_ids=test_sample_ids
            )
        elif mode == "train":
            return self._execute_train(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
                loaded_binaries,
                train_sample_ids=train_sample_ids, test_sample_ids=test_sample_ids
            )
        elif mode in ("predict", "explain"):
             return self._execute_predict(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
                loaded_binaries, mode,
                train_sample_ids=train_sample_ids, test_sample_ids=test_sample_ids
            )
        else:
            raise ValueError(f"Unknown execution mode: {mode}")

    def _execute_finetune(
        self, dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
        finetune_params, loaded_binaries,
        train_sample_ids=None, test_sample_ids=None
    ) -> tuple['ExecutionContext', list['ArtifactMeta']]:
        self.mode = "finetune"
        if self.verbose > 0:
            logger.info("Starting finetuning...")

        finetune_result = self.finetune(
            dataset,
            model_config, X_train, y_train, X_test, y_test,
            folds, finetune_params, self.prediction_store, context, runtime_context
        )

        # Extract best_params from FinetuneResult (or list of FinetuneResult for individual approach)
        best_model_params: Any
        optimization_summary: Any
        if isinstance(finetune_result, list):
            best_model_params = [r.best_params for r in finetune_result]
            optimization_summary = [r.to_summary_dict() for r in finetune_result]
        else:
            best_model_params = finetune_result.best_params
            optimization_summary = finetune_result.to_summary_dict()

        logger.info(f"Best parameters: {best_model_params}")

        # Store optimization summary in context for prediction payload
        context.custom['optimization_summary'] = optimization_summary

        binaries = self.train(
            dataset, model_config, context, runtime_context, prediction_store,
            X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
            loaded_binaries=loaded_binaries, mode="train", best_params=best_model_params,
            train_sample_ids=train_sample_ids, test_sample_ids=test_sample_ids
        )
        return context, binaries

    def _execute_train(
        self, dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
        loaded_binaries,
        train_sample_ids=None, test_sample_ids=None
    ) -> tuple['ExecutionContext', list['ArtifactMeta']]:
        if self.verbose > 0:
            logger.starting("Starting training...")

        binaries = self.train(
            dataset, model_config, context, runtime_context, prediction_store,
            X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
            loaded_binaries=loaded_binaries, mode="train",
            train_sample_ids=train_sample_ids, test_sample_ids=test_sample_ids
        )
        return context, binaries

    def _execute_predict(
        self, dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
        loaded_binaries, mode,
        train_sample_ids=None, test_sample_ids=None
    ) -> tuple['ExecutionContext', list['ArtifactMeta']]:
        binaries = self.train(
            dataset, model_config, context, runtime_context, prediction_store,
            X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
            loaded_binaries=loaded_binaries, mode=mode,
            train_sample_ids=train_sample_ids, test_sample_ids=test_sample_ids
        )
        return context, binaries

    def finetune(
        self,
        dataset: 'SpectroDataset',
        model_config: dict[str, Any],
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
        folds: list | None,
        finetune_params: dict[str, Any],
        predictions: 'Predictions | None',
        context: 'ExecutionContext',
        runtime_context: 'RuntimeContext',
    ) -> FinetuneResult | list[FinetuneResult]:
        """Optimize hyperparameters using Optuna.

        Delegates to OptunaManager for Bayesian hyperparameter optimization.
        Returns a FinetuneResult with best_params, trial history, and metrics.

        Args:
            dataset: SpectroDataset for optimization.
            model_config: Base model configuration.
            X_train: Training features.
            y_train: Training targets.
            X_test: Test features.
            y_test: Test targets.
            folds: List of (train_idx, val_idx) tuples for cross-validation.
            finetune_params: Optuna configuration with search space and trials.
            predictions: Prediction storage dictionary.
            context: Execution context.
            runtime_context: Runtime context.

        Returns:
            FinetuneResult (single model) or list of FinetuneResult (per-fold).
        """
        # Store dataset reference for model building

        self.dataset = dataset

        constraint_hook = getattr(self, "_constrain_finetune_params", None)
        if callable(constraint_hook):
            finetune_params = constraint_hook(
                dataset,
                model_config,
                X_train,
                finetune_params,
            )

        # Engine selection: the native libn4m optimizer runs the same DSL as Optuna
        # but is portable across bindings. Optuna stays the default. An unknown value
        # is rejected (a typo must not silently fall back to a different optimizer).
        engine = str((finetune_params or {}).get("engine", "optuna")).strip().lower()
        if engine in ("n4m", "native", "methods", "libn4m"):
            if getattr(self, "_n4m_manager", None) is None:
                from nirs4all.optimization.n4m_engine import N4MFinetuneManager
                self._n4m_manager = N4MFinetuneManager()
            return self._n4m_manager.finetune(
                dataset,
                model_config=model_config,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                folds=folds,
                finetune_params=finetune_params,
                context=context,
                controller=self,
            )

        if engine not in ("optuna", ""):
            raise ValueError(
                f"Unknown finetuning engine '{engine}'. Use 'optuna' (default) or 'n4m'.")

        result: FinetuneResult | list[FinetuneResult] = self.optuna_manager.finetune(
            dataset,
            model_config=model_config,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            folds=folds,
            finetune_params=finetune_params,
            context=context,
            controller=self
        )
        return result

    def train(
        self,
        dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
        best_params=None, loaded_binaries=None, mode="train",
        train_sample_ids=None, test_sample_ids=None
    ) -> list['ArtifactMeta']:
        """Orchestrate model training across folds with prediction tracking.

        Manages the complete training workflow:
            - Iterates through cross-validation folds
            - Delegates to launch_training() for each fold
            - Creates fold-averaged predictions for regression tasks
            - Persists trained models as artifacts
            - Stores all predictions with weights

        Args:
            dataset: SpectroDataset with features and targets.
            model_config: Model configuration dictionary.
            context: Execution context with step_id and preprocessing info.
            runtime_context: Runtime context.
            prediction_store: External Predictions storage.
            X_train: Training features (all folds).
            y_train: Training targets (scaled).
            X_test: Test features.
            y_test: Test targets (scaled).
            y_train_unscaled: Training targets (unscaled for evaluation).
            y_test_unscaled: Test targets (unscaled for evaluation).
            folds: List of (train_idx, val_idx) tuples or empty list.
            best_params: Optional hyperparameters from finetuning.
            loaded_binaries: Optional model binaries for prediction mode.
            mode: Execution mode ('train', 'finetune', 'predict', 'explain').
            train_sample_ids: List of actual sample IDs for train partition.
            test_sample_ids: List of actual sample IDs for test partition.

        Returns:
            List of ArtifactMeta objects for persisted models.
        """

        plan = None if context.custom.get("meta_operator") is not None else context.custom.get("cv_preprocessing")
        if plan is not None and plan.active and mode not in ("predict", "explain"):
            layout = context.selector.layout or "2d"
            X_train = plan.raw_features(train_sample_ids, layout)
            X_test = plan.raw_features(test_sample_ids, layout)

        verbose = model_config.get('train_params', {}).get('verbose', 0)
        n_jobs = model_config.get('train_params', {}).get('n_jobs', 1)

        # Auto-detect n_jobs if -1
        if n_jobs == -1:
            n_jobs = multiprocessing.cpu_count()

        binaries: list[ArtifactMeta] = []

        # In predict/explain mode, skip fold iteration entirely
        # Just load the model and predict on X_test (which contains all prediction samples)
        if mode in ("predict", "explain"):
            # _train_predict_mode never persists, so binaries stays empty and is
            # the canonical return (the helper returns this same list).
            self._train_predict_mode(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
                best_params, loaded_binaries, mode, test_sample_ids, binaries
            )
            return binaries

        if len(folds) > 0:
            self._train_with_folds(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
                best_params, loaded_binaries, mode, test_sample_ids,
                binaries, verbose, n_jobs, train_sample_ids=train_sample_ids
            )
        else:
            self._train_single_model(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled,
                best_params, loaded_binaries, mode, test_sample_ids, binaries,
                train_sample_ids=train_sample_ids
            )

        return binaries

    def _train_predict_mode(
        self, dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
        best_params, loaded_binaries, mode, test_sample_ids, binaries
    ):
        """Predict/explain path of train(): load models and predict without fold training.

        Dispatches a single prediction call when a refit ("final") model exists;
        otherwise iterates the stored CV fold models. No artifacts are persisted,
        so the (empty) ``binaries`` list is returned unchanged.

        Shared state: reads all inputs; appends predictions to ``prediction_store``
        via ``_add_all_predictions``. Returns the passed ``binaries`` list.
        """
        # Check for a single refit ("final") model first.  When a refit
        # model exists we dispatch a single prediction call instead of
        # iterating through all CV fold models.
        has_refit_model = False
        if runtime_context.artifact_provider is not None:
            step_index = runtime_context.step_number
            refit_model = runtime_context.artifact_provider.get_refit_artifact(step_index)
            if refit_model is not None:
                has_refit_model = True

        if has_refit_model:
            # Single refit model dispatch -- predict once with fold_idx=None
            model, model_id, score, model_name, prediction_data = self.launch_training(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, X_test,
                y_train_unscaled, y_test_unscaled, y_test_unscaled,
                train_indices=None, val_indices=None,
                fold_idx=None, best_params=best_params,
                loaded_binaries=loaded_binaries, mode=mode,
                test_sample_ids=test_sample_ids
            )
            self._add_all_predictions(prediction_store, [prediction_data], None, mode=mode)
            return binaries

        # No refit model -- iterate through all fold models
        n_folds = len(folds) if folds else 1
        all_fold_predictions = []

        for fold_iter in range(n_folds):
            # Use X_test as both val and test data (for prediction on all samples)
            # X_train and y_train are empty in predict mode
            # When no folds exist (folds is empty), pass fold_idx=None to load shared artifact
            # When folds exist, pass the actual fold index
            actual_fold_idx = fold_iter if folds else None
            model, model_id, score, model_name, prediction_data = self.launch_training(
                dataset, model_config, context, runtime_context, prediction_store,
                X_train, y_train, X_test, y_test, X_test,
                y_train_unscaled, y_test_unscaled, y_test_unscaled,
                train_indices=None, val_indices=None,
                fold_idx=actual_fold_idx, best_params=best_params,
                loaded_binaries=loaded_binaries, mode=mode,
                test_sample_ids=test_sample_ids
            )
            all_fold_predictions.append(prediction_data)

        self._add_all_predictions(prediction_store, all_fold_predictions, None, mode=mode)
        return binaries

    def _train_with_folds(
        self, dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled, folds,
        best_params, loaded_binaries, mode, test_sample_ids,
        binaries, verbose, n_jobs, train_sample_ids=None
    ):
        """Cross-validation training path of train().

        Builds per-fold argument tuples, runs ``launch_training`` (parallel in
        train mode when n_jobs>1, else sequential), persists fold models, computes
        ensemble weights, and creates simple/weighted fold-averaged predictions.

        Shared state: appends persisted artifacts to ``binaries`` (mutated in
        place); writes predictions to ``prediction_store``. Returns None.
        """
        folds_models = []
        fold_val_indices = []
        scores = []
        all_fold_predictions = []
        base_model_name = ""
        model_classname = ""
        pipeline_folds_for_aom = self._remap_aom_pipeline_folds_to_positions(
            dataset,
            context,
            mode,
        ) or folds

        # Prepare arguments for parallel execution
        fold_args = []
        for fold_idx, (train_indices, val_indices) in enumerate(folds):
            fold_val_indices.append(val_indices)
            X_train_fold = X_train[train_indices] if X_train.shape[0] > 0 else np.array([])
            y_train_fold = y_train[train_indices] if y_train.shape[0] > 0 else np.array([])
            y_train_fold_unscaled = y_train_unscaled[train_indices] if y_train_unscaled.shape[0] > 0 else np.array([])
            X_val_fold = X_train[val_indices] if X_train.shape[0] > 0 else np.array([])
            y_val_fold = y_train[val_indices] if y_train.shape[0] > 0 else np.array([])
            y_val_fold_unscaled = y_train_unscaled[val_indices] if y_train_unscaled.shape[0] > 0 else np.array([])

            if isinstance(best_params, list):
                best_params_fold = best_params[fold_idx] if fold_idx < len(best_params) else None
            else:
                best_params_fold = best_params

            fold_args.append((
                dataset, model_config, context, runtime_context, prediction_store,
                X_train_fold, y_train_fold, X_val_fold, y_val_fold, X_test,
                y_train_fold_unscaled, y_val_fold_unscaled, y_test_unscaled,
                train_indices, val_indices,
                fold_idx, best_params_fold,
                loaded_binaries, mode,
                test_sample_ids,  # Added for proper test sample indexing
                pipeline_folds_for_aom,
                train_sample_ids,
            ))

        if verbose > 0:
            logger.info(f"Training {len(folds)} folds (n_jobs={n_jobs})...")

        # Execute folds (parallel or sequential)
        if n_jobs > 1 and mode == "train": # Only parallelize training, not prediction/finetuning for now to avoid complexity
            results = Parallel(n_jobs=n_jobs)(
                delayed(self.launch_training)(*args) for args in fold_args
            )
        else:
            results = [self.launch_training(*args) for args in fold_args]

        # Process results
        for i, (model, model_id, score, model_name, prediction_data) in enumerate(results):
            folds_models.append((model_id, model, score))
            all_fold_predictions.append(prediction_data)
            base_model_name = model_name
            scores.append(score)
            model_classname = model.__class__.__name__

            # Only persist in train mode, not in predict/explain modes
            if mode == "train":
                artifact = self._persist_model(
                    runtime_context, model, model_id,
                    branch_id=context.selector.branch_id,
                    branch_name=context.selector.branch_name,
                    branch_path=context.selector.branch_path,
                    fold_id=i,
                    custom_name=model_name
                )
                if artifact is not None:
                    binaries.append(artifact)
                # Attach artifact_id to prediction_data for deterministic loading
                artifact_id = getattr(artifact, 'artifact_id', None)
                if artifact_id:
                    prediction_data['model_artifact_id'] = artifact_id

        # Compute weights based on scores
        metric, higher_is_better = ModelUtils.get_best_score_metric(dataset.task_type)
        weights = EnsembleUtils._scores_to_weights(np.array(scores), higher_is_better=higher_is_better)

        # Create fold averages and get average predictions data
        if len(folds) > 1:
            avg_predictions, w_avg_predictions = self._create_fold_averages(
                base_model_name, dataset, model_config, context, runtime_context, prediction_store, model_classname,
                folds_models, fold_val_indices, scores,
                X_train, X_test, y_train_unscaled, y_test_unscaled, mode=mode, best_params=best_params,
                test_sample_ids=test_sample_ids, train_sample_ids=train_sample_ids
            )
            # Collect ALL predictions (folds + averages) and add them in one shot with same weights
            all_fold_predictions = all_fold_predictions + [avg_predictions, w_avg_predictions]

        self._add_all_predictions(prediction_store, all_fold_predictions, weights, mode=mode)

    def _train_single_model(
        self, dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_test, y_test, y_train_unscaled, y_test_unscaled,
        best_params, loaded_binaries, mode, test_sample_ids, binaries, train_sample_ids=None
    ):
        """No-folds training path of train(): use the test set as validation.

        Trains a single model, persists it, and stores its predictions.

        Shared state: appends the persisted artifact to ``binaries`` (mutated in
        place); writes predictions to ``prediction_store``. Returns None.
        """
        logger.warning("WARNING: Using test set as validation set (no folds provided)")

        model, model_id, score, model_name, prediction_data = self.launch_training(
            dataset, model_config, context, runtime_context, prediction_store,
            X_train, y_train, X_test, y_test, X_test,
            y_train_unscaled, y_test_unscaled, y_test_unscaled,
            best_params=best_params,
            loaded_binaries=loaded_binaries, mode=mode,
            test_sample_ids=test_sample_ids, train_sample_ids=train_sample_ids
        )
        artifact = self._persist_model(
            runtime_context, model, model_id,
            branch_id=context.selector.branch_id,
            branch_name=context.selector.branch_name,
            branch_path=context.selector.branch_path,
            fold_id=None,  # Single model, no folds
            custom_name=model_name
        )
        if artifact is not None:
            binaries.append(artifact)
        # Attach artifact_id to prediction_data for deterministic loading
        artifact_id = getattr(artifact, 'artifact_id', None)
        if artifact_id:
            prediction_data['model_artifact_id'] = artifact_id

        # Add predictions for single model case (no weights)
        self._add_all_predictions(prediction_store, [prediction_data], None, mode=mode)

    def process_hyperparameters(self, params: dict[str, Any]) -> dict[str, Any]:
        """Process hyperparameters before use.

        Can be overridden by subclasses to structure parameters (e.g. nesting for TensorFlow).

        Args:
            params: Flat dictionary of sampled parameters.

        Returns:
            Processed dictionary of parameters.
        """
        return params

    def _resolve_warm_start_fold(
        self,
        runtime_context: 'RuntimeContext',
        warm_start_fold: str,
    ) -> int | None:
        """Resolve the warm-start fold specification to a concrete fold index.

        Args:
            runtime_context: Runtime context with artifact provider.
            warm_start_fold: Fold specification string:
                ``"best"`` = best validation score fold,
                ``"last"`` = last fold,
                ``"fold_N"`` = specific fold N.

        Returns:
            Fold index (int), or ``None`` if resolution fails.
        """
        if runtime_context.artifact_provider is None:
            return None

        step_index = runtime_context.step_number
        branch_path = None

        fold_artifacts = runtime_context.artifact_provider.get_fold_artifacts(
            step_index, branch_path=branch_path
        )
        if not fold_artifacts:
            return None

        fold_ids = [fid for fid, _ in fold_artifacts]

        if warm_start_fold == "last":
            return fold_ids[-1] if fold_ids else None

        if warm_start_fold.startswith("fold_"):
            try:
                target = int(warm_start_fold.split("_", 1)[1])
                return target if target in fold_ids else None
            except (ValueError, IndexError):
                return None

        # Default: "best" -- return fold 0 as a heuristic (the best fold
        # is typically stored first or requires score lookup which is not
        # available here; fold 0 is the simplest safe default).
        return fold_ids[0] if fold_ids else None

    def _apply_warm_start(
        self,
        model: Any,
        source_model: Any,
        runtime_context: 'RuntimeContext',
    ) -> Any:
        """Apply warm-start weights from a source model to the target model.

        For sklearn models with ``warm_start`` support, sets the attribute.
        For deep learning models, subclasses override this method to perform
        framework-specific weight transfer.

        Args:
            model: The fresh model to warm-start.
            source_model: The trained fold model whose weights to transfer.
            runtime_context: Runtime context.

        Returns:
            The model with warm-start weights applied.
        """
        # sklearn: set warm_start attribute if supported
        if hasattr(model, 'warm_start'):
            model.warm_start = True
            # Copy fitted state from source model
            for attr in dir(source_model):
                if attr.endswith('_') and not attr.startswith('__'):
                    with contextlib.suppress(AttributeError, TypeError):
                        setattr(model, attr, getattr(source_model, attr))
            return model

        # For non-sklearn models without warm_start attribute, do nothing.
        # DL controllers override this method for framework-specific logic.
        return model

    def launch_training(
        self,
        dataset, model_config, context, runtime_context, prediction_store,
        X_train, y_train, X_val, y_val, X_test,
        y_train_unscaled, y_val_unscaled, y_test_unscaled,
        train_indices=None, val_indices=None, fold_idx=None, best_params=None,
        loaded_binaries=None, mode="train", test_sample_ids=None, pipeline_folds=None, train_sample_ids=None):
        """Execute single model training or prediction.

        This refactored method uses modular components to handle:
        - Model identification and naming
        - Model loading for predict/explain modes
        - Training execution
        - Prediction transformation
        - Score calculation
        - Prediction data assembly

        Args:
            dataset: SpectroDataset instance
            model_config: Model configuration dictionary
            context: Execution context with step_id, y processing, etc.
            runtime_context: Runtime context.
            prediction_store: Predictions storage instance
            X_train, y_train: Training data (scaled)
            X_val, y_val: Validation data (scaled)
            X_test: Test data (scaled)
            y_train_unscaled, y_val_unscaled, y_test_unscaled: True values (unscaled)
            train_indices, val_indices: Sample indices for each partition
            fold_idx: Optional fold index for CV
            best_params: Optional hyperparameters from optimization
            loaded_binaries: Optional binaries for predict/explain mode
            mode: Execution mode ('train', 'finetune', 'predict', 'explain')
            test_sample_ids: List of actual sample IDs for test partition (for stacking).

        Returns:
            Tuple of (trained_model, model_id, val_score, model_name, prediction_data)
        """
        # === 1. GENERATE IDENTIFIERS ===
        identifiers = self.identifier_generator.generate(model_config, runtime_context, context, fold_idx)

        # Debug: check identifiers
        if identifiers.step_id == '' or identifiers.step_id == 0:
            logger.warning(f"WARNING in launch_training: step_id={identifiers.step_id}")
            logger.warning(f"context.state.step_number={context.state.step_number}")

        # === 2. GET OR LOAD MODEL ===
        if mode in ("predict", "explain"):
            trained_model = self._load_model_for_prediction(
                context, runtime_context, identifiers, fold_idx, mode
            )
        else:
            plan = None if context.custom.get("meta_operator") is not None else context.custom.get("cv_preprocessing")
            replay = None
            methods_dataset = dataset
            fit_train, fit_val, fit_test = X_train, X_val, X_test
            if plan is not None and plan.active:
                from nirs4all.pipeline.execution.preprocessing import FoldPreprocessedModel

                ids = np.asarray(train_sample_ids)
                fold_ids = ids[train_indices] if train_indices is not None else ids
                replay, methods_dataset = plan.fit_fold(dataset, context, fold_ids)
                fit_train = replay.transform(X_train)
                fit_val = replay.transform(X_val)
                fit_test = replay.transform(X_test)
            trained_model = self._build_and_train_model(
                dataset, model_config, context, runtime_context, identifiers,
                fit_train, y_train, fit_val, y_val, fit_test, best_params, train_indices,
                pipeline_folds=pipeline_folds, train_sample_ids=train_sample_ids, methods_dataset=methods_dataset,
            )
            if replay is not None:
                trained_model = FoldPreprocessedModel(trained_model, replay, flatten=self.get_preferred_layout() == "2d")

        # === 4-8. PREDICT, TRANSFORM, SCORE, ASSEMBLE ===
        return self._assemble_prediction_result(
            dataset, context, runtime_context, identifiers, trained_model,
            X_train, y_train, X_val, y_val, X_test,
            y_train_unscaled, y_val_unscaled, y_test_unscaled,
            train_indices, val_indices, best_params, test_sample_ids, train_sample_ids
        )

    def _load_model_for_prediction(
        self, context, runtime_context, identifiers, fold_idx, mode
    ):
        """Load the model to use for predict/explain mode from the artifact provider.

        Branch-aware loading: for a specific fold, loads that fold's artifact;
        otherwise prefers a refit ("final") artifact and falls back to the first
        step artifact. Captures the model for SHAP in explain mode. Raises
        ValueError when no model can be found.

        Shared state: reads ``runtime_context.artifact_provider`` and the
        explainer; no mutation of caller locals. Returns the loaded model.
        """
        model = None

        # V3: Use artifact_provider for chain-based loading
        if runtime_context.artifact_provider is not None:
            step_index = runtime_context.step_number
            import logging
            logging.debug(f"MODEL: loading from artifact_provider step={step_index}, fold={fold_idx}")

            # Get artifact with branch awareness
            branch_path = context.selector.branch_path if hasattr(context.selector, 'branch_path') else None

            if fold_idx is not None:
                # Get fold-specific artifact using get_fold_artifacts (supports branch_path)
                fold_artifacts = runtime_context.artifact_provider.get_fold_artifacts(
                    step_index, branch_path=branch_path
                )
                # Find artifact for this specific fold
                for fid, artifact_obj in fold_artifacts:
                    if fid == fold_idx:
                        model = artifact_obj
                        break
            else:
                # Try refit ("final") artifact first, then fall back to
                # primary/first artifact for non-CV or single model case.
                model = runtime_context.artifact_provider.get_refit_artifact(
                    step_index, branch_path=branch_path
                )
                if model is None:
                    step_artifacts = runtime_context.artifact_provider.get_artifacts_for_step(
                        step_index, branch_path=branch_path
                    )
                    if step_artifacts:
                        model = step_artifacts[0][1]

            if model is not None:
                logging.debug(f"MODEL: loaded model type={type(model).__name__}")
                if self.verbose > 0:
                    logger.debug(f"Loaded model via artifact_provider for step {step_index}, fold={fold_idx}")
        if model is None:
            raise ValueError(
                f"Model not found at step {runtime_context.step_number}, fold={fold_idx}. "
                f"Ensure artifact_provider is properly configured."
            )

        # Capture model for SHAP explanation
        if mode == "explain" and self._should_capture_for_explanation(runtime_context, identifiers) and hasattr(runtime_context, 'explainer') and hasattr(runtime_context.explainer, 'capture_model'):
            runtime_context.explainer.capture_model(model, self)

        return model

    def _build_and_train_model(
        self, dataset, model_config, context, runtime_context, identifiers,
        X_train, y_train, X_val, y_val, X_test, best_params, train_indices,
        pipeline_folds=None, train_sample_ids=None, methods_dataset=None,
    ):
        """Build a fresh model, optionally warm-start it (refit), and train it.

        Uses ``best_params`` to force hyperparameters when provided; otherwise
        clones a model built from ``model_params``. During the REFIT phase with
        warm-start enabled, transfers weights from a source fold model. Trains via
        the framework-specific ``_train_model``.

        Shared state: reads dataset/config/context; no mutation of caller locals.
        Returns the trained model. The ``*_prep`` arrays built here are local-only
        (predictions recompute them downstream).
        """
        # Create new model for training
        if best_params is not None:
            if self.verbose > 0:
                print(f"Training model {identifiers.name} with: {best_params}...")
            model = self._get_model_instance(dataset, model_config, force_params=best_params)
        else:
            # Support model_params for customizing NN architecture at training time
            model_params = model_config.get('model_params', {})
            base_model = self._get_model_instance(dataset, model_config, force_params=model_params) if model_params else self._get_model_instance(dataset, model_config)
            model = self._clone_model(base_model)

        # === 2b. WARM-START (REFIT PHASE ONLY) ===
        if runtime_context.phase == ExecutionPhase.REFIT:
            resolved_params = model_config.get('refit_params', {}) or {}
            if resolved_params.get('warm_start', False):
                warm_start_fold = resolved_params.get('warm_start_fold', 'best')
                fold_index = self._resolve_warm_start_fold(runtime_context, warm_start_fold)
                if fold_index is not None and runtime_context.artifact_provider is not None:
                    step_index = runtime_context.step_number
                    fold_artifacts = runtime_context.artifact_provider.get_fold_artifacts(step_index)
                    source_model = None
                    for fid, artifact_obj in fold_artifacts:
                        if fid == fold_index:
                            source_model = artifact_obj
                            break
                    if source_model is not None:
                        model = self._apply_warm_start(model, source_model, runtime_context)
                        logger.info(
                            f"Warm-started refit model from fold {fold_index} "
                            f"(strategy: {warm_start_fold})"
                        )

        # === 3. TRAIN MODEL ===
        X_train_prep, y_train_prep = self._prepare_data(X_train, y_train, context or {})
        X_val_prep, y_val_prep = self._prepare_data(X_val, y_val, context or {})
        X_test_prep, _ = self._prepare_data(X_test, None, context or {})

        # Log data shapes before training
        if self.verbose > 0:
            logger.debug(f"Training data shapes - X_train: {X_train_prep.shape}, y_train: {y_train_prep.shape if y_train_prep is not None else 'None'}, "
                  f"X_val: {X_val_prep.shape}, y_val: {y_val_prep.shape if y_val_prep is not None else 'None'}, "
                  f"X_test: {X_test_prep.shape}")

        return self._fit_training_slice(
            dataset, model_config, context, model, X_train_prep, y_train_prep, X_val_prep, y_val_prep,
            train_indices, train_sample_ids=train_sample_ids, pipeline_folds=pipeline_folds, name=identifiers.name, methods_dataset=methods_dataset,
        )

    def _fit_training_slice(
        self, dataset, model_config, context, model, X_train_prep, y_train_prep, X_val_prep, y_val_prep,
        train_indices, *, train_sample_ids=None, pipeline_folds=None, name="trial", methods_dataset=None,
    ):
        """Apply the same row selection, weights and declared inputs in trials and final fits."""
        train_params = model_config.get('train_params', {}).copy()
        train_params.pop('fit_influence', None)
        train_params['task_type'] = dataset.task_type
        pipeline_cv_policy = train_params.pop('use_pipeline_folds_for_aom', 'auto')
        methods_role = callable(getattr(model, "fit_input_requirements", None))
        use_pipeline_cv_for_aom = not methods_role and is_aom_estimator(model)
        if use_pipeline_cv_for_aom:
            train_params['_pipeline_fold_policy_for_aom'] = pipeline_cv_policy
        fit_influence_manifest = None
        pipeline_cv_unavailable_reason = None
        fit_influence = self._resolve_fit_influence_for_training(
            dataset=dataset,
            model_config=model_config,
            context=context,
            model=model,
            X_train=X_train_prep,
            train_indices=train_indices,
            train_sample_ids=train_sample_ids,
        )
        if fit_influence is not None:
            resolution, manifest = fit_influence
            if resolution.resample_indices is not None:
                X_train_prep = X_train_prep[resolution.resample_indices]
                if y_train_prep is not None:
                    y_train_prep = y_train_prep[resolution.resample_indices]
                pipeline_cv_unavailable_reason = (
                    "fit influence resampled training rows, so pipeline fold indices "
                    "no longer align with X_train"
                )
            if resolution.sample_weight is not None:
                train_params['_sample_weight'] = resolution.sample_weight
            for warning in resolution.warnings:
                logger.warning("FitInfluencePolicy: %s", warning)
            fit_influence_manifest = manifest

        if use_pipeline_cv_for_aom and pipeline_cv_unavailable_reason is None:
            pipeline_fold_splitter = make_pipeline_fold_splitter(
                pipeline_folds,
                n_samples=int(X_train_prep.shape[0]),
                train_indices=train_indices,
                label=f"pipeline:{name}",
            )
            if pipeline_fold_splitter is not None:
                train_params['_pipeline_fold_splitter_for_aom'] = pipeline_fold_splitter
            else:
                pipeline_cv_unavailable_reason = (
                    "no usable pipeline folds were available for this training slice"
                )
        if use_pipeline_cv_for_aom:
            train_params['_pipeline_fold_unavailable_reason_for_aom'] = pipeline_cv_unavailable_reason

        if methods_role:
            if train_sample_ids is None:
                train_sample_ids, _ = self._get_partition_sample_indices(dataset, context, "train", include_augmented=True)
            fit_ids = np.asarray(train_sample_ids)
            if train_indices is not None:
                fit_ids = fit_ids[train_indices]
            if fit_influence is not None and resolution.resample_indices is not None:
                fit_ids = fit_ids[resolution.resample_indices]
            if len(fit_ids) != len(X_train_prep):
                raise ValueError("Methods fit row IDs do not align with the training matrix")
            fit_context = ExecutionContext(selector=context.selector, custom={
                **context.custom,
                "fit_inputs": model_config.get("fit_inputs", {}),
                "use_pipeline_folds_for_aom": pipeline_cv_policy,
                "_methods_sample_weight": train_params.pop("_sample_weight", None),
            })
            train_params["_methods_fit"] = (methods_dataset if methods_dataset is not None else dataset, fit_ids, fit_context)

        trained_model = self._train_model(
            model, X_train_prep, y_train_prep, X_val_prep, y_val_prep,
            **train_params
        )
        if fit_influence_manifest is not None:
            manifest_attr = "_nirs4all_fit_influence_manifest"
            with contextlib.suppress(Exception):
                setattr(trained_model, manifest_attr, fit_influence_manifest)
        return trained_model

    def _supports_fit_sample_weight(self, model: Any) -> bool:
        """Return whether this controller can pass sample_weight to model.fit()."""
        return False

    def _resolve_fit_influence_for_training(
        self,
        *,
        dataset: 'SpectroDataset',
        model_config: dict[str, Any],
        context: 'ExecutionContext',
        model: Any,
        X_train: Any,
        train_indices: Any = None,
        train_sample_ids: Sequence[int] | None = None,
    ) -> tuple[FitInfluenceResolution, dict[str, Any]] | None:
        """Resolve N7 fit influence for relation-materialised training rows.

        Legacy datasets without row-level ``physical_sample_id`` metadata are
        left untouched. Relation-materialised datasets get the default ``auto``
        policy unless a policy is present in the model config or context custom
        state.
        """
        n_rows = int(getattr(X_train, "shape", [0])[0])
        if n_rows == 0:
            return None
        available = getattr(dataset, "metadata_columns", ())
        if "physical_sample_id" not in available:
            return None
        if train_sample_ids is None:
            train_sample_ids, _ = self._get_partition_sample_indices(dataset, context, "train", include_augmented=True)
        fit_ids = np.asarray(train_sample_ids)
        if train_indices is not None:
            fit_ids = fit_ids[train_indices]
        if len(fit_ids) != n_rows:
            raise ValueError("Fit influence sample IDs do not align with the training matrix")
        origins = dataset._indexer.get_origins_for_samples(fit_ids.tolist())
        columns = ["physical_sample_id", "origin_sample_id", "unit_level", "representation"]
        metadata = dataset._metadata.get(np.asarray(origins, dtype=int), [c for c in columns if c in available]).to_dict(as_series=False)
        sample_ids = metadata.get("physical_sample_id")
        if not sample_ids:
            return None
        if not self._has_relation_fit_influence_context(dataset, context, metadata):
            return None
        policy = self._coerce_fit_influence_policy(self._find_fit_influence_policy(model_config, context))
        row_is_derived = self._fit_influence_derived_flags(metadata, sample_ids)
        resolution = resolve_fit_influence(
            sample_ids,
            policy=policy,
            backend_supports_sample_weight=self._supports_fit_sample_weight(model),
            row_is_derived=row_is_derived,
        )
        with contextlib.suppress(Exception):
            cast(Any, dataset)._relation_fit_influence_policy = resolution.policy.to_dict()
        manifest = resolution.to_manifest()
        manifest["source"] = "training_metadata.physical_sample_id"
        return resolution, manifest

    def _has_relation_fit_influence_context(
        self,
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        metadata: Mapping[str, list[Any]],
    ) -> bool:
        if getattr(dataset, "__dict__", {}).get("_relation_materialization_manifest") is not None:
            return True
        if context.custom.get("relation_replay_manifest") or context.custom.get("relation_materialization_manifest"):
            return True
        return "representation" in metadata

    def _fit_influence_derived_flags(
        self,
        metadata: Mapping[str, list[Any]],
        sample_ids: list[Any],
    ) -> list[bool] | None:
        origins = metadata.get("origin_sample_id")
        levels = metadata.get("unit_level")
        representations = metadata.get("representation")
        if origins is None and levels is None and representations is None:
            return None
        flags: list[bool] = []
        for idx, sample_id in enumerate(sample_ids):
            sample_text = str(sample_id)
            origin = origins[idx] if origins is not None and idx < len(origins) else sample_id
            level = str(levels[idx]).lower() if levels is not None and idx < len(levels) else ""
            representation = str(representations[idx]).lower() if representations is not None and idx < len(representations) else ""
            flags.append(
                (str(origin) not in ("", sample_text))
                or level == "combo"
                or representation == "cartesian_augmentation"
            )
        return flags

    def _find_fit_influence_policy(
        self,
        model_config: Mapping[str, Any],
        context: 'ExecutionContext',
    ) -> Any | None:
        train_params = model_config.get("train_params", {})
        candidates = (
            model_config.get("fit_influence"),
            train_params.get("fit_influence") if isinstance(train_params, Mapping) else None,
            context.custom.get("fit_influence_policy"),
            context.custom.get("fit_influence"),
        )
        for candidate in candidates:
            if candidate is not None:
                return candidate
        relation_manifest = context.custom.get("relation_replay_manifest") or context.custom.get("relation_materialization_manifest")
        if isinstance(relation_manifest, Mapping):
            return relation_manifest.get("fit_influence_policy")
        return None

    def _coerce_fit_influence_policy(self, value: Any | None) -> FitInfluencePolicy | str | None:
        if value is None or isinstance(value, (FitInfluencePolicy, str)):
            return value
        if isinstance(value, Mapping):
            return FitInfluencePolicy.from_dict(dict(value))
        raise TypeError("fit_influence must be a string, mapping, FitInfluencePolicy, or None.")

    def _assemble_prediction_result(
        self, dataset, context, runtime_context, identifiers, trained_model,
        X_train, y_train, X_val, y_val, X_test,
        y_train_unscaled, y_val_unscaled, y_test_unscaled,
        train_indices, val_indices, best_params, test_sample_ids, train_sample_ids=None
    ):
        """Run predictions with ``trained_model`` and build the prediction record.

        Generates scaled predictions (and class probabilities for classification),
        transforms to the unscaled space, computes partition scores and full
        metrics, normalizes sample indices, and assembles the prediction payload.

        Shared state: read-only over inputs. Returns
        ``(trained_model, model_id, val_score, model_name, prediction_data)``.
        """
        # As in training, fold replay must see the source axes before flattening.
        from nirs4all.pipeline.execution.preprocessing import FoldPreprocessedModel

        if isinstance(trained_model, FoldPreprocessedModel):
            X_train_prep, y_train_prep = X_train, y_train
            X_val_prep, y_val_prep = X_val, y_val
            X_test_prep = X_test
        else:
            X_train_prep, y_train_prep = self._prepare_data(X_train, y_train, context or {})
            X_val_prep, y_val_prep = self._prepare_data(X_val, y_val, context or {})
            X_test_prep, _ = self._prepare_data(X_test, None, context or {})

        # Generate predictions for all partitions with data (based on X, not y)
        predictions_scaled = {
            'train': self._predict_model(trained_model, X_train_prep) if X_train_prep.shape[0] > 0 else np.array([]),
            'val': self._predict_model(trained_model, X_val_prep) if X_val_prep.shape[0] > 0 else np.array([]),
            'test': self._predict_model(trained_model, X_test_prep) if X_test_prep.shape[0] > 0 else np.array([])
        }

        # === 4b. GENERATE PROBABILITIES FOR CLASSIFICATION ===
        is_classification = dataset.task_type and dataset.task_type.is_classification
        probabilities = {'train': None, 'val': None, 'test': None}
        if is_classification:
            probabilities = {
                'train': self._predict_proba_model(trained_model, X_train_prep) if X_train_prep.shape[0] > 0 else None,
                'val': self._predict_proba_model(trained_model, X_val_prep) if X_val_prep.shape[0] > 0 else None,
                'test': self._predict_proba_model(trained_model, X_test_prep) if X_test_prep.shape[0] > 0 else None
            }

        # === 5. TRANSFORM PREDICTIONS TO UNSCALED ===
        predictions_unscaled = {
            'train': self.prediction_transformer.transform_to_unscaled(predictions_scaled['train'], dataset, context),
            'val': self.prediction_transformer.transform_to_unscaled(predictions_scaled['val'], dataset, context),
            'test': self.prediction_transformer.transform_to_unscaled(predictions_scaled['test'], dataset, context)
        }

        # === 6. CALCULATE SCORES ===
        true_values = {
            'train': y_train_unscaled,
            'val': y_val_unscaled,
            'test': y_test_unscaled
        }

        partition_scores = self.score_calculator.calculate(
            true_values,
            predictions_unscaled,
            dataset.task_type
        )

        # Calculate full metrics for all partitions
        full_scores = {}
        for partition in ['train', 'val', 'test']:
            if len(true_values[partition]) > 0 and len(predictions_unscaled[partition]) > 0:
                full_scores[partition] = self._calculate_and_print_scores(
                    true_values[partition],
                    predictions_unscaled[partition],
                    dataset.task_type,
                    partition=partition,
                    model_name=identifiers.name,
                    show_detailed_scores=False  # (partition == 'test') # Only show detailed scores for test
                )
            else:
                full_scores[partition] = {}

        # === 7. NORMALIZE INDICES ===
        # In predict mode with no y, use X shape to determine sample counts
        n_samples = {
            'train': len(y_train_unscaled) if y_train_unscaled is not None and len(y_train_unscaled) > 0 else (len(y_train_prep) if y_train_prep is not None and len(y_train_prep) > 0 else X_train_prep.shape[0]),
            'val': len(y_val_unscaled) if y_val_unscaled is not None and len(y_val_unscaled) > 0 else (len(y_val_prep) if y_val_prep is not None and len(y_val_prep) > 0 else X_val_prep.shape[0]),
            'test': len(y_test_unscaled) if y_test_unscaled is not None and len(y_test_unscaled) > 0 else X_test_prep.shape[0]
        }

        # For test indices: use actual sample IDs if provided, otherwise use range
        test_indices_normalized = test_sample_ids if test_sample_ids is not None else self.index_normalizer.normalize(None, n_samples['test'])

        indices = {
            'train': self.index_normalizer.normalize(train_indices, n_samples['train']),
            'val': self.index_normalizer.normalize(val_indices, n_samples['val']),
            'test': test_indices_normalized
        }
        if train_sample_ids is not None:
            sample_ids = np.asarray(train_sample_ids)
            indices['train'] = sample_ids[indices['train']].tolist()
            if val_indices is not None:
                indices['val'] = sample_ids[indices['val']].tolist()
            elif test_sample_ids is not None:
                indices['val'] = list(test_sample_ids)[:n_samples['val']]

        # === 8. ASSEMBLE PREDICTION DATA ===
        scores_dict: dict[str, float | str | None] = {
            'train': partition_scores.train,
            'val': partition_scores.val,
            'test': partition_scores.test,
            'metric': partition_scores.metric
        }

        prediction_data = self.prediction_assembler.assemble(
            dataset=dataset,
            identifiers=identifiers,
            scores=scores_dict,
            predictions=predictions_unscaled,
            true_values=true_values,
            indices=indices,
            runner=runtime_context,
            X_shape=X_train.shape,
            best_params=best_params,
            context=context
        )
        prediction_data['branch_path'] = context.selector.branch_path or None
        if train_sample_ids is not None:
            prediction_data['partition_metadata'] = self._metadata_for_sample_ids(dataset, indices)

        # Add full scores to prediction data
        prediction_data['scores'] = full_scores

        # Add probabilities for classification tasks
        prediction_data['probabilities'] = probabilities
        fit_influence_manifest = getattr(trained_model, "_nirs4all_fit_influence_manifest", None)
        if fit_influence_manifest is not None:
            prediction_data["fit_influence_manifest"] = fit_influence_manifest

        return trained_model, identifiers.model_id, partition_scores.val, identifiers.name, prediction_data

    def _metadata_for_sample_ids(self, dataset, partition_ids):
        """Select metadata by stored sample identity, including augmented origins."""
        result = {}
        with contextlib.suppress(KeyError, AttributeError, ValueError, TypeError, IndexError):
            for partition, sample_ids in partition_ids.items():
                if not len(sample_ids):
                    continue
                origins = dataset._indexer.get_origins_for_samples(list(sample_ids))
                metadata = dataset._metadata.get(origins)
                if metadata is not None and len(metadata):
                    result[partition] = {column: metadata[column].to_list() for column in metadata.columns}
        return result

    def _should_capture_for_explanation(self, runtime_context, identifiers) -> bool:
        """Check if current model should be captured for SHAP explanation.

        Compares model name and step index with runner's target_model to determine
        if this is the model requiring explanation.

        Args:
            runtime_context: Runtime context with target_model info.
            identifiers: ModelIdentifiers with name and step_id.

        Returns:
            True if model should be captured for explanation, False otherwise.
        """
        target = runtime_context.target_model
        # Match on whatever identity the target carries. Dict/store sources
        # provide both step_idx and model_name; bundle sources identify the
        # target solely by its model step index (no model_name). Use .get()
        # consistently with the predict-mode skip logic above and require at
        # least one available identity field to match.
        target_step = target.get("step_idx")
        target_name = target.get("model_name")
        step_matches = target_step is None or str(target_step) == str(identifiers.step_id)
        name_matches = target_name is None or target_name == identifiers.name
        has_identity = target_step is not None or target_name is not None
        return has_identity and step_matches and name_matches

    def _print_prediction_summary(self, prediction_data, pred_id, mode):
        """Print formatted summary for a single prediction.

        Displays model name, metric, test/val scores, and fold information
        with appropriate directional indicators (↑ for metrics to maximize, ↓ to minimize).

        Args:
            prediction_data: Prediction dictionary with scores and metadata.
            pred_id: Unique prediction identifier.
            mode: Execution mode.
        """
        model_name = prediction_data['model_name']
        fold_id = prediction_data['fold_id']
        op_counter = prediction_data['op_counter']
        val_score = prediction_data['val_score']
        test_score = prediction_data['test_score']
        metric = prediction_data['metric']
        from nirs4all.core.logging.formatters import get_symbols
        from nirs4all.core.metrics import is_higher_better
        direction = get_symbols().direction(is_higher_better(metric))

        parts = [f"{model_name} {metric} {direction}"]
        if test_score is not None:
            parts.append(f"[test: {test_score:.4f}]")
        if val_score is not None:
            parts.append(f"[val: {val_score:.4f}]")
        summary = " ".join(parts) if len(parts) > 1 else parts[0]
        if fold_id not in [None, 'None', 'avg', 'w_avg']:
            summary += f", (fold: {fold_id}, id: {op_counter})"
        elif fold_id in ['avg', 'w_avg']:
            summary += f", ({fold_id}, id: {op_counter})"
        summary += f" - [{pred_id}]"
        logger.success(summary)

    def get_preferred_layout(self) -> str:
        """Get preferred data layout for the framework.

        Returns:
            Data layout string ('2d' for NumPy arrays, '3d' for TensorFlow, etc.).

        Note:
            Override in subclasses for framework-specific layouts.
        """
        return "2d"

    def get_effective_layout(self, step_info: Optional['ParsedStep'] = None) -> str:
        """Get effective data layout, respecting force_layout if specified.

        This method checks if the step configuration has a force_layout override.
        If not, it falls back to the controller's preferred layout.

        Args:
            step_info: ParsedStep containing potential force_layout override.

        Returns:
            Data layout string to use for this step.
        """
        if step_info is not None and hasattr(step_info, 'force_layout') and step_info.force_layout is not None:
            return step_info.force_layout
        return self.get_preferred_layout()

    def _calculate_and_print_scores(
        self,
        y_true: Any,
        y_pred: Any,
        task_type: TaskType,
        partition: str = "test",
        model_name: str = "model",
        show_detailed_scores: bool = True
    ) -> dict[str, float]:
        """Calculate evaluation scores and print formatted output.

        Args:
            y_true: True target values.
            y_pred: Predicted values.
            task_type: TaskType enum indicating regression or classification.
            partition: Partition name for display ('train', 'val', 'test').
            model_name: Model name for display.
            show_detailed_scores: Whether to print detailed score breakdown.

        Returns:
            Dictionary of metric names and scores.
        """
        # Get default metrics for the task type
        default_metrics = evaluator.get_default_metrics(task_type.value)

        # Calculate all default metrics
        scores_list = evaluator.eval_list(y_true, y_pred, default_metrics)
        scores = dict(zip(default_metrics, scores_list, strict=False))

        if scores and show_detailed_scores:
            score_str = ModelUtils.format_scores(scores)
            logger.info(f"{model_name} {partition} scores: {score_str}")
        return scores

    def _extract_model_config(self, step: Any, operator: Any = None) -> dict[str, Any]:
        """Extract and normalize model configuration from step or operator.

        Handles various configuration formats:
            - Dictionary with 'model' key
            - Dictionary with 'function'/'class'/'import' keys (serialized)
            - Direct model instance
            - Nested model dictionaries

        Args:
            step: Pipeline step configuration (dict or model instance).
            operator: Optional model operator instance.

        Returns:
            Normalized configuration dictionary with 'model_instance' or builder keys.
        """

        if operator is not None:
            # print(f"DEBUG operator branch taken")
            if isinstance(step, dict):
                config = step.copy()
                config['model_instance'] = operator

                # Preserve function/class keys from nested model structure for name extraction
                if 'model' in step and isinstance(step['model'], dict):
                    if 'function' in step['model']:
                        config['function'] = step['model']['function']
                    elif 'class' in step['model']:
                        config['class'] = step['model']['class']

                # print(f"DEBUG returning config (step is dict): {list(config.keys())}")
                return config
            else:
                # print(f"DEBUG returning model_instance wrapper")
                return {'model_instance': operator}

        if isinstance(step, dict):
            # If step is already a serialized format with 'function', 'class', or 'import',
            # pass it through as-is for ModelFactory
            if any(key in step for key in ('function', 'class', 'import')):
                # print(f"DEBUG returning step as-is: {step}")
                return step

            if 'model' in step:
                config = step.copy()
                model_obj = step['model']

                # Handle nested model format
                if isinstance(model_obj, dict):
                    if 'model' in model_obj:
                        config['model_instance'] = model_obj['model']
                        if 'name' in model_obj:
                            config['name'] = model_obj['name']
                    else:
                        config['model_instance'] = model_obj
                else:
                    config['model_instance'] = model_obj
                return config
            else:
                return {'model_instance': step}
        else:
            return {'model_instance': step}

    def _create_fold_averages(
        self,
        base_model_name, dataset, model_config, context, runtime_context, prediction_store, model_classname,
        folds_models, fold_val_indices, scores,
        X_train, X_test, y_train_unscaled, y_test_unscaled,
        mode="train", best_params=None, test_sample_ids=None, train_sample_ids=None
    ) -> tuple[dict, dict]:
        """Create simple and weighted fold-averaged predictions.

        Generates two averaged predictions:
            1. Simple average: Equal weight to all folds
            2. Weighted average: Weights based on validation scores

        For regression: Uses arithmetic mean of predictions.
        For classification: Uses soft voting (average probabilities, then argmax).
                           Falls back to hard voting if probabilities unavailable.

        Args:
            base_model_name: Base name for averaged models.
            dataset: SpectroDataset with task type and preprocessing info.
            model_config: Model configuration dictionary.
            context: Execution context.
            runtime_context: Runtime context.
            prediction_store: Predictions storage.
            model_classname: Model class name string.
            folds_models: List of (model_id, model, score) tuples from folds.
            fold_val_indices: List of validation indices for each fold.
            scores: List of validation scores for each fold.
            X_train: Training features (all folds).
            X_test: Test features.
            y_train_unscaled: Training targets (unscaled).
            y_test_unscaled: Test targets (unscaled).
            mode: Execution mode.
            best_params: Optional hyperparameters.
            test_sample_ids: List of actual sample IDs for test partition.

        Returns:
            Tuple of (avg_prediction_dict, weighted_avg_prediction_dict).
        """
        is_classification = dataset.task_type and dataset.task_type.is_classification

        # Prepare validation data — concatenated OOF true values from all folds
        y_val_unscaled = np.vstack([y_train_unscaled[val_idx] for val_idx in fold_val_indices])
        all_val_indices = np.hstack(fold_val_indices)

        # Calculate weights based on scores
        metric, higher_is_better = ModelUtils.get_best_score_metric(dataset.task_type)
        weights = self._get_fold_weights(scores, higher_is_better, mode, runtime_context)

        # Initialize probabilities (will be set for classification with soft voting)
        avg_probs: dict[str, np.ndarray | None] = {'train': None, 'val': None, 'test': None}
        w_avg_probs: dict[str, np.ndarray | None] = {'train': None, 'val': None, 'test': None}

        if is_classification:
            # Use classification-specific averaging (soft or hard voting)
            avg_preds, w_avg_preds, avg_probs, w_avg_probs = self._create_classification_fold_averages(
                folds_models, X_train, None, X_test, weights, mode,
                fold_val_indices=fold_val_indices,
            )
        else:
            # Use regression averaging (arithmetic mean)
            avg_preds, w_avg_preds = self._create_regression_fold_averages(
                folds_models, X_train, None, X_test, weights, dataset, context, mode,
                fold_val_indices=fold_val_indices,
            )

        # Calculate scores for averaged predictions.
        # Val predictions are now concatenated OOF predictions (unbiased),
        # so scores computed from them are true RMSECV — no override needed.
        true_values = {'train': y_train_unscaled, 'val': y_val_unscaled, 'test': y_test_unscaled}

        avg_scores = self.score_calculator.calculate(
            true_values, avg_preds, dataset.task_type
        ) if mode not in ("predict", "explain") else None

        w_avg_scores = self.score_calculator.calculate(
            true_values, w_avg_preds, dataset.task_type
        ) if mode not in ("predict", "explain") else None

        # Calculate full metrics for average predictions
        avg_full_scores = {}
        w_avg_full_scores = {}
        if mode not in ("predict", "explain"):
            for partition in ['train', 'val', 'test']:
                if len(true_values[partition]) > 0 and len(avg_preds[partition]) > 0:
                    avg_full_scores[partition] = self._calculate_and_print_scores(
                        true_values[partition],
                        avg_preds[partition],
                        dataset.task_type,
                        partition=partition,
                        model_name=f"{base_model_name}_avg",
                        show_detailed_scores=False
                    )
                else:
                    avg_full_scores[partition] = {}

                if len(true_values[partition]) > 0 and len(w_avg_preds[partition]) > 0:
                    w_avg_full_scores[partition] = self._calculate_and_print_scores(
                        true_values[partition],
                        w_avg_preds[partition],
                        dataset.task_type,
                        partition=partition,
                        model_name=f"{base_model_name}_w_avg",
                        show_detailed_scores=False
                    )
                else:
                    w_avg_full_scores[partition] = {}

        # Use prediction_assembler component to create prediction dicts
        avg_predictions = self._assemble_avg_prediction(
            dataset, runtime_context, context, base_model_name, model_classname,
            avg_preds, avg_scores, true_values, all_val_indices,
            "avg", best_params, mode, X_train.shape,
            test_sample_ids=test_sample_ids, train_sample_ids=train_sample_ids
        )
        avg_predictions['scores'] = avg_full_scores
        avg_predictions['probabilities'] = avg_probs

        w_avg_predictions = self._assemble_avg_prediction(
            dataset, runtime_context, context, base_model_name, model_classname,
            w_avg_preds, w_avg_scores, true_values, all_val_indices,
            "w_avg", best_params, mode, X_train.shape, weights,
            test_sample_ids=test_sample_ids, train_sample_ids=train_sample_ids
        )
        w_avg_predictions['scores'] = w_avg_full_scores
        w_avg_predictions['probabilities'] = w_avg_probs

        return avg_predictions, w_avg_predictions

    def _create_regression_fold_averages(
        self,
        folds_models, X_train, X_val, X_test, weights, dataset, context, mode,
        fold_val_indices=None,
    ) -> tuple[dict, dict]:
        """Create fold-averaged predictions for regression using arithmetic mean.

        For the validation partition, uses concatenated OOF predictions (each
        fold model predicts only on its own fold's validation samples) to
        produce unbiased RMSECV scores.  Train and test partitions use the
        standard averaged predictions across all fold models.

        Args:
            folds_models: List of (model_id, model, score) tuples.
            X_train, X_val, X_test: Feature arrays for each partition.
            weights: Fold weights for weighted averaging.
            dataset: SpectroDataset for prediction transformation.
            context: Execution context.
            mode: Execution mode.
            fold_val_indices: List of validation index arrays for each fold.
                Required for OOF prediction construction.

        Returns:
            Tuple of (simple_avg_preds, weighted_avg_preds) dictionaries.
        """
        all_train_preds = []
        all_test_preds = []

        # OOF predictions for val: each fold model predicts only on its own
        # fold's validation samples (unbiased).
        oof_val_preds = []

        for fold_idx, (_, fold_model, _) in enumerate(folds_models):
            # Train and test: each model predicts on the full set (for averaging)
            train_scaled = self._predict_model(fold_model, X_train) if X_train.shape[0] > 0 else np.array([])
            test_scaled = self._predict_model(fold_model, X_test) if X_test.shape[0] > 0 else np.array([])

            train_unscaled = self.prediction_transformer.transform_to_unscaled(train_scaled, dataset, context)
            test_unscaled = self.prediction_transformer.transform_to_unscaled(test_scaled, dataset, context)

            all_train_preds.append(train_unscaled)
            all_test_preds.append(test_unscaled)

            # Val: predict only on this fold's own validation samples (OOF)
            if mode not in ("predict", "explain") and fold_val_indices is not None:
                X_val_fold = X_train[fold_val_indices[fold_idx]]
                if X_val_fold.shape[0] > 0:
                    val_scaled = self._predict_model(fold_model, X_val_fold)
                    val_unscaled = self.prediction_transformer.transform_to_unscaled(val_scaled, dataset, context)
                    oof_val_preds.append(val_unscaled)

        # Concatenated OOF predictions (true RMSECV)
        oof_val = np.concatenate(oof_val_preds) if oof_val_preds else np.array([])

        # Simple average (train/test averaged across fold models, val = OOF concat)
        avg_preds = {
            'train': np.mean(all_train_preds, axis=0),
            'val': oof_val if mode not in ("predict", "explain") else np.array([]),
            'test': np.mean(all_test_preds, axis=0)
        }

        # Weighted average (train/test weighted, val = same OOF concat)
        w_avg_preds = {
            'train': np.sum([w * p for w, p in zip(weights, all_train_preds, strict=False)], axis=0),
            'val': oof_val if mode not in ("predict", "explain") else np.array([]),
            'test': np.sum([w * p for w, p in zip(weights, all_test_preds, strict=False)], axis=0)
        }

        return avg_preds, w_avg_preds

    def _create_classification_fold_averages(
        self,
        folds_models, X_train, X_val, X_test, weights, mode,
        fold_val_indices=None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray | None], dict[str, np.ndarray | None]]:
        """Create fold-averaged predictions for classification using soft voting.

        Uses probability averaging (soft voting) when probabilities are available,
        otherwise falls back to hard voting (majority vote).

        For the validation partition, uses concatenated OOF predictions (each
        fold model predicts only on its own fold's validation samples) to
        produce unbiased scores.  Train and test use voted predictions.

        Args:
            folds_models: List of (model_id, model, score) tuples.
            X_train, X_val, X_test: Feature arrays for each partition.
            weights: Fold weights for weighted voting.
            mode: Execution mode.
            fold_val_indices: List of validation index arrays for each fold.
                Required for OOF prediction construction.

        Returns:
            Tuple of (simple_avg_preds, weighted_avg_preds) dictionaries.
        """
        # Collect probabilities or class predictions from all folds
        all_train_probs = []
        all_test_probs = []
        all_train_preds = []
        all_test_preds = []
        use_soft_voting = True

        # OOF predictions for val: each fold model on its own val set only
        oof_val_preds = []
        oof_val_probs = []

        for fold_idx, (_, fold_model, _) in enumerate(folds_models):
            # Try to get probabilities first
            train_probs = self._predict_proba_model(fold_model, X_train) if X_train.shape[0] > 0 else None
            test_probs = self._predict_proba_model(fold_model, X_test) if X_test.shape[0] > 0 else None

            if train_probs is None or test_probs is None:
                # Model doesn't support probabilities, use hard voting
                use_soft_voting = False
                all_train_preds.append(
                    self._predict_model(fold_model, X_train) if X_train.shape[0] > 0 else np.array([])
                )
                all_test_preds.append(
                    self._predict_model(fold_model, X_test) if X_test.shape[0] > 0 else np.array([])
                )
                # OOF val predictions (class predictions)
                if mode not in ("predict", "explain") and fold_val_indices is not None:
                    X_val_fold = X_train[fold_val_indices[fold_idx]]
                    if X_val_fold.shape[0] > 0:
                        oof_val_preds.append(self._predict_model(fold_model, X_val_fold))
            else:
                all_train_probs.append(train_probs)
                all_test_probs.append(test_probs)
                # Also collect class predictions for potential fallback
                all_train_preds.append(
                    self._predict_model(fold_model, X_train) if X_train.shape[0] > 0 else np.array([])
                )
                all_test_preds.append(
                    self._predict_model(fold_model, X_test) if X_test.shape[0] > 0 else np.array([])
                )
                # OOF val predictions (probabilities + class predictions)
                if mode not in ("predict", "explain") and fold_val_indices is not None:
                    X_val_fold = X_train[fold_val_indices[fold_idx]]
                    if X_val_fold.shape[0] > 0:
                        fold_val_probs = self._predict_proba_model(fold_model, X_val_fold)
                        fold_val_pred = self._predict_model(fold_model, X_val_fold)
                        oof_val_preds.append(fold_val_pred)
                        if fold_val_probs is not None:
                            oof_val_probs.append(fold_val_probs)

        # Concatenated OOF val predictions
        oof_val = np.concatenate(oof_val_preds) if oof_val_preds else np.array([])
        if oof_val_probs:
            # Align probability arrays to the same number of columns (classes)
            # Different folds may see different numbers of classes
            max_classes = max(p.shape[1] for p in oof_val_probs)
            aligned = []
            for p in oof_val_probs:
                if p.shape[1] < max_classes:
                    padding = np.zeros((p.shape[0], max_classes - p.shape[1]), dtype=p.dtype)
                    p = np.hstack([p, padding])
                aligned.append(p)
            oof_val_prob = np.vstack(aligned)
        else:
            oof_val_prob = None

        if use_soft_voting and all_train_probs:
            # Soft voting for train and test
            avg_preds, avg_probs = self._soft_vote_partitions(
                all_train_probs, [], all_test_probs,
                weights=None, mode=mode, use_confidence_weighting=False
            )
            w_avg_preds, w_avg_probs = self._soft_vote_partitions(
                all_train_probs, [], all_test_probs,
                weights=weights, mode=mode, use_confidence_weighting=True
            )
            # Override val with OOF predictions
            avg_preds['val'] = oof_val
            w_avg_preds['val'] = oof_val
            avg_probs['val'] = oof_val_prob
            w_avg_probs['val'] = oof_val_prob
        else:
            # Hard voting for train and test
            avg_preds = self._hard_vote_partitions(
                all_train_preds, [], all_test_preds, weights=None, mode=mode
            )
            w_avg_preds = self._hard_vote_partitions(
                all_train_preds, [], all_test_preds, weights=weights, mode=mode
            )
            # Override val with OOF predictions
            avg_preds['val'] = oof_val
            w_avg_preds['val'] = oof_val
            # No probabilities for hard voting
            avg_probs = {'train': None, 'val': None, 'test': None}
            w_avg_probs = {'train': None, 'val': None, 'test': None}

        return avg_preds, w_avg_preds, avg_probs, w_avg_probs

    def _soft_vote_partitions(
        self,
        all_train_probs, all_val_probs, all_test_probs, weights, mode,
        use_confidence_weighting: bool = False
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray | None]]:
        """Apply soft voting to each partition.

        Args:
            all_*_probs: Lists of probability arrays from each fold.
            weights: Optional fold weights.
            mode: Execution mode.
            use_confidence_weighting: If True, weight by prediction confidence.

        Returns:
            Tuple of:
                - predictions: Dictionary with class predictions for each partition.
                - probabilities: Dictionary with averaged probabilities for each partition.
        """
        predictions: dict[str, np.ndarray] = {}
        probabilities: dict[str, np.ndarray | None] = {}

        # Train partition
        if all_train_probs and all_train_probs[0].size > 0:
            predictions['train'], probabilities['train'] = EnsembleUtils.compute_soft_voting_average(
                all_train_probs, weights, use_confidence_weighting
            )
        else:
            predictions['train'] = np.array([])
            probabilities['train'] = None

        # Validation partition
        if mode not in ("predict", "explain") and all_val_probs and all_val_probs[0].size > 0:
            predictions['val'], probabilities['val'] = EnsembleUtils.compute_soft_voting_average(
                all_val_probs, weights, use_confidence_weighting
            )
        else:
            predictions['val'] = np.array([])
            probabilities['val'] = None

        # Test partition
        if all_test_probs and all_test_probs[0].size > 0:
            predictions['test'], probabilities['test'] = EnsembleUtils.compute_soft_voting_average(
                all_test_probs, weights, use_confidence_weighting
            )
        else:
            predictions['test'] = np.array([])
            probabilities['test'] = None

        return predictions, probabilities

    def _hard_vote_partitions(
        self,
        all_train_preds, all_val_preds, all_test_preds, weights, mode
    ) -> dict[str, np.ndarray]:
        """Apply hard voting (majority vote) to each partition.

        Args:
            all_*_preds: Lists of class prediction arrays from each fold.
            weights: Optional fold weights.
            mode: Execution mode.

        Returns:
            Dictionary with voted predictions for each partition.
        """
        result = {}

        # Train partition
        if all_train_preds and all_train_preds[0].size > 0:
            result['train'] = EnsembleUtils.compute_hard_voting(all_train_preds, weights)
        else:
            result['train'] = np.array([])

        # Validation partition
        if mode not in ("predict", "explain") and all_val_preds and all_val_preds[0].size > 0:
            result['val'] = EnsembleUtils.compute_hard_voting(all_val_preds, weights)
        else:
            result['val'] = np.array([])

        # Test partition
        if all_test_preds and all_test_preds[0].size > 0:
            result['test'] = EnsembleUtils.compute_hard_voting(all_test_preds, weights)
        else:
            result['test'] = np.array([])

        return result

    def _get_fold_weights(self, scores, higher_is_better, mode, runtime_context):
        """Calculate weights for fold averaging based on validation scores.

        In prediction/explain modes, restores weights from target model if available.
        Otherwise, computes weights using EnsembleUtils._scores_to_weights().

        Args:
            scores: Array of validation scores for each fold.
            higher_is_better: Whether higher scores are better (True for R², False for RMSE).
            mode: Execution mode.
            runtime_context: Runtime context with target_model info.

        Returns:
            NumPy array of normalized weights summing to 1.0.
        """
        scores = np.asarray(scores, dtype=float)

        if mode in ("predict", "explain") and runtime_context.target_model and "weights" in runtime_context.target_model:
            weights_from_model = runtime_context.target_model["weights"]
            # Check if weights exist and are not None/empty
            if weights_from_model is not None:
                if isinstance(weights_from_model, str):
                    import json
                    return np.array(json.loads(weights_from_model), dtype=float)
                elif isinstance(weights_from_model, (list, np.ndarray)):
                    weights_array = np.asarray(weights_from_model, dtype=float)
                    if len(weights_array) > 0:
                        return weights_array

        if np.all(np.isnan(scores)):
            return np.ones(len(scores), dtype=float) / len(scores)

        return EnsembleUtils._scores_to_weights(scores, higher_is_better=higher_is_better)

    def _assemble_avg_prediction(self, dataset, runner, context, model_name, model_classname,
                                  predictions, scores, true_values, val_indices, fold_id, best_params, mode, X_shape, weights=None,
                                  test_sample_ids=None, train_sample_ids=None):
        """Assemble prediction dictionary for averaged model.

        Creates a complete prediction record with all metadata, scores, and partition data
        for simple or weighted averaged predictions.

        Args:
            dataset: SpectroDataset with name and preprocessing info.
            runner: PipelineRunner with pipeline metadata.
            context: Execution context with step_id.
            model_name: Base model name.
            model_classname: Model class name string.
            predictions: Dict of {partition: predictions_array}.
            scores: PartitionScores object with train/val/test scores.
            true_values: Dict of {partition: true_values_array}.
            val_indices: Validation sample indices.
            fold_id: Fold identifier ('avg' or 'w_avg').
            best_params: Optional hyperparameters dictionary.
            mode: Execution mode.
            X_shape: Shape of input features (for n_features).
            weights: Optional array of fold weights.
            test_sample_ids: List of actual sample IDs for test partition.

        Returns:
            Dictionary ready for prediction storage with all required fields.
        """
        op_counter = runner.next_op()

        # Build partitions with actual sample IDs (not range indices)
        # For test: use test_sample_ids if provided, otherwise fallback to range
        test_indices = test_sample_ids if test_sample_ids is not None else list(range(len(true_values['test'])))
        train_ids = list(train_sample_ids) if train_sample_ids is not None else list(range(len(true_values['train'])))
        val_ids = np.asarray(train_ids)[val_indices].tolist() if train_sample_ids is not None else val_indices.tolist()

        partitions = [
            ("train", train_ids, true_values['train'], predictions['train'])
        ]
        if mode not in ("predict", "explain"):
            partitions.append(("val", val_ids, true_values['val'], predictions['val']))
        partitions.append(("test", test_indices, true_values['test'], predictions['test']))

        # Extract metadata for each partition
        # Note: For 'val' partition in CV, samples come from train partition
        # so we use train metadata with val_indices to select the right rows
        partition_metadata = {}

        # Cache train metadata since val samples come from train
        train_meta_df = None
        with contextlib.suppress(KeyError, AttributeError, ValueError, TypeError):
            train_meta_df = dataset.metadata({"partition": "train"})

        for partition_name in ['train', 'val', 'test']:
            if partition_name in predictions:
                try:
                    pred_len = len(predictions[partition_name])

                    if partition_name == 'val':
                        # Validation samples are from train partition - use val_indices
                        meta_df = train_meta_df
                        indices_to_use = val_indices.tolist() if hasattr(val_indices, 'tolist') else list(val_indices)
                    elif partition_name == 'train':
                        meta_df = train_meta_df
                        indices_to_use = None  # Use all rows
                    else:  # test
                        meta_df = dataset.metadata({"partition": partition_name})
                        indices_to_use = None  # Use all rows

                    if meta_df is not None and len(meta_df) > 0:
                        metadata_dict = {}
                        for col in meta_df.columns:
                            col_data = meta_df[col].to_numpy()

                            if indices_to_use is not None:
                                # Select specific rows for validation
                                if len(indices_to_use) > 0 and max(indices_to_use) < len(col_data):
                                    selected_data = col_data[indices_to_use]
                                    if len(selected_data) == pred_len:
                                        metadata_dict[col] = selected_data.tolist()
                            else:
                                # Direct match for train/test
                                if len(col_data) == pred_len:
                                    metadata_dict[col] = col_data.tolist()

                        if metadata_dict:
                            partition_metadata[partition_name] = metadata_dict
                except (KeyError, AttributeError, ValueError, TypeError, IndexError):
                    pass

        if train_sample_ids is not None:
            partition_metadata = self._metadata_for_sample_ids(dataset, {name: ids for name, ids, _, _ in partitions})

        # Get trace_id from runtime context (Phase 2)
        trace_id = runner.get_trace_id() if hasattr(runner, 'get_trace_id') else None

        result = {
            'dataset_name': dataset.name,
            'dataset_path': dataset.name,
            'config_name': getattr(runner, 'pipeline_name', None) or "unknown",
            'config_path': f"{dataset.name}/{getattr(runner, 'pipeline_name', None) or 'unknown'}",
            'pipeline_uid': getattr(runner, 'pipeline_uid', None),
            'trace_id': trace_id,  # Phase 2: Link to execution trace
            'step_idx': context.state.step_number,  # Use step_number (int) not step_id (str)
            'op_counter': op_counter,
            'model_name': model_name,
            'model_classname': str(model_classname),
            'model_path': "",
            'fold_id': fold_id,
            'val_score': scores.val if scores else None,
            'test_score': scores.test if scores else None,
            'train_score': scores.train if scores else None,
            'metric': scores.metric if scores else ModelUtils.get_best_score_metric(dataset.task_type)[0],
            'task_type': dataset.task_type,
            'target_processing': context.state.y_processing,  # Track which target processing was used
            'n_features': X_shape[1] if len(X_shape) > 1 else 1,
            'preprocessings': dataset.short_preprocessings_str(),
            'partitions': partitions,
            'partition_metadata': partition_metadata,
            'best_params': best_params if best_params else {},
            'optimization_summary': context.custom.get('optimization_summary', {}),
            'branch_id': getattr(context.selector, 'branch_id', None),
            'branch_path': getattr(context.selector, 'branch_path', None) or None,
            'branch_name': getattr(context.selector, 'branch_name', None) or "",
        }

        # Add outlier exclusion info if available (from outlier_excluder branches)
        exclusion_info = context.custom.get('exclusion_info', {})
        if exclusion_info:
            result['exclusion_count'] = exclusion_info.get('n_excluded', 0)
            result['exclusion_rate'] = exclusion_info.get('exclusion_rate', 0.0)

        if weights is not None:
            result['weights'] = weights.tolist()

        return result

    def _add_all_predictions(self, prediction_store, all_predictions, weights, mode="train"):
        """Add all predictions to storage and print summaries.

        Iterates through prediction records, adds each partition to the store,
        and prints formatted summaries in train mode.

        Args:
            prediction_store: Predictions storage instance.
            all_predictions: List of prediction dictionaries.
            weights: Optional array of fold weights (applied to all predictions).
            mode: Execution mode ('train', 'finetune', 'predict', 'explain').
        """
        for _idx, prediction_data in enumerate(all_predictions):
            if not prediction_data:
                continue

            partitions = prediction_data.get('partitions', [])
            probabilities = prediction_data.get('probabilities', {})
            partition_metadata = prediction_data.get('partition_metadata', {})

            # Add each partition's predictions
            pred_id = None
            for partition_name, indices, y_true_part, y_pred_part in partitions:
                if len(indices) == 0:
                    continue

                # Get probabilities for this partition if available
                y_proba_part = probabilities.get(partition_name) if probabilities else None

                # Get metadata for this partition (for aggregation support)
                metadata = partition_metadata.get(partition_name, {})

                pred_id = prediction_store.add_prediction(
                    dataset_name=prediction_data['dataset_name'],
                    dataset_path=prediction_data['dataset_path'],
                    config_name=prediction_data['config_name'],
                    config_path=prediction_data['config_path'],
                    pipeline_uid=prediction_data.get('pipeline_uid'),
                    step_idx=prediction_data['step_idx'],
                    op_counter=prediction_data['op_counter'],
                    model_name=prediction_data['model_name'],
                    model_classname=prediction_data['model_classname'],
                    model_path=prediction_data['model_path'],
                    fold_id=prediction_data['fold_id'],
                    sample_indices=indices,
                    weights=weights,
                    metadata=metadata,
                    partition=partition_name,
                    y_true=y_true_part,
                    y_pred=y_pred_part,
                    y_proba=y_proba_part,
                    val_score=prediction_data['val_score'],
                    test_score=prediction_data['test_score'],
                    train_score=prediction_data['train_score'],
                    metric=prediction_data['metric'],
                    task_type=prediction_data['task_type'],
                    n_samples=len(y_true_part),
                    n_features=prediction_data['n_features'],
                    preprocessings=prediction_data['preprocessings'],
                    best_params=prediction_data['best_params'],
                    scores=prediction_data.get('scores', {}),
                    branch_id=prediction_data.get('branch_id'),
                    branch_path=prediction_data.get('branch_path'),
                    branch_name=prediction_data.get('branch_name'),
                    exclusion_count=prediction_data.get('exclusion_count'),
                    exclusion_rate=prediction_data.get('exclusion_rate'),
                    model_artifact_id=prediction_data.get('model_artifact_id'),
                    trace_id=prediction_data.get('trace_id'),
                    target_processing=prediction_data.get('target_processing', ''),
                )

            # Print summary (only once per model)
            if pred_id and mode not in ("predict", "explain"):
                self._print_prediction_summary(prediction_data, pred_id, mode)

    def _persist_model(
        self,
        runtime_context: 'RuntimeContext',
        model: Any,
        model_id: str,
        branch_id: int | None = None,
        branch_name: str | None = None,
        branch_path: list[int] | None = None,
        fold_id: int | None = None,
        params: dict[str, Any] | None = None,
        custom_name: str | None = None
    ) -> 'ArtifactMeta | None':
        """Persist trained model to disk using registry or legacy saver.

        Uses artifact_registry.register_with_chain() for V3 chain-based identification,
        enabling complete execution path tracking for deterministic reload.

        Also records the artifact in the execution trace for deterministic replay.

        Args:
            runtime_context: Runtime context with saver/registry instances.
            model: Trained model to persist.
            model_id: Unique identifier for the model.
            branch_id: Optional branch identifier for branched pipelines.
            branch_name: Optional branch name for branched pipelines.
            branch_path: Optional list of branch indices for nested branching.
            fold_id: Optional fold identifier for CV artifacts.
            params: Optional model parameters for inspection.
            custom_name: User-defined name for the model (e.g., "Q5_PLS_10").

        Returns:
            ArtifactMeta or ArtifactRecord with persistence metadata.
        """
        # Detect framework hint from model type
        model_type = type(model).__module__
        if 'sklearn' in model_type:
            format_hint = 'sklearn'
        elif 'tensorflow' in model_type or 'keras' in model_type:
            format_hint = 'tensorflow'
        elif 'torch' in model_type:
            format_hint = 'pytorch'
        elif 'xgboost' in model_type:
            format_hint = 'xgboost'
        elif 'catboost' in model_type:
            format_hint = 'catboost'
        elif 'lightgbm' in model_type:
            format_hint = 'lightgbm'
        else:
            format_hint = None  # Let serializer auto-detect

        # Use artifact registry if available (V3 system)
        if runtime_context.artifact_registry is not None:
            registry = runtime_context.artifact_registry
            pipeline_id = getattr(runtime_context, "pipeline_uid", None) or runtime_context.pipeline_name or "unknown"
            step_index = runtime_context.step_number

            # Use branch_path or convert branch_id to branch_path
            bp = branch_path or ([branch_id] if branch_id is not None else [])

            # Use substep_number as substep_index when in a subpipeline
            substep_index = runtime_context.substep_number if runtime_context.substep_number >= 0 else None

            # V3: Build operator chain for this artifact
            from nirs4all.pipeline.storage.artifacts.operator_chain import OperatorChain, OperatorNode

            # Get the current chain from trace recorder or build new one
            current_chain = runtime_context.trace_recorder.current_chain() if runtime_context.trace_recorder is not None else OperatorChain(pipeline_id=pipeline_id)

            # Create node for this model
            model_node = OperatorNode(
                step_index=step_index,
                operator_class=model.__class__.__name__,
                branch_path=bp,
                fold_id=fold_id,
                substep_index=substep_index,
                operator_name=custom_name,
            )

            # Build chain path for this artifact
            artifact_chain = current_chain.append(model_node)
            chain_path = artifact_chain.to_path()

            # Generate V3 artifact ID using chain
            artifact_id = registry.generate_id(chain_path, fold_id, pipeline_id)

            # Register artifact with V3 chain tracking
            record = registry.register(
                obj=model,
                artifact_id=artifact_id,
                artifact_type=ArtifactType.MODEL,
                params=params or {},
                format_hint=format_hint,
                custom_name=custom_name,
                chain_path=chain_path,
                source_index=None,  # Models don't have source_index
            )

            # Record artifact in execution trace with chain_path
            runtime_context.record_step_artifact(
                artifact_id=artifact_id,
                is_primary=(fold_id is None),  # Primary if not fold-specific
                fold_id=fold_id,
                chain_path=chain_path,
                branch_path=bp,
                metadata={"class_name": model.__class__.__name__, "custom_name": custom_name}
            )

            return record  # type: ignore[no-any-return]  # ArtifactRecord from untyped registry

        # No registry available - skip persistence (for unit tests)
        # In production, artifact_registry should always be set by the runner
        return None
