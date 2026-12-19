"""Framework-specific model primitives for scoped DAG tasks and fitted prediction."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.splitters.split import split_identities
from nirs4all.core import metrics as evaluator
from nirs4all.core.logging import get_logger
from nirs4all.core.task_type import TaskType
from nirs4all.data.fit_influence import FitInfluencePolicy, FitInfluenceResolution, resolve_fit_influence
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.config.context import ExecutionContext, ExecutionPhase
from nirs4all.pipeline.storage.artifacts.artifact_persistence import ArtifactMeta

from .utilities import ModelControllerUtils as ModelUtils

logger = get_logger(__name__)
import contextlib

from .pipeline_cv import is_aom_estimator, make_pipeline_fold_splitter, methods_fold_ids, pipeline_cv_policy_enabled, pipeline_cv_policy_required

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.data.types import Layout
    from nirs4all.pipeline.config.context import RuntimeContext
    from nirs4all.pipeline.steps.parser import ParsedStep


def _methods_fit_requirements(operator: Any) -> dict[str, str]:
    """Read the public role contract, including generic selector envelopes."""
    from nirs4all.pipeline.config.component_serialization import _selector_role

    requirements = getattr(operator, "fit_input_requirements", None)
    if callable(requirements):
        return dict(requirements())
    role = _selector_role(operator)
    return dict(role.input_requirements()) if role is not None else {}


def methods_metadata_column(dataset: "SpectroDataset", ids: Sequence[int], name: str, column: str) -> np.ndarray:
    """Transport a named metadata column in observation order through origin identity."""
    if column not in dataset.metadata_columns:
        raise ValueError(f"Methods fit input {name!r} refers to missing metadata column {column!r}")
    origins = dataset._indexer.get_origins_for_samples(list(ids))
    return np.asarray(dataset._metadata.get_column(column, np.asarray(origins, dtype=int)))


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
    from nirs4all.pipeline.config.component_serialization import _methods_descriptor

    requirements = _methods_fit_requirements(operator)
    declared = context.custom.get("fit_inputs", {})
    if not isinstance(declared, Mapping):
        raise ValueError("Methods fit_inputs must be a mapping")
    source = context.custom.get("_current_source_idx")
    processing = context.custom.get("_methods_processing")
    selected_sources = range(dataset.n_sources) if source is None else (source,)
    ids = [int(sample) for sample in fit_ids]
    method = type(operator).__name__

    descriptor = _methods_descriptor(operator)
    policy = context.custom.get("use_pipeline_folds_for_aom") if descriptor and descriptor["method_id"].startswith("aom_pop.") else None
    if declared.get("fold_ids") == "pipeline" or pipeline_cv_policy_required(policy):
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
                value = methods_metadata_column(dataset, ids, name, value)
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
            if need == "optional" and not pipeline_cv_policy_enabled(policy):
                continue
            if policy is not None and not pipeline_cv_policy_enabled(policy):
                raise ValueError(f"{method} requires fold_ids but pipeline folds are disabled")
            # A named validation fold addresses the original split. All other
            # consumers receive a dense partition of the current fit matrix.
            numbered = descriptor is not None and any(param["name"] == "validation_fold" for param in descriptor["params"])
            try:
                value = methods_fold_ids(dataset, ids, preserve_numbers=numbered)
            except ValueError as exc:
                if need == "required":
                    raise ValueError(f"{method} requires pipeline fold_ids: {exc}") from exc
        elif name == "sample_weight":
            value = context.custom.get("_methods_sample_weight")
        elif name == "X_target":
            target_partition = declared.get("target_partition")
            target_source = declared.get("target_source")
            if target_partition is not None:
                if target_partition in {"train", "test", "all", "val", "validation"}:
                    raise ValueError(f"{method} needs a separate target reference partition")
                target_ids = dataset._indexer.x_indices({"partition": target_partition}, include_augmented=False).tolist()
                protected = dataset._indexer.x_indices({"partition": ["train", "test", "val", "validation"]}, include_excluded=True)
                _, keys = split_identities(dataset, target_ids + ids + protected.tolist())
                if not set(keys[:len(target_ids)]).isdisjoint(keys[len(target_ids):]):
                    raise ValueError(f"{method} target reference partition overlaps fitting or evaluation samples")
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
    """Provide backend operations while DAG-ML owns scheduling and selection."""

    priority = 15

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
        mode: str,
        *,
        raw_folds: list[tuple[list[int], list[int]]] | None = None,
        train_sample_ids: Sequence[int] | None = None,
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
            mode: Current execution mode.
            raw_folds: Optional refit or tuning split in dataset sample IDs.
            train_sample_ids: Active sample IDs in training matrix order.

        Returns:
            List of (train_indices, val_indices) tuples with positional indices.
        """
        if raw_folds is None:
            raw_folds = dataset.folds

        if not raw_folds:
            return []

        # In predict/explain mode, folds are not used for training, just return as-is
        if mode in ("predict", "explain"):
            return raw_folds

        if train_sample_ids is None:
            train_sample_ids, _ = self._get_partition_sample_indices(dataset, context, mode, include_augmented=True)
        active_sample_ids = np.asarray(train_sample_ids)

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

        origins, keys = split_identities(dataset, active_sample_ids.tolist())
        children = np.flatnonzero(active_sample_ids != origins).tolist()
        remapped_folds = []
        for train_ids, val_ids in raw_folds:
            train_indices = [id_to_pos[sid] for sid in train_ids if sid in id_to_pos and sid not in excluded_sample_ids_set]
            val_indices = [id_to_pos[sid] for sid in val_ids if sid in id_to_pos]
            training_keys = {keys[i] for i in train_indices}
            if not training_keys.isdisjoint(keys[i] for i in val_indices):
                raise ValueError("Pipeline training and validation overlap on a physical sample")
            # Keep validation base-only. Never restore an excluded observation's
            # children just because another repetition was used for training.
            training_rows = set(train_ids) - excluded_sample_ids_set
            train_indices.extend(i for i in children if origins[i] in training_rows and keys[i] in training_keys)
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

        return self._remap_folds_to_positions(dataset, context, mode, raw_folds=raw_folds)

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
        """Reject standalone dispatch outside a DAG-ML execution scope."""
        raise NotImplementedError("Model steps require nirs4all.run with DAG-ML for fold scoping, selection and refit")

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
        pipeline_cv_policy = train_params.pop('use_pipeline_folds_for_aom', None)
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
