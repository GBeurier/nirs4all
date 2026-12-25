"""Preserve local split and fold-file execution for historical witnesses."""

from __future__ import annotations

import copy
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.splitters.fold_file_loader import is_fold_file
from nirs4all.controllers.splitters.split import CrossValidatorController as RegisteredCrossValidatorController
from nirs4all.controllers.splitters.split import ResolvedSplitGroups, _needs, _repetition_column, resolve_split_groups
from nirs4all.core.logging import get_logger
from nirs4all.operators.splitters import GroupedSplitterWrapper

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.steps.parser import ParsedStep

split_logger = get_logger(RegisteredCrossValidatorController.__module__)
fold_file_logger = get_logger(__name__)


def _group_info_parts(
    resolved_groups: ResolvedSplitGroups,
    repetition_column: str | None,
) -> list[str]:
    """Return filename-friendly group labels for the resolved configuration."""
    parts: list[str] = []

    if resolved_groups.uses_repetition and repetition_column:
        parts.append(f"rep-{repetition_column}")

    if isinstance(resolved_groups.group_by, str):
        parts.append(resolved_groups.group_by)
    elif resolved_groups.group_by:
        parts.extend(resolved_groups.group_by)

    return parts


class CrossValidatorController(RegisteredCrossValidatorController):
    """Historical execution for a registered splitter."""

    def execute(
        self,
        step_info: ParsedStep,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: RuntimeContext,
        source: int = -1,
        mode: str = "train",
        loaded_binaries: Any = None,
        prediction_store: Any = None
    ):
        """Run ``operator.split`` and store the resulting folds on *dataset*.

        * Smartly supplies ``y`` / ``groups`` only if required.
        * Extracts groups from metadata if specified.
        * Supports ``group_by`` parameter and dataset repetition for group-aware splitting.
        * Maps local indices back to the global index space.
        * Stores the list of folds into the dataset for subsequent steps.

        Parameters
        ----------
        step_info : ParsedStep
            Parsed step containing the operator and original step configuration.
        dataset : SpectroDataset
            The dataset to split.
        context : ExecutionContext
            Current execution context.
        runtime_context : RuntimeContext
            Runtime context with global settings.
        source : int
            Source index (-1 for combined sources).
        mode : str
            Execution mode ("train", "predict", or "explain").
        loaded_binaries : Any
            Pre-loaded binary data (not used).
        prediction_store : Any
            Store for predictions (not used).
        """
        from nirs4all.pipeline.execution.result import StepOutput

        op = step_info.operator
        aom_metadata_source = op

        # Extract grouping parameters from step dict
        group_by = None
        legacy_group = None
        ignore_repetition = False
        aggregation = "mean"
        y_aggregation = None

        if isinstance(step_info.original_step, dict):
            group_by = step_info.original_step.get("group_by")
            legacy_group = step_info.original_step.get("group")
            ignore_repetition = step_info.original_step.get("ignore_repetition", False)
            aggregation = step_info.original_step.get("aggregation", "mean")
            y_aggregation = step_info.original_step.get("y_aggregation")

        # In predict/explain mode, skip fold splitting entirely
        if mode == "predict" or mode == "explain":
            # Don't filter by partition - prediction data may be in "test" partition
            local_context = context.copy()
            local_context.selector.partition = None
            needs_y, _ = _needs(op)
            X_raw = dataset.x(local_context, layout="2d", concat_source=True)
            X = np.asarray(X_raw) if isinstance(X_raw, list) else X_raw
            n_samples = X.shape[0]

            # Build minimal kwargs for get_n_splits
            predict_kwargs: dict[str, Any] = {}
            if needs_y:
                predict_y = dataset.y(local_context)
                if predict_y is not None:
                    predict_kwargs["y"] = predict_y

            n_folds = op.get_n_splits(**predict_kwargs) if hasattr(op, "get_n_splits") else 1
            dataset.set_folds([(list(range(n_samples)), [])] * n_folds)
            return context, StepOutput()

        local_context = context.with_partition("train")
        resolved_groups = resolve_split_groups(
            dataset=dataset,
            splitter=op,
            group_by=group_by,
            legacy_group=legacy_group,
            ignore_repetition=ignore_repetition,
            context=local_context,
            include_augmented=False,
        )

        needs_y, _ = _needs(op)
        # IMPORTANT: Only split on base samples (exclude augmented) to prevent data leakage
        X_raw_train = dataset.x(local_context, layout="2d", concat_source=True, include_augmented=False)
        X = np.asarray(X_raw_train) if isinstance(X_raw_train, list) else X_raw_train

        # Get the actual sample IDs from the indexer - these will be used to store folds
        # with absolute sample IDs instead of positional indices, so folds remain valid
        # even if samples are excluded later by sample_filter
        base_sample_ids = dataset._indexer.x_indices(  # noqa: SLF001
            local_context.selector, include_augmented=False, include_excluded=False
        )

        groups = resolved_groups.effective_groups
        if groups is not None and len(groups) != X.shape[0]:
            raise ValueError(
                f"Effective groups array length ({len(groups)}) doesn't match X rows ({X.shape[0]})"
            )

        y: np.ndarray | None = None
        if needs_y or groups is not None:
            # Get y for splitters that need it, or for grouped wrapper/native grouped flow.
            y = dataset.y(local_context, include_augmented=False)

        # Wrap splitter with GroupedSplitterWrapper if groups exist and splitter
        # is NOT a native group splitter (e.g., GroupKFold, StratifiedGroupKFold)
        # Native group splitters handle groups directly via the groups parameter
        requires_wrapper = resolved_groups.requires_wrapper

        if requires_wrapper:
            split_logger.debug(
                f"Wrapping {op.__class__.__name__} with GroupedSplitterWrapper "
                f"(group handling: {resolved_groups.capability.group_handling})"
            )
            op = GroupedSplitterWrapper(
                splitter=op,
                aggregation=aggregation,
                y_aggregation=y_aggregation
            )

        # Build kwargs for split()
        kwargs: dict[str, Any] = {}
        if needs_y:
            if needs_y and y is None:
                raise ValueError(
                    f"{op.__class__.__name__} requires y but dataset.y returned None"
                )
            kwargs["y"] = y
        elif groups is not None and y is not None:
            kwargs["y"] = y
        if groups is not None:
            kwargs["groups"] = resolved_groups.capability.groups_for_split(groups)

        # Train mode: perform actual fold splitting
        folds = list(op.split(X, **kwargs))  # Convert to list to avoid iterator consumption

        # Convert positional indices to absolute sample IDs
        # This ensures folds remain valid even if samples are excluded later by sample_filter
        sample_id_folds = [
            (base_sample_ids[train_idx].tolist(), base_sample_ids[val_idx].tolist())
            for train_idx, val_idx in folds
        ]
        aom_pipeline_sample_id_folds = getattr(aom_metadata_source, "aom_pipeline_folds", None)
        aom_pipeline_splitter = getattr(aom_metadata_source, "aom_pipeline_splitter", None)
        if aom_pipeline_splitter is not None and hasattr(aom_pipeline_splitter, "split"):
            aux_op = copy.deepcopy(aom_pipeline_splitter)
            aux_resolved_groups = resolve_split_groups(
                dataset=dataset,
                splitter=aux_op,
                group_by=getattr(aom_metadata_source, "aom_group_by", None),
                legacy_group=getattr(aom_metadata_source, "aom_legacy_group", None),
                ignore_repetition=bool(getattr(aom_metadata_source, "aom_ignore_repetition", False)),
                context=local_context,
                include_augmented=False,
            )
            aux_groups = aux_resolved_groups.effective_groups
            if aux_groups is not None and len(aux_groups) != X.shape[0]:
                raise ValueError(
                    f"Effective groups array length ({len(aux_groups)}) doesn't match X rows ({X.shape[0]})"
                )
            aux_needs_y, _ = _needs(aux_op)
            aux_y: np.ndarray | None = None
            if aux_needs_y or aux_groups is not None:
                aux_y = dataset.y(local_context, include_augmented=False)
            if aux_resolved_groups.requires_wrapper:
                aux_op = GroupedSplitterWrapper(
                    splitter=aux_op,
                    aggregation=str(getattr(aom_metadata_source, "aom_aggregation", "mean")),
                    y_aggregation=getattr(aom_metadata_source, "aom_y_aggregation", None),
                )

            aux_kwargs: dict[str, Any] = {}
            if aux_needs_y:
                if aux_y is None:
                    raise ValueError(
                        f"{aux_op.__class__.__name__} requires y but dataset.y returned None"
                    )
                aux_kwargs["y"] = aux_y
            elif aux_groups is not None and aux_y is not None:
                aux_kwargs["y"] = aux_y
            if aux_groups is not None:
                aux_kwargs["groups"] = aux_resolved_groups.capability.groups_for_split(aux_groups)

            aux_folds = list(aux_op.split(X, **aux_kwargs))
            aom_pipeline_sample_id_folds = [
                (base_sample_ids[train_idx].tolist(), base_sample_ids[val_idx].tolist())
                for train_idx, val_idx in aux_folds
            ]

        # If no test partition exists and this is a single-fold split,
        # use the validation set as test partition (not as fold)
        # This is expected behavior for single-fold splitters (e.g., SPXYGroupFold with test_size)
        # which are designed to create train/test splits, not cross-validation folds
        X_test_raw = dataset.x({"partition": "test"})
        X_test = np.asarray(X_test_raw) if isinstance(X_test_raw, list) else X_test_raw
        if X_test.shape[0] == 0 and len(sample_id_folds) == 1:
            fold_1 = sample_id_folds[0]
            if len(fold_1[1]) > 0:  # Only if there are validation samples
                # Move validation samples to test partition using sample IDs
                dataset._indexer.update_by_indices(
                    fold_1[1], {"partition": "test"}
                )

                # Keep train sample IDs, clear validation (they're now in test partition)
                sample_id_folds = [(fold_1[0], [])]

        # Store the folds in the dataset (using sample IDs, not positional indices)
        dataset.set_folds(sample_id_folds)
        if aom_pipeline_sample_id_folds:
            object.__setattr__(dataset, "_nirs4all_aom_pipeline_folds", aom_pipeline_sample_id_folds)
        elif hasattr(dataset, "_nirs4all_aom_pipeline_folds"):
            delattr(dataset, "_nirs4all_aom_pipeline_folds")

        # Leakage warning: Check if groups are split across train/val folds
        # This only applies when groups exist and is a safety check
        if groups is not None and len(sample_id_folds) > 0:
            self._check_group_leakage(groups, folds, base_sample_ids, _repetition_column(dataset))

        # Generate binary output with fold information (using sample IDs)
        headers = [f"fold_{i}" for i in range(len(sample_id_folds))]
        binary = ",".join(headers).encode("utf-8") + b"\n"
        max_train_samples = max(len(train_idx) for train_idx, _ in sample_id_folds)

        for row_idx in range(max_train_samples):
            row_values = []
            for _fold_idx, (train_idx, _val_idx) in enumerate(sample_id_folds):
                if row_idx < len(train_idx):
                    row_values.append(str(train_idx[row_idx]))
                else:
                    row_values.append("")  # Empty cell if this fold has fewer samples
            binary += ",".join(row_values).encode("utf-8") + b"\n"

        base_splitter = op.splitter if requires_wrapper else op
        folds_name = f"folds_{base_splitter.__class__.__name__}"
        if groups is not None:
            group_info_parts = _group_info_parts(resolved_groups, _repetition_column(dataset))
            if group_info_parts:
                folds_name += f"_groups-{'+'.join(group_info_parts)}"
            if requires_wrapper and aggregation != "mean":
                folds_name += f"_{aggregation}"
        if hasattr(base_splitter, "random_state"):
            seed = base_splitter.random_state
            if seed is not None:
                folds_name += f"_seed{seed}"

        # Create StepOutput with the CSV
        step_output = StepOutput(
            outputs=[(binary, folds_name, "csv")]
        )

        return context, step_output

    def _check_group_leakage(
        self,
        groups: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]],
        base_sample_ids: np.ndarray,
        repetition_col: str | None = None,
    ) -> None:
        """Check for group leakage across train/val splits and issue warning if detected.

        Group leakage occurs when the same group (e.g., same physical sample)
        appears in both training and validation sets within a fold. This can
        happen if the splitter doesn't properly respect groups.

        Parameters
        ----------
        groups : np.ndarray
            Array of group labels (one per sample).
        folds : list of (train_idx, val_idx) tuples
            The fold indices (positional, not sample IDs).
        base_sample_ids : np.ndarray
            Array mapping positional indices to sample IDs.
        repetition_col : str, optional
            Name of repetition column for warning message.
        """
        leaked_folds = []

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            if len(val_idx) == 0:
                continue

            # Get groups for train and val samples
            train_groups = set(groups[train_idx])
            val_groups = set(groups[val_idx])

            # Check for overlap
            overlap = train_groups & val_groups
            if overlap:
                leaked_folds.append((fold_idx, len(overlap)))

        if leaked_folds:
            col_name = repetition_col or "grouping column"
            fold_info = ", ".join(f"fold {f}: {n} groups" for f, n in leaked_folds[:3])
            if len(leaked_folds) > 3:
                fold_info += f", ... ({len(leaked_folds)} folds total)"

            warnings.warn(
                f"⚠️ Group leakage detected: same groups appear in both train and validation sets.\n"
                f"   Affected folds: {fold_info}\n"
                f"   This may indicate that the splitter is not respecting {col_name} grouping.\n"
                f"   Consider using a group-aware splitter (GroupKFold, StratifiedGroupKFold) "
                f"or check your grouping configuration.",
                UserWarning,
                stacklevel=3,
            )


class FoldFileLoaderController(OperatorController):
    """Historical execution of a fold-file step."""

    priority = 9  # Before CrossValidatorController (10), which takes every other split step.

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        return keyword == "split" and is_fold_file(operator)

    @classmethod
    def use_multi_source(cls) -> bool:
        return False

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        return True

    def execute(
        self,
        step_info: ParsedStep,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: RuntimeContext,
        source: int = -1,
        mode: str = "train",
        loaded_binaries: Any = None,
        prediction_store: Any = None
    ) -> tuple[ExecutionContext, Any]:
        """Load folds from file and set them on the dataset.

        Args:
            step_info: Parsed step containing the file path.
            dataset: Dataset to set folds on.
            context: Current execution context.
            runtime_context: Runtime context with global settings.
            source: Source index (unused).
            mode: Execution mode ("train" or "predict").
            loaded_binaries: Pre-loaded binaries (unused).
            prediction_store: Prediction store (unused).

        Returns:
            Tuple of (context, StepOutput).
        """
        from nirs4all.pipeline.execution.result import StepOutput

        if mode in ("predict", "explain"):
            # Replay uses saved models; the original training IDs/file are irrelevant.
            provider = runtime_context.artifact_provider
            target_step = (runtime_context.target_model or {}).get("step_idx")
            fold_artifacts = provider.get_fold_artifacts(int(target_step), branch_path=context.selector.branch_path) if provider is not None and target_step is not None else []
            sample_ids = dataset._indexer.x_indices(context.with_partition(None).selector, include_augmented=False, include_excluded=False).tolist()
            dataset.set_folds([(sample_ids, []) for _ in range(len(fold_artifacts) or 1)])
            return context, StepOutput()

        file_path = step_info.operator

        fold_file_logger.info(f"Loading folds from file: {file_path}")

        # Parse the fold file
        from nirs4all_io import parse_fold_file

        try:
            folds = parse_fold_file(file_path)
        except Exception as e:
            raise ValueError(f"Failed to parse fold file '{file_path}': {e}") from e

        if not folds:
            raise ValueError(f"No folds found in file: {file_path}")

        fold_file_logger.info(f"Loaded {len(folds)} folds from {file_path}")

        # Get current dataset sample IDs for validation
        local_context = context.with_partition("train")
        base_sample_ids = dataset._indexer.x_indices(
            local_context.selector, include_augmented=False, include_excluded=False
        )
        base_sample_ids_set = set(base_sample_ids.tolist())

        # Validate that fold sample IDs exist in the dataset
        all_fold_ids = set()
        for train_ids, val_ids in folds:
            all_fold_ids.update(train_ids)
            all_fold_ids.update(val_ids)

        missing_ids = all_fold_ids - base_sample_ids_set
        if missing_ids:
            # Check if this is a mismatch warning or error
            if len(missing_ids) > len(all_fold_ids) * 0.1:  # More than 10% missing
                raise ValueError(
                    f"Fold file contains {len(missing_ids)} sample IDs not in dataset. "
                    f"Sample IDs in dataset: {len(base_sample_ids_set)}. "
                    f"Missing IDs (first 10): {sorted(missing_ids)[:10]}"
                )
            else:
                fold_file_logger.warning(
                    f"Fold file contains {len(missing_ids)} sample IDs not in current dataset. "
                    f"These will be filtered out."
                )
                # Filter out missing IDs from folds
                folds = [
                    (
                        [i for i in train_ids if i in base_sample_ids_set],
                        [i for i in val_ids if i in base_sample_ids_set]
                    )
                    for train_ids, val_ids in folds
                ]

        # Handle single-fold case: check if should create train/test split
        test_data = dataset.x({"partition": "test"})
        if isinstance(test_data, list):
            test_size = sum(arr.shape[0] for arr in test_data) if test_data else 0
        else:
            test_size = test_data.shape[0]
        if len(folds) == 1 and test_size == 0:
            train_ids, val_ids = folds[0]
            if len(val_ids) > 0:
                # Move validation samples to test partition
                dataset._indexer.update_by_indices(
                    val_ids, {"partition": "test"}
                )
                fold_file_logger.info(
                    f"Single fold detected: moved {len(val_ids)} samples to test partition"
                )
                # Update folds to have empty validation (now in test)
                folds = [(train_ids, [])]

        # Set the folds on the dataset
        dataset.set_folds(folds)

        # Log fold statistics
        for i, (train_ids, val_ids) in enumerate(folds):
            fold_file_logger.debug(f"  Fold {i}: train={len(train_ids)}, val={len(val_ids)}")

        # Create output with fold info
        step_output = StepOutput(
            metadata={
                "fold_file": str(file_path),
                "n_folds": len(folds),
                "fold_sizes": [(len(t), len(v)) for t, v in folds]
            }
        )

        return context, step_output


def legacy_splitter(controller_type: type[OperatorController]) -> type[OperatorController]:
    """Substitute only the exact registered split classes in a test router."""
    if controller_type is RegisteredCrossValidatorController:
        return CrossValidatorController
    return controller_type
