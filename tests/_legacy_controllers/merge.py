"""Merges of the former engine, for tests only: predictions, separation branches and source branches.

The package keeps the two feature merges that it still runs, in ``nirs4all.controllers.data.merge``.
"""

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from nirs4all.controllers.data.merge import DisjointBranchAnalysis, MergeConfigParser, detect_disjoint_branches
from nirs4all.controllers.data.merge import MergeController as FeatureMergeController
from nirs4all.controllers.shared import ModelSelector, PredictionAggregator
from nirs4all.core.logging import get_logger
from nirs4all.data.types import Layout
from nirs4all.operators.data.merge import (
    AggregationStrategy,
    BranchPredictionConfig,
    DisjointBranchInfo,
    DisjointMergeMetadata,
    MergeConfig,
    SourceMergeConfig,
)
from nirs4all.pipeline.config.context import ExecutionPhase
from nirs4all.pipeline.execution.result import StepOutput

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.data.predictions import Predictions
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.steps.parser import ParsedStep

logger = get_logger(FeatureMergeController.__module__)

# =============================================================================
# Phase 5: Model Selection and Prediction Aggregation Utilities
# NOTE: ModelSelector and PredictionAggregator have been moved to
# nirs4all.controllers.shared to avoid code duplication between
# MergeController and MetaModelController (Phase 2 Stacking Restoration).
# They are imported from the shared module and re-exported here for
# backward compatibility.
# =============================================================================

# =============================================================================
# Phase 6: Asymmetric Branch Detection and Handling
# =============================================================================

@dataclass
class BranchAnalysisResult:
    """Result of analyzing branch asymmetry.

    Attributes:
        branch_id: Numeric identifier of the branch.
        branch_name: Name of the branch (if named).
        has_models: Whether the branch contains trained models.
        model_names: List of model names in this branch.
        model_count: Number of models in this branch.
        feature_dim: Feature dimension from this branch (or None if not extracted).
        has_features: Whether the branch has feature snapshots.
    """
    branch_id: int
    branch_name: str | None
    has_models: bool
    model_names: list[str]
    model_count: int
    feature_dim: int | None
    has_features: bool

@dataclass
class AsymmetryReport:
    """Report on asymmetry across branches.

    Provides detailed analysis of how branches differ, helping users
    understand and resolve merge configuration issues.

    Attributes:
        is_asymmetric: Whether any asymmetry was detected.
        has_model_asymmetry: Some branches have models, others don't.
        has_model_count_asymmetry: Branches have different model counts.
        has_feature_dim_asymmetry: Branches have different feature dimensions.
        branches_with_models: List of branch IDs that have models.
        branches_without_models: List of branch IDs without models.
        model_counts: Dict mapping branch_id to model count.
        feature_dims: Dict mapping branch_id to feature dimension.
        summary: Human-readable summary of asymmetry.
    """
    is_asymmetric: bool
    has_model_asymmetry: bool
    has_model_count_asymmetry: bool
    has_feature_dim_asymmetry: bool
    branches_with_models: list[int]
    branches_without_models: list[int]
    model_counts: dict[int, int]
    feature_dims: dict[int, int | None]
    summary: str

@dataclass
class DisjointMergeResult:
    """Result of disjoint sample branch merge.

    Attributes:
        merged_array: The merged prediction or feature array (n_total_samples, n_columns).
        n_columns: Number of output columns.
        select_by: Selection criterion used.
        branch_info: Per-branch information about selection and merging.
        column_mapping: Mapping of output columns to per-branch models.
    """
    merged_array: np.ndarray
    n_columns: int
    select_by: str
    branch_info: dict[str, Any]
    column_mapping: dict[int, dict[str, str]]


def is_disjoint_branch(branch_context: dict[str, Any]) -> bool:
    """Check if a branch context indicates disjoint sample branching.

    A disjoint branch has a 'sample_partition' or 'partition_info' key
    that indicates samples were partitioned (not copied) across branches.

    Args:
        branch_context: A single branch context dictionary.

    Returns:
        True if this branch is part of a disjoint sample partition.
    """
    # Get context object safely
    context = branch_context.get("context")
    custom = getattr(context, "custom", {}) if context else {}

    # Check for sample_partition key (from SamplePartitionerController)
    if "sample_partition" in custom:
        return True

    # Check for partition_info key (from both partitioners)
    partition_info = branch_context.get("partition_info")
    return bool(partition_info and "sample_indices" in partition_info)

class AsymmetricBranchAnalyzer:
    """Utility class for analyzing branch asymmetry.

    Detects and reports on asymmetry across branches, providing
    detailed information for error messages and resolution suggestions.

    Phase 6 Features:
    - Detect model presence asymmetry (some have models, some don't)
    - Detect model count asymmetry (different numbers of models)
    - Detect feature dimension asymmetry
    - Generate resolution suggestions for mixed merge
    """

    def __init__(
        self,
        branch_contexts: list[dict[str, Any]],
        prediction_store: Any | None,
        context: "ExecutionContext",
    ):
        """Initialize the analyzer.

        Args:
            branch_contexts: List of branch context dictionaries.
            prediction_store: Prediction storage for model discovery.
            context: Execution context.
        """
        self.branch_contexts = branch_contexts
        self.prediction_store = prediction_store
        self.context = context
        self._analysis_cache: dict[int, BranchAnalysisResult] = {}

    def analyze_branch(self, branch_idx: int) -> BranchAnalysisResult:
        """Analyze a single branch for its characteristics.

        Args:
            branch_idx: Branch index to analyze.

        Returns:
            BranchAnalysisResult with branch characteristics.
        """
        if branch_idx in self._analysis_cache:
            return self._analysis_cache[branch_idx]

        branch_ctx = None
        for bc in self.branch_contexts:
            if bc["branch_id"] == branch_idx:
                branch_ctx = bc
                break

        if branch_ctx is None:
            # Return empty result for missing branch
            result = BranchAnalysisResult(
                branch_id=branch_idx,
                branch_name=None,
                has_models=False,
                model_names=[],
                model_count=0,
                feature_dim=None,
                has_features=False,
            )
            self._analysis_cache[branch_idx] = result
            return result

        # Extract branch info
        branch_id = branch_ctx["branch_id"]
        branch_name = branch_ctx.get("name")

        # Check for features
        snapshot = branch_ctx.get("features_snapshot")
        has_features = snapshot is not None and len(snapshot) > 0

        # Estimate feature dimension from snapshot
        feature_dim = None
        if has_features and snapshot is not None:
            try:
                total_features = 0
                for feature_source in snapshot:
                    # Handle different feature source types
                    # Check for FeatureSource (has num_2d_features property)
                    if hasattr(feature_source, 'num_2d_features'):
                        total_features += feature_source.num_2d_features
                    # Fallback to numpy-like shape attribute
                    elif hasattr(feature_source, 'shape'):
                        shape = feature_source.shape
                        if len(shape) >= 2:
                            # shape is (samples, processings, features) or (samples, features)
                            total_features += int(np.prod(shape[1:]))
                feature_dim = int(total_features) if total_features > 0 else None
            except Exception:
                feature_dim = None

        # Discover models in this branch
        model_names = []
        if self.prediction_store is not None:
            current_step = getattr(self.context.state, 'step_number', float('inf'))

            filter_kwargs = {
                'branch_id': branch_id,
                'partition': 'val',
                'load_arrays': False,
            }

            predictions = self.prediction_store.filter_predictions(**filter_kwargs)

            # Filter by step
            predictions = [
                p for p in predictions
                if p.get('step_idx', 0) < current_step
            ]

            model_names = sorted({p.get('model_name') for p in predictions if p.get('model_name')})

        result = BranchAnalysisResult(
            branch_id=branch_id,
            branch_name=branch_name,
            has_models=len(model_names) > 0,
            model_names=model_names,
            model_count=len(model_names),
            feature_dim=feature_dim,
            has_features=has_features,
        )

        self._analysis_cache[branch_idx] = result
        return result

    def analyze_all(self) -> AsymmetryReport:
        """Analyze all branches for asymmetry.

        Returns:
            AsymmetryReport with comprehensive asymmetry analysis.
        """
        # Analyze all branches
        analyses = []
        for bc in self.branch_contexts:
            branch_id = bc["branch_id"]
            analyses.append(self.analyze_branch(branch_id))

        if not analyses:
            return AsymmetryReport(
                is_asymmetric=False,
                has_model_asymmetry=False,
                has_model_count_asymmetry=False,
                has_feature_dim_asymmetry=False,
                branches_with_models=[],
                branches_without_models=[],
                model_counts={},
                feature_dims={},
                summary="No branches to analyze.",
            )

        # Detect model presence asymmetry
        branches_with_models = [a.branch_id for a in analyses if a.has_models]
        branches_without_models = [a.branch_id for a in analyses if not a.has_models]
        has_model_asymmetry = len(branches_with_models) > 0 and len(branches_without_models) > 0

        # Detect model count asymmetry
        model_counts = {a.branch_id: a.model_count for a in analyses}
        unique_counts = set(model_counts.values())
        has_model_count_asymmetry = len(unique_counts) > 1

        # Detect feature dimension asymmetry
        feature_dims = {a.branch_id: a.feature_dim for a in analyses}
        known_dims = [d for d in feature_dims.values() if d is not None]
        has_feature_dim_asymmetry = len(set(known_dims)) > 1 if known_dims else False

        is_asymmetric = has_model_asymmetry or has_model_count_asymmetry or has_feature_dim_asymmetry

        # Build summary
        summary_parts = []
        if has_model_asymmetry:
            summary_parts.append(
                f"Model presence asymmetry: branches {branches_with_models} have models, "
                f"branches {branches_without_models} have only features"
            )
        if has_model_count_asymmetry:
            counts_str = ", ".join(f"branch {k}: {v} models" for k, v in model_counts.items())
            summary_parts.append(f"Model count asymmetry: {counts_str}")
        if has_feature_dim_asymmetry:
            dims_str = ", ".join(f"branch {k}: {v} features" for k, v in feature_dims.items() if v is not None)
            summary_parts.append(f"Feature dimension asymmetry: {dims_str}")

        summary = "; ".join(summary_parts) if summary_parts else "Branches are symmetric"

        return AsymmetryReport(
            is_asymmetric=is_asymmetric,
            has_model_asymmetry=has_model_asymmetry,
            has_model_count_asymmetry=has_model_count_asymmetry,
            has_feature_dim_asymmetry=has_feature_dim_asymmetry,
            branches_with_models=branches_with_models,
            branches_without_models=branches_without_models,
            model_counts=model_counts,
            feature_dims=feature_dims,
            summary=summary,
        )

    def suggest_mixed_merge(self) -> str | None:
        """Suggest a mixed merge configuration for asymmetric branches.

        Returns:
            Suggested merge configuration string, or None if not applicable.
        """
        report = self.analyze_all()

        if not report.has_model_asymmetry:
            return None

        # Build suggestion
        predictions_part = f'"predictions": {report.branches_with_models}'
        features_part = f'"features": {report.branches_without_models}'

        return (
            f'Consider mixed merge: {{"merge": {{{predictions_part}, {features_part}}}}}\n'
            f"This collects OOF predictions from branches with models and features from branches without."
        )


class MergeController(FeatureMergeController):
    """Merge predictions, separation branches and source branches like the former engine."""

    def _log_config(
        self,
        config: MergeConfig,
        n_branches: int,
        branch_contexts: list[dict[str, Any]] | None = None,
        prediction_store: Any | None = None,
        context: Optional["ExecutionContext"] = None,
    ) -> None:
        """Log the merge configuration, then the branches that hold models and those that do not."""
        super()._log_config(config, n_branches, branch_contexts, prediction_store, context)

        # Phase 6: Log asymmetric branch analysis if context available
        if branch_contexts and prediction_store and context:
            try:
                analyzer = AsymmetricBranchAnalyzer(
                    branch_contexts=branch_contexts,
                    prediction_store=prediction_store,
                    context=context,
                )
                report = analyzer.analyze_all()

                if report.is_asymmetric:
                    logger.info(f"  Asymmetric branches: {report.summary}")

                    if report.has_model_asymmetry and not (config.collect_features and config.collect_predictions):
                        # User is not using mixed merge but branches are asymmetric
                        suggestion = analyzer.suggest_mixed_merge()
                        if suggestion:
                            logger.warning(
                                f"⚠️ Asymmetric branches detected but not using mixed merge. "
                                f"Some branches may not contribute to the result. "
                                f"{suggestion}"
                            )
            except Exception as e:
                # Don't fail the pipeline due to analysis errors
                logger.debug(f"Asymmetric analysis failed: {e}")

    def _execute_source_branch_merge(
        self,
        step_info: "ParsedStep",
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int,
        mode: str,
        config: MergeConfig,
        source_contexts: list[dict[str, Any]],
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute merge for source_branch mode.

        This handles merging after source_branch, where each source was processed
        independently. Unlike regular branch merge, this collects features from
        the dataset's sources directly (not from branch snapshots).

        Args:
            step_info: Parsed step containing merge configuration
            dataset: Dataset with processed sources
            context: Pipeline execution context
            runtime_context: Runtime infrastructure context
            source: Data source index
            mode: Execution mode ("train" or "predict")
            config: Parsed merge configuration
            source_contexts: List of source context dictionaries
            loaded_binaries: Pre-loaded binary objects for prediction mode
            prediction_store: External prediction store

        Returns:
            Tuple of (updated_context, StepOutput)
        """
        n_sources = dataset.n_sources
        logger.info(f"Source branch merge: {n_sources} sources, output_as={config.output_as}")

        # Collect features from each source
        merged_parts = []
        source_shapes = []
        source_names = []
        source_indices = []

        # When output_as="sources", preserve the preprocessing dimension (3D layout)
        # Otherwise flatten to 2D for horizontal concatenation
        preserve_preprocessing = config.output_as == "sources"
        layout: Layout = "3d" if preserve_preprocessing else "2d"

        for src_idx in range(n_sources):
            try:
                # Get features for this source using current processing
                X = dataset.x(
                    selector=context.selector,
                    layout=layout,
                    concat_source=False,
                    include_augmented=True,
                    include_excluded=True
                )

                # X is a list of per-source arrays
                if isinstance(X, list) and src_idx < len(X):
                    features = X[src_idx]
                elif not isinstance(X, list) and src_idx == 0:
                    features = X
                else:
                    logger.warning(f"Source {src_idx} not found in dataset output")
                    continue

                merged_parts.append(features)
                source_shapes.append(features.shape)
                source_indices.append(src_idx)

                # Get source name from contexts or generate default
                name = source_contexts[src_idx].get("source_name", f"source_{src_idx}") if src_idx < len(source_contexts) else f"source_{src_idx}"
                source_names.append(name)

                logger.info(f"  Source {src_idx} ({name}): shape={features.shape}")

            except Exception as e:
                logger.warning(f"Failed to collect features from source {src_idx}: {e}")
                continue

        if not merged_parts:
            logger.warning("No source features collected during merge")
            result_context = context.copy()
            result_context.custom["in_source_branch_mode"] = False
            result_context.custom["source_branch_contexts"] = []
            return result_context, StepOutput(metadata={"error": "no_features"})

        merge_info = {
            "source_shapes": source_shapes,
            "source_names": source_names,
            "n_sources": len(merged_parts),
        }

        # Apply output_as strategy
        if config.output_as == "sources":
            # Keep as separate sources - already in the right format
            # Just store merged info for metadata
            for idx, (part, name) in enumerate(zip(merged_parts, source_names, strict=False)):
                processing_name = f"merged_{name}"
                if config.source_names and idx < len(config.source_names):
                    processing_name = config.source_names[idx]

                dataset.add_merged_features(
                    features=part,
                    processing_name=processing_name,
                    source=idx
                )
            logger.info(f"  Kept {len(merged_parts)} sources with shapes {source_shapes}")

        elif config.output_as == "dict":
            # Store as dictionary for multi-input models
            merged_dict = dict(zip(source_names, merged_parts, strict=False))
            merge_info["merged_dict_keys"] = source_names

            result_context = context.copy()
            result_context.custom["merged_sources_dict"] = merged_dict
            logger.info(f"  Stored as dict with keys: {source_names}")

        else:  # output_as == "features"
            # Concatenate all sources into single feature matrix
            merged_features = np.concatenate(merged_parts, axis=1)
            merge_info["merged_shape"] = merged_features.shape

            processing_name = self._build_processing_name_from_dataset(dataset)

            dataset.add_merged_features(
                features=merged_features,
                processing_name=processing_name,
                source=0
            )
            if dataset.features_sources() > 1:
                dataset.keep_sources(0)
            logger.info(f"  Concatenated to shape {merged_features.shape}")

        self._attach_relation_meta_feature_plan(dataset, config.meta_feature_plan)

        result_context = self._finalize_branch_merge_context(context, dataset)

        metadata = {
            "source_branch_merge": True,
            "feature_branches_used": source_indices,
            "output_as": config.output_as,
            "merge_config": config.to_dict(),
            **merge_info,
        }

        if mode == "train":
            self._merge_fold_plans(dataset, result_context, source_contexts, merged_parts, metadata, config.output_as)

        logger.success(f"Source branch merge completed: {len(merged_parts)} sources → output_as={config.output_as}")

        return result_context, StepOutput(metadata=metadata)

    # =========================================================================
    # Disjoint Sample Branch Merging
    # =========================================================================

    def _execute_disjoint_branch_merge(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        config: MergeConfig,
        branch_contexts: list[dict[str, Any]],
        disjoint_analysis: DisjointBranchAnalysis,
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute merge for disjoint sample branches.

        Disjoint branches partition samples such that each sample exists in
        exactly ONE branch. This requires different merge semantics:

        Feature merge: Validate equal feature dimensions, then concatenate rows
            by sample_id to reconstruct full dataset.

        Args:
            dataset: Dataset to operate on
            context: Pipeline execution context
            config: Parsed merge configuration
            branch_contexts: List of branch context dictionaries
            disjoint_analysis: Analysis result from detect_disjoint_branches()

        Returns:
            Tuple of (updated_context, StepOutput)

        Raises:
            ValueError: If feature dimensions differ across branches
        """
        n_branches = len(branch_contexts)
        n_total_samples = dataset.num_samples

        logger.info(
            f"Disjoint branch merge: {n_branches} branches, "
            f"{n_total_samples} total samples, "
            f"type={disjoint_analysis.branch_type.value if disjoint_analysis.branch_type else 'unknown'}"
        )

        branch_type_value = disjoint_analysis.branch_type.value if disjoint_analysis.branch_type else "unknown"
        merge_info: dict[str, Any] = {
            "disjoint_merge": True,
            "branch_type": branch_type_value,
            "n_branches": n_branches,
            "n_total_samples": n_total_samples,
        }

        merged_features = None
        if config.collect_features:
            merged_features, feature_info = self._collect_disjoint_features(
                dataset=dataset,
                branch_contexts=branch_contexts,
                disjoint_analysis=disjoint_analysis,
                config=config,
            )
            merge_info.update(feature_info)

        # Combine merged parts
        merged_parts = []
        if merged_features is not None:
            merged_parts.append(merged_features)

        # Include original features if requested
        if config.include_original:
            original = self._get_original_features(dataset, context)
            if original is not None:
                merged_parts.insert(0, original)
                merge_info["include_original"] = True
                merge_info["original_shape"] = original.shape

        if not merged_parts:
            raise ValueError(
                "Disjoint branch merge resulted in empty output. "
                "Check that branches have features. "
                "[Error: MERGE-E040]"
            )

        # Validate trainability of merged result
        self._validate_merged_trainability(merged_parts[0], merge_info)

        # Concatenate horizontally if multiple parts
        final_merged = merged_parts[0] if len(merged_parts) == 1 else np.concatenate(merged_parts, axis=1)

        merge_info["merged_shape"] = final_merged.shape
        logger.info(f"  Final merged shape: {final_merged.shape}")

        # Store merged features in dataset
        processing_name = self._build_merged_processing_name(
            branch_contexts, list(range(len(branch_contexts)))
        )

        initial_snapshot = branch_contexts[0].get("initial_features_snapshot") if branch_contexts else None
        if initial_snapshot is not None:
            self._restore_branch_initial_features(
                dataset=dataset,
                snapshot=initial_snapshot,
                use_cow=bool(branch_contexts[0].get("use_cow", False)),
            )

        dataset.add_merged_features(
            features=final_merged,
            processing_name=processing_name,
            source=0
        )

        # Remove other sources - disjoint merge consolidates to single source
        if dataset.features_sources() > 1:
            dataset.keep_sources(0)

        self._attach_relation_meta_feature_plan(dataset, config.meta_feature_plan)

        # Exit branch mode
        result_context = context.copy()
        result_context.custom["branch_contexts"] = []
        result_context.custom["in_branch_mode"] = False
        result_context.custom["sample_partitioner_active"] = False

        # Update context processing
        n_sources = dataset.features_sources()
        new_processing = []
        for sd_idx in range(n_sources):
            src_processings = list(dataset.features_processings(sd_idx))
            new_processing.append(src_processings)
        result_context = result_context.with_processing(new_processing)

        # Build metadata
        metadata = {
            "merge_mode": config.get_merge_mode().value,
            "disjoint_merge": True,
            "branch_type": disjoint_analysis.branch_type.value if disjoint_analysis.branch_type is not None else None,
            "partition_column": disjoint_analysis.partition_column,
            "merge_config": config.to_dict(),
            **merge_info,
        }

        logger.success(
            f"Disjoint branch merge completed: {n_branches} branches → "
            f"shape={final_merged.shape}"
        )

        return result_context, StepOutput(metadata=metadata)

    def _restore_branch_initial_features(
        self,
        dataset: "SpectroDataset",
        snapshot: list[Any],
        use_cow: bool = False,
    ) -> None:
        """Restore feature state captured before separation branch execution."""
        if use_cow:
            for source, (shared, proc_ids, headers, header_unit) in zip(
                dataset._features.sources, snapshot, strict=False
            ):
                source._storage.restore_from_shared(shared.acquire())
                source._processing_mgr.reset_processings(proc_ids)
                source._header_mgr.set_headers(headers, unit=header_unit)
        else:
            dataset._features.sources = copy.deepcopy(snapshot)

    def _collect_disjoint_features(
        self,
        dataset: "SpectroDataset",
        branch_contexts: list[dict[str, Any]],
        disjoint_analysis: DisjointBranchAnalysis,
        config: MergeConfig,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Collect features from disjoint sample branches.

        For disjoint branches, features are concatenated VERTICALLY (row-wise)
        by sample_id, not horizontally. All branches must produce the same
        feature dimension or an error is raised.

        Args:
            dataset: Dataset for sample information
            branch_contexts: List of branch context dictionaries
            disjoint_analysis: Analysis of disjoint branches
            config: Merge configuration

        Returns:
            Tuple of (merged_features, info_dict) where merged_features has
            shape (dataset.num_samples, n_features) — the FULL dataset row
            universe, since the merged block replaces the dataset features.

        Raises:
            ValueError: If feature dimensions differ across branches.
        """
        # The merged block replaces the dataset features (add_merged_features),
        # so it must cover every dataset row — not just the train rows that
        # were routed into branches.
        n_total_samples = dataset.num_samples
        feature_dims: dict[str, int] = {}
        branch_features: dict[int, tuple[np.ndarray, list[int]]] = {}

        # Collect features from each branch
        for bc in branch_contexts:
            branch_id = bc["branch_id"]
            branch_name = bc.get("name", f"branch_{branch_id}")
            # Prefer the branch's full-universe membership (all partitions,
            # recorded by BranchController for the reassembly); fall back to
            # the branch's own (train) samples for legacy contexts without it.
            branch_custom = getattr(bc.get("context"), "custom", {}) or {}
            sample_indices = branch_custom.get("sample_partition", {}).get(
                "all_sample_indices"
            ) or disjoint_analysis.branch_sample_indices.get(branch_id, [])

            if not sample_indices:
                logger.warning(f"Branch {branch_name} has no sample indices, skipping")
                continue

            # Extract features from branch snapshot
            snapshot = bc.get("features_snapshot")
            if snapshot is None:
                raise ValueError(
                    f"Branch '{branch_name}' has no feature snapshot for disjoint merge. "
                    f"[Error: MERGE-E041]"
                )

            # Branch snapshots exist in two shapes:
            # - current runner snapshots cover the whole dataset and are
            #   indexed by global row id;
            # - older/unit-level disjoint contexts contain only the branch
            #   rows, packed in sample_indices order.
            snapshot_samples = self._snapshot_num_samples(snapshot, branch_id)
            expected_samples = n_total_samples if snapshot_samples == n_total_samples else len(sample_indices)
            try:
                features = self._extract_features_from_snapshot(
                    snapshot=snapshot,
                    expected_samples=expected_samples,
                    branch_idx=branch_id,
                    layout="2d",
                )
            except ValueError as e:
                raise ValueError(
                    f"Failed to extract features from branch '{branch_name}': {e}. "
                    f"[Error: MERGE-E041]"
                ) from e

            feature_dim = features.shape[1]
            feature_dims[branch_name] = feature_dim
            branch_features[branch_id] = (features, sample_indices)

            logger.debug(
                f"  Branch '{branch_name}': {len(sample_indices)} samples, "
                f"{feature_dim} features"
            )

        # Validate feature dimensions are equal
        unique_dims = set(feature_dims.values())
        if len(unique_dims) > 1:
            dims_str = ", ".join(f"'{k}': {v}" for k, v in feature_dims.items())
            raise ValueError(
                f"Cannot merge features from disjoint branches with different "
                f"feature dimensions: {{{dims_str}}}. "
                f"Ensure all branches apply identical transformations. "
                f"[Error: MERGE-E042]"
            )

        if not unique_dims:
            raise ValueError(
                "No features collected from any disjoint branch. "
                "[Error: MERGE-E041]"
            )

        n_features = unique_dims.pop()

        # Reconstruct full feature matrix by global row index. Whole-dataset
        # snapshots are addressed by global row id; packed branch snapshots are
        # addressed by their local position in sample_indices.
        merged = np.full((n_total_samples, n_features), np.nan)

        for _branch_id, (features, sample_indices) in branch_features.items():
            packed_snapshot = features.shape[0] == len(sample_indices)
            for local_idx, global_idx in enumerate(sample_indices):
                if global_idx < n_total_samples:
                    source_idx = local_idx if packed_snapshot else global_idx
                    merged[global_idx] = features[source_idx]

        # Check for any unfilled samples
        nan_rows = np.any(np.isnan(merged), axis=1)
        n_unfilled = np.sum(nan_rows)
        if n_unfilled > 0:
            logger.warning(
                f"Disjoint feature merge: {n_unfilled} samples have NaN values. "
                f"This may indicate sample coverage gaps."
            )

        # Phase 3: Build comprehensive metadata for feature merge
        # Build per-branch info (for features, no model selection)
        branches_info: dict[str, DisjointBranchInfo] = {}
        for branch_id, (_features, sample_indices) in branch_features.items():
            # Get branch name from feature_dims keys (we saved branch_name -> dim)
            branch_name = None
            for bc in branch_contexts:
                if bc["branch_id"] == branch_id:
                    branch_name = bc.get("name", f"branch_{branch_id}")
                    break
            if branch_name is None:
                branch_name = f"branch_{branch_id}"

            branches_info[branch_name] = DisjointBranchInfo(
                n_samples=len(sample_indices),
                sample_ids=sample_indices,
                n_models_original=0,  # Feature merge, no models
                n_models_selected=0,
                selected_models=[],
                dropped_models=[],
            )

        # Build feature merge metadata
        disjoint_metadata = DisjointMergeMetadata(
            merge_type="disjoint_samples",
            n_columns=0,  # 0 for feature merge (not prediction columns)
            select_by="",  # Not applicable for feature merge
            branches=branches_info,
            column_mapping={},  # Not applicable for feature merge
            is_heterogeneous=False,
            feature_dim=n_features,
        )

        # Phase 3: Use structured logging from metadata
        disjoint_metadata.log_summary(logger.info)

        info = {
            "feature_dims": feature_dims,
            "feature_dim": n_features,
            "feature_branches_used": list(branch_features.keys()),
            "feature_merged_shape": merged.shape,
            # Phase 3: Add structured metadata
            "disjoint_metadata": disjoint_metadata.to_dict(),
        }

        return merged, info

    def _validate_merged_trainability(
        self,
        merged: np.ndarray,
        merge_info: dict[str, Any],
    ) -> None:
        """Validate that merged predictions can train a meta-model.

        Checks for:
        1. Non-finite values (NaN, Inf)
        2. Minimum sample count

        Args:
            merged: Merged prediction/feature array
            merge_info: Merge info dict (for error context)

        Raises:
            ValueError: If validation fails
        """
        MIN_SAMPLES = 10

        # Check for non-finite values
        non_finite_mask = ~np.isfinite(merged)
        non_finite_count = np.sum(non_finite_mask)

        if non_finite_count > 0:
            non_finite_pct = 100 * non_finite_count / merged.size
            if non_finite_pct > 50:
                raise ValueError(
                    f"Merged predictions contain {non_finite_count} non-finite values "
                    f"({non_finite_pct:.1f}% of total). Cannot train meta-model on invalid data. "
                    f"[Error: MERGE-E045]"
                )
            else:
                logger.warning(
                    f"Merged predictions contain {non_finite_count} non-finite values "
                    f"({non_finite_pct:.1f}%). These will be imputed with column means."
                )
                # Impute NaN with column means
                for col in range(merged.shape[1]):
                    col_data = merged[:, col]
                    mask = ~np.isfinite(col_data)
                    if np.any(mask):
                        col_mean = np.nanmean(col_data)
                        if np.isfinite(col_mean):
                            merged[mask, col] = col_mean
                        else:
                            merged[mask, col] = 0.0

        # Check minimum samples
        n_samples = merged.shape[0]
        if n_samples < MIN_SAMPLES:
            raise ValueError(
                f"Merged predictions have only {n_samples} samples. "
                f"Minimum {MIN_SAMPLES} required for meta-model training. "
                f"[Error: MERGE-E046]"
            )

    def _snapshot_num_samples(self, snapshot: list[Any], branch_idx: int) -> int:
        """Return the sample count advertised by a branch feature snapshot."""
        if not snapshot:
            raise ValueError(
                f"Branch {branch_idx} snapshot is empty (no feature sources)"
            )

        first = snapshot[0]
        if isinstance(first, tuple):
            return int(first[0].array.shape[0])
        return int(first.num_samples)

    def _build_processing_name_from_dataset(self, dataset: "SpectroDataset") -> str:
        """Build a composite processing name from the dataset's current processing IDs.

        Used in predict-mode merges where branch contexts are not available
        but the dataset still has per-source processing info.

        Args:
            dataset: Dataset with current processing state.

        Returns:
            Composite processing name or "merged" as fallback.
        """
        parts = []
        for src_idx in range(dataset.features_sources()):
            proc_ids = dataset.features_processings(src_idx)
            if proc_ids:
                chain = self._shorten_processing_chain(proc_ids[-1])
                if chain and chain != "raw":
                    parts.append(chain)
        return "+".join(parts) if parts else "merged"

    def _get_original_features(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext"
    ) -> np.ndarray | None:
        """Get original pre-branch features from dataset.

        Retrieves the features that were present before branching started.
        This uses the context's pre_branch_features_snapshot if available,
        otherwise falls back to current dataset features.

        Args:
            dataset: The dataset.
            context: Execution context (may contain pre-branch snapshot).

        Returns:
            2D numpy array of original features, or None if unavailable.
        """
        # Check if context has a pre-branch snapshot stored
        pre_branch_snapshot = context.custom.get("pre_branch_features_snapshot")

        if pre_branch_snapshot is not None:
            try:
                return self._extract_features_from_snapshot(
                    snapshot=pre_branch_snapshot,
                    expected_samples=dataset.num_samples,
                    branch_idx=-1  # -1 indicates original features
                )
            except Exception as e:
                logger.warning(
                    f"Failed to extract pre-branch features: {e}. "
                    f"Falling back to current dataset features."
                )

        # Fallback: get current dataset features
        # Note: This may not be ideal as current features are from a specific branch
        try:
            X = dataset.x(selector={}, layout="2d", concat_source=True)
            # X could be ndarray or list[ndarray] depending on settings
            if isinstance(X, list):
                if len(X) == 0:
                    return None
                X = np.concatenate(X, axis=1) if len(X) > 1 else X[0]
            return X
        except Exception as e:
            logger.warning(f"Failed to get original features: {e}")
            return None

    # =========================================================================
    # Phase 4 & 5: Prediction Collection with Per-Branch Configuration
    # =========================================================================

    def _collect_predictions(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        branch_contexts: list[dict[str, Any]],
        config: MergeConfig,
        prediction_store: Optional["Predictions"],
        mode: str = "train",
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Collect predictions from specified branches with per-branch control.

        Orchestrates model discovery, selection, aggregation, and OOF reconstruction.
        Supports Phase 5 per-branch configuration for selection and aggregation
        strategies.

        Phase 5 Features:
        - Model selection per branch: all, best, top_k, explicit list
        - Aggregation per branch: separate, mean, weighted_mean, proba_mean
        - Model ranking by validation metrics

        Args:
            dataset: Dataset for sample information.
            context: Execution context with branch/fold info.
            branch_contexts: List of branch context dictionaries.
            config: Merge configuration.
            prediction_store: Prediction storage containing model predictions.
            mode: Execution mode ("train" or "predict").

        Returns:
            Tuple of (predictions_array, info_dict) where:
                - predictions_array: 2D array (n_samples, n_features) or None
                - info_dict: Dictionary with collection metadata

        Raises:
            ValueError: If no predictions found or prediction store unavailable.
        """
        if prediction_store is None:
            raise ValueError(
                "prediction_store is required for prediction merge. "
                "Ensure models were trained in the specified branches. "
                "[Error: MERGE-E010]"
            )

        n_branches = len(branch_contexts)

        # Get prediction configs (Phase 5 or legacy)
        prediction_configs = config.get_prediction_configs(n_branches)

        # Initialize model selector for Phase 5 features
        model_selector = ModelSelector(
            prediction_store=prediction_store,
            context=context,
        )

        # Collect predictions per branch with selection and aggregation
        all_branch_predictions: list[np.ndarray] = []
        all_models_used: list[str] = []
        branches_used: list[int] = []
        selection_info: list[dict[str, Any]] = []

        for branch_config in prediction_configs:
            branch_result = self._process_branch_prediction_collection(
                dataset=dataset,
                context=context,
                branch_contexts=branch_contexts,
                config=config,
                prediction_store=prediction_store,
                model_selector=model_selector,
                branch_config=branch_config,
                mode=mode,
            )

            if branch_result is None:
                continue

            branch_prediction, actual_idx, selected_models, selection_entry = branch_result
            all_branch_predictions.append(branch_prediction)
            all_models_used.extend(selected_models)
            branches_used.append(actual_idx)
            selection_info.append(selection_entry)

        if not all_branch_predictions:
            if config.on_missing == "error":
                self._raise_no_predictions_collected(
                    branch_contexts=branch_contexts,
                    prediction_store=prediction_store,
                    context=context,
                )
            logger.warning("No predictions collected from any branch.")
            return None, {"models_used": [], "branches_used": []}

        # Concatenate all branch predictions horizontally
        predictions = np.concatenate(all_branch_predictions, axis=1)

        runtime = context.custom.get("_runtime_context")
        is_refit = runtime is not None and runtime.phase == ExecutionPhase.REFIT
        info = {
            "models_used": all_models_used,
            "branches_used": branches_used,
            "oof_reconstruction": not config.unsafe and not is_refit,
            "refit_reconstruction": is_refit,
            "selection_source_pipeline_id": runtime.refit_selection_pipeline_id if is_refit and runtime is not None else None,
            "n_features": predictions.shape[1],
            "selection_info": selection_info,
        }

        return predictions, info

    def _process_branch_prediction_collection(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        branch_contexts: list[dict[str, Any]],
        config: MergeConfig,
        prediction_store: "Predictions",
        model_selector: ModelSelector,
        branch_config: BranchPredictionConfig,
        mode: str,
    ) -> tuple[np.ndarray, int, list[str], dict[str, Any]] | None:
        """Process a single branch's prediction config for ``_collect_predictions``.

        Discovers models, applies Phase 5 selection and aggregation for one
        branch, and returns the per-branch contribution to the accumulators.

        Args:
            dataset: Dataset for sample information.
            context: Execution context with branch/fold info.
            branch_contexts: List of branch context dictionaries.
            config: Merge configuration.
            prediction_store: Prediction storage containing model predictions.
            model_selector: Model selector for Phase 5 selection/scoring.
            branch_config: Per-branch prediction configuration.
            mode: Execution mode ("train" or "predict").

        Returns:
            ``None`` when the branch should be skipped (caller continues), or a
            tuple ``(branch_predictions, actual_idx, selected_models, selection_entry)``
            for the success path.

        Raises:
            ValueError: When ``config.on_missing == "error"`` and the branch is
                missing or has no model predictions.
        """
        branch_ref = branch_config.branch
        actual_idx = self._resolve_branch_index(branch_contexts, branch_ref)
        branch_ctx = self._get_branch_context(branch_contexts, actual_idx)

        if branch_ctx is None:
            if config.on_missing == "error":
                raise ValueError(
                    f"Branch {branch_ref} not found for prediction collection. "
                    f"[Error: MERGE-E021]"
                )
            logger.warning(f"Branch {branch_ref} not found, skipping predictions.")
            return None

        branch_id = branch_ctx["branch_id"]

        # Discover all models in this branch
        available_models = self._discover_branch_models(
            prediction_store=prediction_store,
            branch_id=branch_id,
            context=context,
            model_filter=None,  # Don't pre-filter; selection does that
        )

        if not available_models:
            if config.on_missing == "error":
                self._raise_no_models_in_branch(
                    branch_contexts=branch_contexts,
                    prediction_store=prediction_store,
                    context=context,
                    branch_id=branch_id,
                    branch_ref=branch_ref,
                )
            logger.warning(f"No models found in branch {branch_ref}, skipping.")
            return None

        # Phase 5: Apply model selection
        selected_models = model_selector.select_models(
            available_models=available_models,
            config=branch_config,
            branch_id=branch_id,
        )

        if not selected_models:
            logger.warning(
                f"No models selected from branch {branch_ref} after applying "
                f"selection strategy: {branch_config.select}. Skipping."
            )
            return None

        logger.info(
            f"  Branch {branch_id}: selected {len(selected_models)}/{len(available_models)} models "
            f"using strategy '{branch_config.get_selection_strategy().value}'"
        )

        # The per-branch declaration selects the actual reconstructed value
        # block; it must not merely label aggregation of hard predictions.
        from dataclasses import replace

        prediction_config = replace(config, use_proba=config.use_proba or branch_config.proba)
        # Collect OOF predictions for selected models
        branch_predictions = self._collect_branch_predictions(
            dataset=dataset,
            context=context,
            prediction_store=prediction_store,
            model_names=selected_models,
            branch_id=branch_id,
            config=prediction_config,
            mode=mode,
        )

        if branch_predictions is None or len(branch_predictions) == 0:
            logger.warning(f"No predictions collected from branch {branch_id}")
            return None

        # Phase 5: Apply aggregation strategy
        aggregation_strategy = branch_config.get_aggregation_strategy()
        model_scores = None

        if aggregation_strategy != AggregationStrategy.SEPARATE:
            # Get model scores for weighted aggregation
            model_scores = None
            if aggregation_strategy == AggregationStrategy.WEIGHTED_MEAN:
                metric = branch_config.weight_metric or branch_config.metric or "rmse"
                model_scores = model_selector.get_model_scores(
                    model_names=selected_models,
                    metric=metric,
                    branch_id=branch_id,
                )

            # Aggregate predictions
            aggregated = PredictionAggregator.aggregate(
                predictions=branch_predictions,
                strategy=aggregation_strategy,
                model_scores=model_scores,
                proba=prediction_config.use_proba,
                metric=branch_config.weight_metric or branch_config.metric,
            )

            logger.info(
                f"  Branch {branch_id}: aggregated {len(selected_models)} models "
                f"using '{aggregation_strategy.value}' → shape {aggregated.shape}"
            )

            branch_prediction = aggregated
        else:
            # Keep predictions separate (each model = 1 feature)
            separate = PredictionAggregator.aggregate(
                predictions=branch_predictions,
                strategy=AggregationStrategy.SEPARATE,
            )
            branch_prediction = separate

        selection_entry = {
            "branch": actual_idx,
            "available_models": len(available_models),
            "selected_models": selected_models,
            "selection_strategy": branch_config.get_selection_strategy().value,
            "aggregation_strategy": aggregation_strategy.value,
            "model_scores": model_scores,
            "metric": branch_config.weight_metric or branch_config.metric,
            "proba": prediction_config.use_proba,
            "use_proba": prediction_config.use_proba and dataset.is_classification and not prediction_config.unsafe,
        }

        return branch_prediction, actual_idx, selected_models, selection_entry

    def _raise_no_models_in_branch(
        self,
        branch_contexts: list[dict[str, Any]],
        prediction_store: "Predictions",
        context: "ExecutionContext",
        branch_id: Any,
        branch_ref: Any,
    ) -> None:
        """Raise the detailed "no models in branch" error for ``_collect_predictions``.

        Uses :class:`AsymmetricBranchAnalyzer` (Phase 6) to distinguish a
        feature-only branch from a genuinely empty one.

        Args:
            branch_contexts: List of branch context dictionaries.
            prediction_store: Prediction storage containing model predictions.
            context: Execution context with branch/fold info.
            branch_id: Identifier of the branch being reported.
            branch_ref: Original branch reference from the config (for messages).

        Raises:
            ValueError: Always — with MERGE-E011 for asymmetric feature-only
                branches or MERGE-E010 otherwise.
        """
        # Phase 6: Provide detailed error with asymmetric branch analysis
        analyzer = AsymmetricBranchAnalyzer(
            branch_contexts=branch_contexts,
            prediction_store=prediction_store,
            context=context,
        )
        report = analyzer.analyze_all()

        if report.has_model_asymmetry and branch_id in report.branches_without_models:
            suggestion = analyzer.suggest_mixed_merge()
            raise ValueError(
                f"No model predictions found in branch {branch_ref}. "
                f"This branch has only features (no trained models). "
                f"{report.summary}. "
                f"\n\n{suggestion}\n"
                f"[Error: MERGE-E011]"
            )
        else:
            raise ValueError(
                f"No model predictions found in branch {branch_ref}. "
                f"Ensure models were trained in this branch before merge. "
                f"[Error: MERGE-E010]"
            )

    def _raise_no_predictions_collected(
        self,
        branch_contexts: list[dict[str, Any]],
        prediction_store: "Predictions",
        context: "ExecutionContext",
    ) -> None:
        """Raise the terminal "no predictions in any branch" error for ``_collect_predictions``.

        Args:
            branch_contexts: List of branch context dictionaries.
            prediction_store: Prediction storage containing model predictions.
            context: Execution context with branch/fold info.

        Raises:
            ValueError: Always — with MERGE-E011 when asymmetric branches are
                detected or MERGE-E010 otherwise.
        """
        # Phase 6: Use asymmetric analyzer for better error messages
        analyzer = AsymmetricBranchAnalyzer(
            branch_contexts=branch_contexts,
            prediction_store=prediction_store,
            context=context,
        )
        report = analyzer.analyze_all()

        if report.has_model_asymmetry:
            # Provide resolution suggestion for asymmetric branches
            suggestion = analyzer.suggest_mixed_merge()
            raise ValueError(
                f"No model predictions found in any specified branch. "
                f"Asymmetric branches detected: {report.summary}. "
                f"\n\n{suggestion}\n"
                f"[Error: MERGE-E011]"
            )
        else:
            raise ValueError(
                "No model predictions found in any specified branch. "
                "Ensure models provide eligible OOF training predictions; add a CV splitter before the branch models. "
                "[Error: MERGE-E010]"
            )

    def _collect_branch_predictions(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        prediction_store: "Predictions",
        model_names: list[str],
        branch_id: int,
        config: MergeConfig,
        mode: str = "train",
    ) -> dict[str, np.ndarray] | None:
        """Collect predictions for specified models from a single branch.

        Returns a dictionary mapping model names to their prediction arrays,
        suitable for per-branch aggregation.

        Args:
            dataset: Dataset for sample information.
            context: Execution context.
            prediction_store: Prediction storage.
            model_names: List of model names to collect.
            branch_id: Branch identifier.
            config: Merge configuration.
            mode: Execution mode.

        Returns:
            Dictionary mapping model names to prediction arrays (n_samples,),
            or None if no predictions found.
        """
        if config.unsafe:
            return self._collect_branch_predictions_unsafe(
                dataset=dataset,
                context=context,
                prediction_store=prediction_store,
                model_names=model_names,
                branch_id=branch_id,
            )
        else:
            return self._collect_branch_predictions_oof(
                dataset=dataset,
                context=context,
                prediction_store=prediction_store,
                model_names=model_names,
                branch_id=branch_id,
                config=config,
            )

    def _collect_branch_predictions_oof(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        prediction_store: "Predictions",
        model_names: list[str],
        branch_id: int,
        config: MergeConfig,
    ) -> dict[str, np.ndarray] | None:
        """Collect OOF predictions for models in a single branch.

        Uses TrainingSetReconstructor for proper OOF reconstruction.

        Args:
            dataset: Dataset for sample information.
            context: Execution context.
            prediction_store: Prediction storage.
            model_names: List of model names.
            branch_id: Branch identifier.
            config: Merge configuration.

        Returns:
            Dictionary mapping model names to prediction arrays.
        """
        from nirs4all.operators.models.meta import CoverageStrategy, StackingConfig
        from tests._legacy_controllers.stacking import (
            ReconstructorConfig,
            TrainingSetReconstructor,
        )

        relation_profile = config.meta_feature_plan is not None or config.stacking_fit_contract is not None

        # Create stacking config with IMPUTE_MEAN to handle incomplete coverage
        # This is more lenient than STRICT and allows merge to work with
        # samples that may not have predictions from all folds
        stacking_config = StackingConfig(
            coverage_strategy=CoverageStrategy.IMPUTE_MEAN,
            relation_profile=relation_profile,
        )
        reconstructor_config = ReconstructorConfig(
            log_warnings=True,
            validate_fold_alignment=False,  # Allow fold mismatch for branch merge
            relation_profile=relation_profile,
        )

        model_predictions = {}

        for model_name in model_names:
            try:
                reconstructor = TrainingSetReconstructor(
                    prediction_store=prediction_store,
                    source_model_names=[model_name],
                    source_model_branch_map={model_name: (model_name, branch_id)},
                    stacking_config=stacking_config,
                    reconstructor_config=reconstructor_config,
                )

                result = reconstructor.reconstruct(
                    dataset=dataset,
                    context=context,
                    use_proba=config.use_proba,
                )

                # Combine train (OOF) and test predictions
                n_total = dataset.num_samples
                n_columns = result.X_train_meta.shape[1] if result.X_train_meta.ndim > 1 else 1
                combined = np.full(n_total, np.nan) if n_columns == 1 else np.full((n_total, n_columns), np.nan)

                # Get train and test sample indices
                # IMPORTANT: Use include_augmented=False for train because OOF predictions
                # are only available for original (non-augmented) samples
                train_context = context.with_partition('train')
                train_ids = dataset._indexer.x_indices(
                    train_context.selector,
                    include_augmented=False,
                    include_excluded=False
                )

                test_context = context.with_partition('test')
                test_ids = dataset._indexer.x_indices(
                    test_context.selector,
                    include_augmented=False,
                    include_excluded=False
                )

                # Fill train (OOF) predictions
                if result.X_train_meta.size > 0:
                    train_preds = result.X_train_meta[:, 0] if n_columns == 1 and result.X_train_meta.ndim > 1 else result.X_train_meta
                    if len(train_preds) == len(train_ids):
                        for i, sample_id in enumerate(train_ids):
                            combined[sample_id] = train_preds[i]

                # Fill test predictions
                if result.X_test_meta.size > 0:
                    test_preds = result.X_test_meta[:, 0] if n_columns == 1 and result.X_test_meta.ndim > 1 else result.X_test_meta
                    if len(test_preds) == len(test_ids):
                        for i, sample_id in enumerate(test_ids):
                            combined[sample_id] = test_preds[i]

                # Propagate predictions from base samples to their augmented versions
                # Augmented samples should have the same prediction as their origin
                base_sample_ids = list(train_ids) + list(test_ids)
                if base_sample_ids:
                    augmented_ids = dataset._indexer._augmentation_tracker.get_augmented_for_origins(
                        base_sample_ids
                    )
                    for aug_id in augmented_ids:
                        origin_id = dataset._indexer._augmentation_tracker.get_origin_for_sample(aug_id)
                        if origin_id is not None and not np.any(np.isnan(combined[origin_id])):
                            combined[aug_id] = combined[origin_id]

                model_predictions[model_name] = combined

            except Exception as e:
                logger.warning(
                    f"Failed to collect OOF predictions for model '{model_name}' "
                    f"in branch {branch_id}: {e}"
                )
                continue

        return model_predictions if model_predictions else None

    def _collect_branch_predictions_unsafe(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        prediction_store: "Predictions",
        model_names: list[str],
        branch_id: int,
    ) -> dict[str, np.ndarray] | None:
        """Collect predictions WITHOUT OOF reconstruction (UNSAFE).

        ⚠️ WARNING: This causes DATA LEAKAGE when used for training.

        Args:
            dataset: Dataset for sample information.
            context: Execution context.
            prediction_store: Prediction storage.
            model_names: List of model names.
            branch_id: Branch identifier.

        Returns:
            Dictionary mapping model names to prediction arrays.
        """
        logger.warning(
            "⚠️ UNSAFE PREDICTION COLLECTION: Using training predictions directly. "
            "This causes DATA LEAKAGE - do NOT use for final model evaluation!"
        )

        current_step = getattr(context.state, 'step_number', float('inf'))
        n_total = dataset.num_samples

        # Get sample indices for both partitions
        train_context = context.with_partition('train')
        train_ids = dataset._indexer.x_indices(
            train_context.selector,
            include_augmented=True,
            include_excluded=False
        )

        test_context = context.with_partition('test')
        test_ids = dataset._indexer.x_indices(
            test_context.selector,
            include_augmented=False,
            include_excluded=False
        )

        model_predictions = {}

        for model_name in model_names:
            combined = np.full(n_total, np.nan)

            # Collect train partition predictions
            train_preds = self._get_unsafe_partition_predictions(
                prediction_store=prediction_store,
                model_name=model_name,
                partition="train",
                current_step=current_step,
            )

            if train_preds:
                for pred in train_preds:
                    y_pred = pred.get('y_pred')
                    sample_indices = pred.get('sample_indices')

                    if y_pred is None:
                        continue

                    y_pred = np.asarray(y_pred).flatten()

                    if sample_indices is not None:
                        if hasattr(sample_indices, 'tolist'):
                            sample_indices = sample_indices.tolist()
                        for i, sid in enumerate(sample_indices):
                            if i < len(y_pred) and int(sid) < n_total:
                                combined[int(sid)] = y_pred[i]

            # Collect test partition predictions
            test_preds = self._get_unsafe_partition_predictions(
                prediction_store=prediction_store,
                model_name=model_name,
                partition="test",
                current_step=current_step,
            )

            if test_preds:
                # Aggregate test predictions across folds
                test_aggregated: dict[int, list[float]] = {}

                for pred in test_preds:
                    y_pred = pred.get('y_pred')
                    sample_indices = pred.get('sample_indices')

                    if y_pred is None:
                        continue

                    y_pred = np.asarray(y_pred).flatten()

                    if sample_indices is not None:
                        if hasattr(sample_indices, 'tolist'):
                            sample_indices = sample_indices.tolist()
                        for i, sid in enumerate(sample_indices):
                            if i < len(y_pred):
                                sample_idx = int(sid)
                                if sample_idx not in test_aggregated:
                                    test_aggregated[sample_idx] = []
                                test_aggregated[sample_idx].append(y_pred[i])

                # Average across folds
                for sample_idx, values in test_aggregated.items():
                    if sample_idx < n_total:
                        combined[sample_idx] = np.mean(values)

            # Replace remaining NaN with 0
            combined = np.nan_to_num(combined, nan=0.0)
            model_predictions[model_name] = combined

        return model_predictions if model_predictions else None

    def _get_unsafe_partition_predictions(
        self,
        prediction_store: "Predictions",
        model_name: str,
        partition: str,
        current_step: int | float,
    ) -> list[dict[str, Any]]:
        """Get predictions for a model/partition without OOF.

        Helper for unsafe prediction collection.

        Args:
            prediction_store: Prediction storage.
            model_name: Model name.
            partition: Partition name.
            current_step: Current step for filtering.

        Returns:
            List of prediction dictionaries.
        """
        filter_kwargs: dict[str, Any] = {
            'model_name': model_name,
            'partition': partition,
            'load_arrays': True,
        }

        predictions = prediction_store.filter_predictions(**filter_kwargs)

        # Filter by step
        return [
            p for p in predictions
            if p.get('step_idx', 0) < current_step
        ]

    def _discover_branch_models(
        self,
        prediction_store: "Predictions",
        branch_id: int,
        context: "ExecutionContext",
        model_filter: list[str] | None = None,
    ) -> list[str]:
        """Discover models that have predictions in a branch.

        Queries the prediction store for models that ran in the specified
        branch and returns their names.

        Args:
            prediction_store: Prediction storage.
            branch_id: Branch ID to search for.
            context: Execution context for step filtering.
            model_filter: Optional list of model names to include.

        Returns:
            List of model names with predictions in the branch.
        """
        current_step = getattr(context.state, 'step_number', float('inf'))
        runtime = context.custom.get("_runtime_context")
        partition = "train" if runtime is not None and runtime.phase == ExecutionPhase.REFIT else "val"

        # Query prediction store for validation predictions in this branch
        branch_filter_kwargs: dict[str, Any] = {
            'branch_id': branch_id,
            'partition': partition,
            'load_arrays': False,
        }

        predictions = prediction_store.filter_predictions(**branch_filter_kwargs)

        # Filter by step (only include predictions from earlier steps)
        predictions = [
            p for p in predictions
            if p.get('step_idx', 0) < current_step
        ]

        # If no predictions with branch filter, try pre-branch models
        # (models trained before branch was created have branch_id=None)
        if not predictions:
            no_branch_filter_kwargs: dict[str, Any] = {
                'partition': partition,
                'load_arrays': False,
            }
            predictions = prediction_store.filter_predictions(**no_branch_filter_kwargs)
            predictions = [
                p for p in predictions
                if p.get('step_idx', 0) < current_step and p.get('branch_id') is None
            ]

        # Extract unique model names
        model_names = set()
        for pred in predictions:
            model_name = pred.get('model_name')
            if model_name:
                model_names.add(model_name)

        # Apply model filter if specified
        if model_filter:
            model_names = model_names.intersection(set(model_filter))

        return sorted(model_names)

    def _resolve_branch_index(
        self,
        branch_contexts: list[dict[str, Any]],
        branch_ref: int | str
    ) -> int:
        """Resolve a branch reference to its numeric index.

        Args:
            branch_contexts: List of branch context dictionaries.
            branch_ref: Branch index (int) or name (str).

        Returns:
            Numeric branch index.

        Raises:
            ValueError: If branch not found.
        """
        if isinstance(branch_ref, int):
            return branch_ref
        elif isinstance(branch_ref, str):
            for bc in branch_contexts:
                if bc.get("name") == branch_ref:
                    return int(bc["branch_id"])
            raise ValueError(f"Branch name '{branch_ref}' not found")
        else:
            raise ValueError(f"Invalid branch reference type: {type(branch_ref)}")

    @classmethod
    def merge_branches(
        cls,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        config: MergeConfig,
        prediction_store: Any | None = None,
        mode: str = "train",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Static method for programmatic merge (used by MetaModel).

        This class method allows MetaModelController to delegate to merge logic
        without going through the full step execution machinery. It provides
        the core branch merging functionality without modifying the context
        or requiring a step_info object.

        This is the key integration point for Phase 7: MetaModel Refactoring.

        Args:
            dataset: SpectroDataset with sample data.
            context: Execution context with branch_contexts and state.
            config: MergeConfig specifying what to merge.
            prediction_store: Prediction storage for model predictions.
                Required if config.collect_predictions is True.
            mode: Execution mode ("train" or "predict").

        Returns:
            Tuple of (merged_features, info_dict) where:
                - merged_features: 2D numpy array (n_samples, n_features)
                - info_dict: Dictionary with merge metadata including:
                    - "merged_shape": Shape of merged features
                    - "feature_branches_used": List of branch indices for features
                    - "prediction_branches_used": List of branch indices for predictions
                    - "models_used": List of model names (if predictions)
                    - "oof_reconstruction": Whether OOF was used (if predictions)
                    - "unsafe_merge": True if unsafe mode was used

        Raises:
            ValueError: If not in branch mode or config is invalid.
            ValueError: If prediction_store is None but predictions requested.

        Example:
            >>> from tests._legacy_controllers.merge import MergeController
            >>> from nirs4all.operators.data.merge import MergeConfig
            >>>
            >>> # Called from MetaModelController
            >>> config = MergeConfig(
            ...     collect_predictions=True,
            ...     prediction_branches="all",
            ... )
            >>> merged_X, info = MergeController.merge_branches(
            ...     dataset=dataset,
            ...     context=context,
            ...     config=config,
            ...     prediction_store=prediction_store,
            ... )
            >>> meta_model.fit(merged_X, y)

        Note:
            Unlike execute(), this method does NOT:
            - Exit branch mode (caller must handle this if needed)
            - Modify the context
            - Add merged features to the dataset
            - Return a StepOutput

            It simply performs the merge computation and returns the result.
        """
        # Create a controller instance for internal methods
        controller = cls()

        # Validate branch mode
        branch_contexts = context.custom.get("branch_contexts", [])
        in_branch_mode = context.custom.get("in_branch_mode", False)

        if not branch_contexts and not in_branch_mode:
            raise ValueError(
                "merge_branches requires active branch contexts. "
                "Use only after a branch step. "
                "[Error: MERGE-E020]"
            )

        n_branches = len(branch_contexts)

        # Validate branch indices in config
        controller._validate_branches(config, branch_contexts)

        # Log configuration
        controller._log_config(
            config=config,
            n_branches=n_branches,
            branch_contexts=branch_contexts,
            prediction_store=prediction_store,
            context=context,
        )

        merged_parts = []
        info: dict[str, Any] = {}

        # Collect features if requested
        if config.collect_features:
            feature_branches = config.get_feature_branches(n_branches)
            features_list, feature_info = controller._collect_features(
                dataset=dataset,
                branch_contexts=branch_contexts,
                branch_indices=feature_branches,
                on_missing=config.on_missing,
                on_shape_mismatch=config.on_shape_mismatch,
            )

            if features_list:
                merged_parts.extend(features_list)
                info["feature_shapes"] = feature_info.get("shapes", [])
                info["feature_branches_used"] = feature_info.get("branches_used", [])
                logger.debug(
                    f"merge_branches: Collected features from {len(features_list)} branches"
                )

        # Collect predictions if requested
        if config.collect_predictions:
            predictions_array, pred_info = controller._collect_predictions(
                dataset=dataset,
                context=context,
                branch_contexts=branch_contexts,
                config=config,
                prediction_store=prediction_store,
                mode=mode,
            )

            if predictions_array is not None and predictions_array.size > 0:
                merged_parts.append(predictions_array)
                info["prediction_shape"] = predictions_array.shape
                info["prediction_models_used"] = pred_info.get("models_used", [])
                info["prediction_branches_used"] = pred_info.get("branches_used", [])
                info["oof_reconstruction"] = pred_info.get("oof_reconstruction", True)
                info["models_used"] = pred_info.get("models_used", [])
                logger.debug(
                    f"merge_branches: Collected predictions: shape={predictions_array.shape}"
                )

        # Include original pre-branch features if requested
        if config.include_original:
            original_features = controller._get_original_features(dataset, context)
            if original_features is not None:
                merged_parts.insert(0, original_features)
                info["include_original"] = True
                info["original_shape"] = original_features.shape

        # Concatenate all parts
        if not merged_parts:
            raise ValueError(
                "merge_branches resulted in empty output - check configuration. "
                "[Error: MERGE-E012]"
            )

        merged_features = np.concatenate(merged_parts, axis=1)
        info["merged_shape"] = merged_features.shape

        # Add unsafe warning if applicable
        if config.unsafe:
            info["unsafe_merge"] = True
            logger.warning(
                "⚠️ UNSAFE MERGE: OOF reconstruction disabled. "
                "Training predictions used directly, causing DATA LEAKAGE."
            )

        logger.info(
            f"merge_branches completed: shape={merged_features.shape}"
            f"{' [UNSAFE]' if config.unsafe else ''}"
        )

        return merged_features, info

    @classmethod
    def build_config_from_meta_model(
        cls,
        meta_operator: Any,
        context: "ExecutionContext",
        branch_contexts: list[dict[str, Any]] | None = None,
    ) -> MergeConfig:
        """Build MergeConfig from MetaModel operator parameters.

        Translates MetaModel configuration to an equivalent MergeConfig
        for use with merge_branches(). This enables MetaModel to delegate
        to the centralized merge logic.

        This is a helper for Phase 7: MetaModel Refactoring.

        Args:
            meta_operator: MetaModel operator instance with configuration.
            context: Execution context with branch info.
            branch_contexts: Optional branch contexts for branch resolution.

        Returns:
            MergeConfig equivalent to the MetaModel's configuration.

        Example:
            >>> config = MergeController.build_config_from_meta_model(
            ...     meta_operator=meta_model,
            ...     context=context,
            ... )
            >>> merged_X, info = MergeController.merge_branches(
            ...     dataset=dataset,
            ...     context=context,
            ...     config=config,
            ...     prediction_store=prediction_store,
            ... )
        """
        from nirs4all.operators.models.meta import BranchScope

        config = MergeConfig(collect_predictions=True)

        # Map source_models
        source_models = getattr(meta_operator, 'source_models', 'all')
        if source_models == "all":
            config.prediction_branches = "all"
        elif isinstance(source_models, list):
            config.model_filter = source_models

        # Map branch_scope
        stacking_config = getattr(meta_operator, 'stacking_config', None)
        if stacking_config is not None:
            branch_scope = getattr(stacking_config, 'branch_scope', BranchScope.CURRENT_ONLY)
            if branch_scope == BranchScope.ALL_BRANCHES:
                config.prediction_branches = "all"
            elif branch_scope == BranchScope.CURRENT_ONLY:
                # Keep current branch only
                current_branch_id = getattr(context.selector, 'branch_id', None)
                if current_branch_id is not None and branch_contexts:
                    config.prediction_branches = [current_branch_id]
                else:
                    config.prediction_branches = "all"

        # Map use_proba
        config.use_proba = getattr(meta_operator, 'use_proba', False)

        # Map include_features if present (new capability)
        if getattr(meta_operator, 'include_features', False):
            config.collect_features = True
            config.include_original = True

        return config


__all__ = [
    "MergeController",
    "MergeConfigParser",
    "ModelSelector",
    "PredictionAggregator",
    "AsymmetricBranchAnalyzer",
    "BranchAnalysisResult",
    "AsymmetryReport",
    "SourceMergeConfig",
    # Phase 2: Disjoint sample branch merging
    "DisjointBranchAnalysis",
    "DisjointMergeResult",
    "is_disjoint_branch",
    "detect_disjoint_branches",
    # Phase 3: Disjoint merge metadata
    "DisjointBranchInfo",
    "DisjointMergeMetadata",
]
