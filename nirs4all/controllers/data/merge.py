"""Merge the features of duplication branches, or of several sources, into one feature matrix.

DAG-ML runs the merges of a pipeline. This controller prepares the two feature
merges that precede a graph or that an archive repeats:

- the features of duplication branches before a sample augmentation;
- the sources of a dataset in the fitted preprocessing of archives written by
  releases up to 1.6.1, which ``BundleLoader`` still reads.

It refuses every other merge.

Example:
    >>> pipeline = [
    ...     {"branch": [[SNV()], [MSC()]]},
    ...     {"merge": "features"},
    ...     {"sample_augmentation": {"transformers": [noise], "count": 1}},
    ...     KFold(5),
    ...     PLSRegression(n_components=10),
    ... ]

Keywords: "merge", "merge_sources". "merge_predictions" is matched and refused.

Priority: 5 (same as BranchController)
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.models.stacking.classification import validate_scalar_prediction_targets
from nirs4all.controllers.registry import register_controller
from nirs4all.core.logging import get_logger
from nirs4all.operators.data.merge import (
    BranchPredictionConfig,
    BranchType,
    MergeConfig,
    MetaFeaturePlan,
    SourceIncompatibleStrategy,
    SourceMergeConfig,
    SourceMergeStrategy,
    StackingFitContract,
)
from nirs4all.pipeline.execution.result import StepOutput

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.steps.parser import ParsedStep

logger = get_logger(__name__)

# =============================================================================
# Phase 2 (Disjoint Sample Branch Merging): Detection and Analysis
# =============================================================================

@dataclass
class DisjointBranchAnalysis:
    """Analysis result for disjoint sample branches.

    Attributes:
        is_disjoint: Whether branches have disjoint sample sets.
        branch_type: Type of disjoint branching (metadata_partitioner, sample_partitioner).
        branch_sample_counts: Dict mapping branch_id to sample count.
        branch_sample_indices: Dict mapping branch_id to list of sample indices.
        total_samples: Total unique samples across all branches.
        partition_column: Metadata column used for partitioning (if metadata_partitioner).
    """
    is_disjoint: bool
    branch_type: BranchType | None
    branch_sample_counts: dict[int, int]
    branch_sample_indices: dict[int, list[int]]
    total_samples: int
    partition_column: str | None = None


def detect_disjoint_branches(
    branch_contexts: list[dict[str, Any]]
) -> DisjointBranchAnalysis:
    """Detect if branches represent disjoint sample partitions.

    Examines branch contexts to determine if they were created by a
    partitioning controller (metadata_partitioner or sample_partitioner).

    Args:
        branch_contexts: List of branch context dictionaries.

    Returns:
        DisjointBranchAnalysis with detection results.
    """
    if not branch_contexts:
        return DisjointBranchAnalysis(
            is_disjoint=False,
            branch_type=None,
            branch_sample_counts={},
            branch_sample_indices={},
            total_samples=0,
        )

    # Check if any branch has partition info
    has_disjoint = False
    branch_type = None
    branch_sample_counts = {}
    branch_sample_indices = {}
    partition_column = None
    all_sample_indices = set()

    for bc in branch_contexts:
        branch_id = bc["branch_id"]
        context = bc.get("context")
        partition_info = bc.get("partition_info", {})

        # Check for partition indicators in context.custom
        custom = context.custom if context else {}

        sample_indices = None

        # Check for sample_partition (SamplePartitionerController)
        if "sample_partition" in custom:
            has_disjoint = True
            branch_type = BranchType.SAMPLE_PARTITIONER
            partition = custom["sample_partition"]
            sample_indices = partition.get("all_sample_indices", partition.get("sample_indices", []))

        # Check partition_info (fallback, from both controllers)
        elif "sample_indices" in partition_info:
            has_disjoint = True
            # Determine type from partition_info
            branch_type = BranchType.SAMPLE_PARTITIONER if partition_info.get("type") in ("outliers", "inliers") else BranchType.METADATA_PARTITIONER
            sample_indices = partition_info.get("sample_indices", [])

        if sample_indices is not None:
            branch_sample_counts[branch_id] = len(sample_indices)
            branch_sample_indices[branch_id] = sample_indices
            all_sample_indices.update(sample_indices)

    # If no disjoint branches found, return non-disjoint result
    if not has_disjoint:
        return DisjointBranchAnalysis(
            is_disjoint=False,
            branch_type=BranchType.COPY,
            branch_sample_counts={},
            branch_sample_indices={},
            total_samples=0,
        )

    return DisjointBranchAnalysis(
        is_disjoint=True,
        branch_type=branch_type,
        branch_sample_counts=branch_sample_counts,
        branch_sample_indices=branch_sample_indices,
        total_samples=len(all_sample_indices),
        partition_column=partition_column,
    )

class MergeConfigParser:
    """Parser for merge step configurations.

    Handles all syntax variants and normalizes them to MergeConfig.

    Supported syntaxes:
        - Simple string: "features", "predictions", "all"
        - Dict with keys: {"features": ..., "predictions": ..., ...}
        - Legacy format: {"predictions": [0, 1]}
        - Per-branch format: {"predictions": [{"branch": 0, ...}]}
    """

    @classmethod
    def parse(cls, raw_config: Any) -> MergeConfig:
        """Parse raw merge configuration into MergeConfig.

        Args:
            raw_config: The value from {"merge": raw_config}

        Returns:
            Normalized MergeConfig instance.

        Raises:
            ValueError: If configuration format is invalid.
        """
        if isinstance(raw_config, str):
            return cls._parse_simple_string(raw_config)
        elif isinstance(raw_config, dict):
            return cls._parse_dict(raw_config)
        elif isinstance(raw_config, MergeConfig):
            return raw_config
        else:
            raise ValueError(
                f"Invalid merge config type: {type(raw_config).__name__}. "
                f"Expected string, dict, or MergeConfig."
            )

    @classmethod
    def _parse_simple_string(cls, mode_str: str) -> MergeConfig:
        """Parse simple string mode: "features", "predictions", "all", or "concat".

        Args:
            mode_str: One of "features", "predictions", "all", "concat"

        Returns:
            MergeConfig for the specified mode.

        Raises:
            ValueError: If mode_str is not recognized.
        """
        # Simple string syntax uses output_as="features" by default (legacy behavior)
        # This concatenates all features horizontally into a single feature matrix
        if mode_str == "features":
            return MergeConfig(collect_features=True, output_as="features")
        elif mode_str == "predictions":
            return MergeConfig(collect_predictions=True, output_as="features")
        elif mode_str == "all":
            return MergeConfig(collect_features=True, collect_predictions=True, output_as="features")
        elif mode_str == "concat":
            # Phase 5: concat mode for separation branches
            # Reassembles samples from separation branches in original order
            # This is the appropriate merge for by_tag, by_metadata, by_filter separation branches
            return MergeConfig(collect_features=True, output_as="features", is_separation_merge=True)
        else:
            raise ValueError(
                f"Unknown merge mode: '{mode_str}'. "
                f"Expected 'features', 'predictions', 'all', or 'concat'."
            )

    @classmethod
    def _parse_dict(cls, config_dict: dict[str, Any]) -> MergeConfig:
        """Parse dictionary configuration.

        Handles:
            - {"features": ...}: Feature collection config
            - {"predictions": ...}: Prediction collection config
            - {"sources": "concat"|"stack"|"dict"}: Source merge (Phase 5)
            - {"concat": True}: Separation branch merge (Phase 5)
            - Global options: include_original, on_missing, unsafe, output_as
            - Per-branch prediction configs

        Args:
            config_dict: Dictionary configuration

        Returns:
            MergeConfig for the specified configuration.
        """
        if "use_proba" in config_dict:
            raise ValueError(
                "merge.use_proba is not a pipeline option; declare predictions={branches: ..., proba: true} "
                "or proba in each branch prediction configuration"
            )
        config = MergeConfig()

        # Phase 5: Check for source merge configuration
        # {"merge": {"sources": "concat"|"stack"|"dict"}} or
        # {"merge": {"sources": {"strategy": "stack", ...}}}
        if "sources" in config_dict:
            source_spec = config_dict["sources"]
            config.source_merge = cls._parse_source_merge_spec(source_spec)
            # Source merge can be standalone or combined with other merge modes
            # If standalone, we're done
            has_other_keys = any(
                k in config_dict for k in ("features", "predictions", "concat")
            )
            if not has_other_keys:
                cls._parse_late_fusion_contracts(config, config_dict)
                config.validate_relation_safety()
                return config

        # Phase 5: Check for separation branch merge (concat mode)
        # {"merge": {"concat": True}} or {"merge": "concat"}
        if config_dict.get("concat") is True:
            config.collect_features = True
            config.is_separation_merge = True

        # Parse features configuration
        if "features" in config_dict:
            config.collect_features = True
            feat_spec = config_dict["features"]
            config.feature_branches = cls._parse_branch_spec(feat_spec)

        # Parse predictions configuration
        if "predictions" in config_dict:
            config.collect_predictions = True
            pred_spec = config_dict["predictions"]
            config = cls._parse_predictions_spec(config, pred_spec)

        # Parse global options
        config.include_original = config_dict.get("include_original", False)
        config.on_missing = config_dict.get("on_missing", "error")
        config.on_shape_mismatch = config_dict.get("on_shape_mismatch", "error")
        config.unsafe = config_dict.get("unsafe", False)
        config.output_as = config_dict.get("output_as", "features")
        config.source_names = config_dict.get("source_names")
        cls._parse_late_fusion_contracts(config, config_dict)
        config.validate_relation_safety()

        # Parse disjoint sample branch merge options (Phase 2)
        config.n_columns = config_dict.get("n_columns")
        config.select_by = config_dict.get("select_by", "mse")

        # Validate at least one collection mode is enabled (unless source merge)
        if (not config.collect_features and not config.collect_predictions
                and config.source_merge is None):
            raise ValueError(
                "Merge config must specify at least one of 'features', 'predictions', or 'sources'. "
                f"Got keys: {list(config_dict.keys())}"
            )

        return config

    @staticmethod
    def _parse_late_fusion_contracts(config: MergeConfig, config_dict: dict[str, Any]) -> None:
        """Attach replayable late-fusion contracts from merge config."""
        if "meta_feature_plan" in config_dict:
            meta_plan = config_dict["meta_feature_plan"]
            config.meta_feature_plan = meta_plan if isinstance(meta_plan, MetaFeaturePlan) else MetaFeaturePlan.from_dict(meta_plan)
        if "stacking_fit_contract" in config_dict:
            stacking_contract = config_dict["stacking_fit_contract"]
            config.stacking_fit_contract = (
                stacking_contract
                if isinstance(stacking_contract, StackingFitContract)
                else StackingFitContract.from_dict(stacking_contract)
            )

    @classmethod
    def _parse_source_merge_spec(
        cls, source_spec: str | dict[str, Any]
    ) -> SourceMergeConfig:
        """Parse source merge specification.

        Args:
            source_spec: Source merge configuration:
                - "concat": Simple concatenation
                - "stack": Stack along source axis
                - "dict": Keep as dictionary
                - {"strategy": "stack", "sources": [...], ...}: Full config

        Returns:
            SourceMergeConfig for the specified configuration.
        """
        if isinstance(source_spec, str):
            return SourceMergeConfig(strategy=source_spec)
        elif isinstance(source_spec, dict):
            return SourceMergeConfig(
                strategy=source_spec.get("strategy", "concat"),
                sources=source_spec.get("sources", "all"),
                on_incompatible=source_spec.get("on_incompatible", "error"),
                output_name=source_spec.get("output_name", "merged"),
                preserve_source_info=source_spec.get("preserve_source_info", True),
            )
        else:
            raise ValueError(
                f"Invalid source merge specification: {source_spec}. "
                f"Expected string ('concat', 'stack', 'dict') or dict with 'strategy' key."
            )

    @classmethod
    def _parse_branch_spec(
        cls,
        spec: str | list[int] | dict[str, Any]
    ) -> str | list[int]:
        """Parse branch specification for features.

        Args:
            spec: Branch specification:
                - "all": All branches
                - [0, 1, 2]: Specific branch indices
                - {"branches": [0, 1]}: Dict with branches key

        Returns:
            "all" or list of branch indices.
        """
        if spec == "all" or spec is True:
            return "all"
        elif isinstance(spec, list):
            # Validate all are integers
            if not all(isinstance(i, int) for i in spec):
                raise ValueError(
                    f"Branch indices must be integers, got: {spec}"
                )
            return spec
        elif isinstance(spec, dict):
            if "branches" in spec:
                return cls._parse_branch_spec(spec["branches"])
            else:
                return "all"
        else:
            raise ValueError(
                f"Invalid branch specification: {spec}. "
                f"Expected 'all', list of indices, or dict with 'branches' key."
            )

    @classmethod
    def _parse_predictions_spec(
        cls,
        config: MergeConfig,
        pred_spec: str | list | dict
    ) -> MergeConfig:
        """Parse predictions specification.

        Handles:
            - "all": All predictions from all branches
            - [0, 1, 2]: Simple branch indices (legacy)
            - [{"branch": 0, ...}]: Per-branch configuration (advanced)
            - {"branches": [...], "models": [...], ...}: Dict format

        Args:
            config: MergeConfig to update
            pred_spec: Predictions specification

        Returns:
            Updated MergeConfig.
        """
        if pred_spec == "all" or pred_spec is True:
            config.prediction_branches = "all"
            return config

        elif isinstance(pred_spec, list):
            # Check if it's a list of branch configs or branch indices
            if len(pred_spec) == 0:
                raise ValueError("Predictions branch list cannot be empty")

            # Detect if this is a list of per-branch configs (dicts with keys)
            # vs a list of branch indices (integers)
            has_dicts = any(isinstance(item, dict) for item in pred_spec)

            if has_dicts:
                # Per-branch configuration: all items must be dicts with 'branch' key
                config.prediction_configs = [
                    cls._parse_branch_prediction_config(item)
                    for item in pred_spec
                ]
            else:
                # Legacy: list of branch indices
                if not all(isinstance(i, int) for i in pred_spec):
                    raise ValueError(
                        f"Prediction branch indices must be integers, got: {pred_spec}"
                    )
                config.prediction_branches = pred_spec
            return config

        elif isinstance(pred_spec, dict):
            # Dict format with branches, models, proba keys
            if "branches" in pred_spec:
                config.prediction_branches = cls._parse_branch_spec(
                    pred_spec["branches"]
                )
            if "models" in pred_spec:
                config.model_filter = pred_spec["models"]
            if "proba" in pred_spec:
                config.use_proba = pred_spec["proba"]
            return config

        else:
            raise ValueError(
                f"Invalid predictions specification: {pred_spec}. "
                f"Expected 'all', list of indices, list of configs, or dict."
            )

    @classmethod
    def _parse_branch_prediction_config(
        cls,
        item: dict[str, Any]
    ) -> BranchPredictionConfig:
        """Parse a single per-branch prediction configuration.

        Args:
            item: Dict with 'branch' key and optional select, metric, aggregate, etc.

        Returns:
            BranchPredictionConfig instance.

        Raises:
            ValueError: If 'branch' key is missing.
        """
        if "branch" not in item:
            raise ValueError(
                f"Per-branch prediction config must have 'branch' key, "
                f"got: {list(item.keys())}"
            )

        return BranchPredictionConfig(
            branch=item["branch"],
            select=item.get("select", "all"),
            metric=item.get("metric"),
            aggregate=item.get("aggregate", "separate"),
            weight_metric=item.get("weight_metric"),
            proba=item.get("proba", False),
            sources=item.get("sources", "all"),
        )

@register_controller
class MergeController(OperatorController):
    """Controller for merging branch outputs and exiting branch mode.

    This controller is the CORE PRIMITIVE for branch combination. It:
    1. Collects features and/or predictions from specified branches
    2. Performs horizontal concatenation of features
    3. Performs OOF reconstruction for predictions (mandatory unless unsafe=True)
    4. Creates a unified "merged" processing in the dataset
    5. ALWAYS clears branch contexts and exits branch mode

    Supported Keywords:
        - "merge": Branch merging (features/predictions/both)
        - "merge_sources": Source merging (multi-source datasets) [Phase 9]
        - "merge_predictions": refused

    OOF Safety:
        When predictions are merged, OOF reconstruction is MANDATORY by default.
        This prevents data leakage when the merged output is used for training.
        Set `unsafe=True` to disable OOF (generates prominent warnings).

    Relationship to MetaModel:
        MetaModel internally uses MergeController for data preparation, then
        trains the meta-learner. Users can achieve the same result with:
            {"merge": "predictions"}, {"model": Ridge()}
        which is equivalent to:
            {"model": MetaModel(Ridge())}

    Attributes:
        priority: Controller priority (5 = same as BranchController).
        SUPPORTED_KEYWORDS: Set of keywords this controller handles.
    """

    priority = 5
    SUPPORTED_KEYWORDS = {"merge", "merge_sources", "merge_predictions"}

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        """Check if the step matches the merge controller.

        Args:
            step: Original step configuration
            operator: Deserialized operator
            keyword: Step keyword

        Returns:
            True if keyword is one of the supported merge keywords.
        """
        return keyword in cls.SUPPORTED_KEYWORDS

    @classmethod
    def use_multi_source(cls) -> bool:
        """Merge controller supports multi-source datasets."""
        return True

    @classmethod
    def supports_prediction_mode(cls) -> bool:
        """Merge controller should execute in prediction mode."""
        return True

    def execute(
        self,
        step_info: "ParsedStep",
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute the merge step with keyword dispatch.

        Dispatches to appropriate handler based on the step keyword:
        - "merge": Branch merging (features/predictions/both)
        - "merge_sources": Source merging
        - "merge_predictions": refused

        Phase 2 implementation provides:
        - Configuration parsing
        - Branch validation
        - Branch mode exit
        - Keyword dispatch framework

        Subsequent phases will add:
        - Feature collection (Phase 3)
        - Prediction OOF reconstruction (Phase 4)
        - Per-branch selection/aggregation (Phase 5)
        - Source merge implementation (Phase 9)

        Args:
            step_info: Parsed step containing merge configuration
            dataset: Dataset to operate on
            context: Pipeline execution context
            runtime_context: Runtime infrastructure context
            source: Data source index
            mode: Execution mode ("train" or "predict")
            loaded_binaries: Pre-loaded binary objects for prediction mode
            prediction_store: External prediction store for model predictions

        Returns:
            Tuple of (updated_context, StepOutput)

        Raises:
            ValueError: If not in branch mode or configuration is invalid.
            NotImplementedError: For merge_predictions or the predictions of separated rows.
        """
        # Determine which keyword was used
        keyword = step_info.keyword

        # Dispatch to appropriate handler
        if keyword == "merge":
            return self._execute_branch_merge(
                step_info, dataset, context, runtime_context,
                source, mode, loaded_binaries, prediction_store
            )
        elif keyword == "merge_sources":
            return self._execute_source_merge(
                step_info, dataset, context, runtime_context,
                source, mode, loaded_binaries, prediction_store
            )
        elif keyword == "merge_predictions":
            raise NotImplementedError("merge_predictions has no controller implementation. Use a merge step with 'predictions' after a branch step.")
        else:
            raise ValueError(
                f"Unknown merge keyword: '{keyword}'. "
                f"Supported: {self.SUPPORTED_KEYWORDS}"
            )

    def _resolve_auto_merge(
        self,
        raw_config: Any,
        context: "ExecutionContext",
    ) -> Any:
        """Resolve auto-detect merge syntax to an explicit merge configuration.

        Translates user-friendly shorthand merge values into concrete merge
        configurations by inspecting the branch context flags set by
        BranchController.

        Supported auto-detect syntaxes:
            - ``"auto"``: Explicit auto-detect string
            - ``True``: Simplest possible merge syntax
            - ``{"branch": ...}``: Dict with "branch" key and no explicit
              merge keys (features, predictions, sources, concat)

        Auto-detection mappings based on context.custom:
            - separation_type == "by_source" -> {"sources": "concat"}
            - branch_type == "separation" (by_tag/by_metadata/by_filter) -> "concat"
            - branch_type == "duplication" -> "features"

        Args:
            raw_config: The raw value from {"merge": raw_config}.
            context: Pipeline execution context with branch flags.

        Returns:
            Resolved merge configuration value suitable for MergeConfigParser.parse().

        Raises:
            ValueError: If auto-detection is requested but no branch context exists.
        """
        is_auto = (
            raw_config is True
            or raw_config == "auto"
            or (isinstance(raw_config, dict) and "branch" in raw_config
                and not any(k in raw_config for k in ("features", "predictions", "sources", "concat")))
        )

        if not is_auto:
            return raw_config

        in_branch_mode = context.custom.get("in_branch_mode", False)
        if not in_branch_mode:
            raise ValueError(
                "Auto-detect merge (\"auto\", True, or {\"branch\": ...}) requires an active "
                "branch context. Use merge only after a branch step."
            )

        in_source_branch_mode = context.custom.get("in_source_branch_mode", False)
        separation_type = context.custom.get("separation_type")
        branch_type = context.custom.get("branch_type", "duplication")

        resolved: str | dict[str, str]
        if in_source_branch_mode or separation_type == "by_source":
            resolved = {"sources": "concat"}
            logger.info("Auto-detected merge strategy: {\"sources\": \"concat\"} (source branch)")
        elif branch_type == "separation":
            resolved = "concat"
            logger.info(f"Auto-detected merge strategy: \"concat\" (separation branch, {separation_type})")
        else:
            resolved = "features"
            logger.info("Auto-detected merge strategy: \"features\" (duplication branch)")

        return resolved

    def _execute_branch_merge(
        self,
        step_info: "ParsedStep",
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute branch merge operation.

        Combines outputs from multiple branches and exits branch mode.

        Supports auto-detection via ``"auto"``, ``True``, or ``{"branch": ...}``
        syntaxes which resolve to the appropriate strategy based on the active
        branch context (see ``_resolve_auto_merge``).

        Args:
            step_info: Parsed step containing merge configuration
            dataset: Dataset to operate on
            context: Pipeline execution context
            runtime_context: Runtime infrastructure context
            source: Data source index
            mode: Execution mode ("train" or "predict")
            loaded_binaries: Pre-loaded binary objects for prediction mode
            prediction_store: External prediction store for model predictions

        Returns:
            Tuple of (updated_context, StepOutput)
        """
        # Parse configuration (with auto-detection for "auto", True, {"branch": ...})
        raw_config = step_info.original_step.get("merge")
        raw_config = self._resolve_auto_merge(raw_config, context)
        config = MergeConfigParser.parse(raw_config)

        if config.collect_predictions:
            validate_scalar_prediction_targets(dataset)
        context.custom["_runtime_context"] = runtime_context

        # Phase 5: Handle source merge within merge keyword
        # {"merge": {"sources": "concat"|"stack"|"dict"}}
        if config.source_merge is not None:
            return self._execute_source_merge_from_config(
                step_info=step_info,
                dataset=dataset,
                context=context,
                runtime_context=runtime_context,
                source=source,
                mode=mode,
                source_merge_config=config.source_merge,
                meta_feature_plan=config.meta_feature_plan,
                loaded_binaries=loaded_binaries,
                prediction_store=prediction_store,
            )

        # Check for source_branch mode (different from regular branch mode)
        in_source_branch_mode = context.custom.get("in_source_branch_mode", False)
        source_branch_contexts = context.custom.get("source_branch_contexts", [])

        if in_source_branch_mode and not config.collect_predictions:
            return self._execute_source_branch_merge(
                step_info=step_info,
                dataset=dataset,
                context=context,
                runtime_context=runtime_context,
                source=source,
                mode=mode,
                config=config,
                source_contexts=source_branch_contexts,
                loaded_binaries=loaded_binaries,
                prediction_store=prediction_store,
            )

        # Validate branch mode
        branch_contexts = context.custom.get("branch_contexts", [])
        in_branch_mode = context.custom.get("in_branch_mode", False)

        if not branch_contexts and not in_branch_mode:
            raise ValueError(
                "merge requires active branch contexts. "
                "Use merge only after a branch step. "
                "[Error: MERGE-E020]"
            )

        n_branches = len(branch_contexts)
        logger.info(f"Merge step: mode={config.get_merge_mode().value}, branches={n_branches}")

        # Phase 5: Detect branch type from context
        # Branch type is set by BranchController when using separation modes
        branch_type = context.custom.get("branch_type", "duplication")

        # Phase 5: Validate merge strategy matches branch type
        self._validate_branch_type_merge_strategy(
            config=config,
            branch_type=branch_type,
            branch_contexts=branch_contexts,
        )

        # Separated rows are joined in sample order instead of side by side.
        disjoint_analysis = detect_disjoint_branches(branch_contexts)
        if disjoint_analysis.is_disjoint:
            if config.collect_predictions or mode in ("predict", "explain"):
                raise NotImplementedError("MergeController joins only the training features of separation branches. DAG-ML joins their predictions.")
            return self._execute_disjoint_branch_merge(
                dataset=dataset,
                context=context,
                config=config,
                branch_contexts=branch_contexts,
                disjoint_analysis=disjoint_analysis,
            )

        # Validate branch indices
        self._validate_branches(config, branch_contexts)

        # Log configuration (Phase 6: enhanced with asymmetric analysis)
        self._log_config(
            config=config,
            n_branches=n_branches,
            branch_contexts=branch_contexts,
            prediction_store=prediction_store,
            context=context,
        )

        # Collect merged data (features + predictions + original)
        merged_parts, merge_info = self._collect_branch_merge_parts(
            dataset=dataset,
            context=context,
            branch_contexts=branch_contexts,
            config=config,
            n_branches=n_branches,
            mode=mode,
            prediction_store=prediction_store,
        )

        # Check if this is a source branch merge (branches came from source_branch)
        is_source_branch_merge = context.custom.get("in_source_branch_mode", False)

        # Handle output_as strategy (mutates dataset + merge_info)
        self._apply_branch_merge_output(
            dataset=dataset,
            context=context,
            config=config,
            n_branches=n_branches,
            branch_contexts=branch_contexts,
            merged_parts=merged_parts,
            merge_info=merge_info,
            is_source_branch_merge=is_source_branch_merge,
        )
        self._attach_relation_meta_feature_plan(dataset, config.meta_feature_plan)

        # ALWAYS exit branch mode (both regular and source_branch) and
        # re-sync context processing with the new dataset processing names
        result_context = self._finalize_branch_merge_context(context, dataset)

        if mode == "train":
            self._merge_fold_plans(dataset, result_context, branch_contexts, merged_parts, merge_info, config.output_as)

        # Build metadata with serialized config for prediction mode reproducibility
        metadata = self._build_branch_merge_metadata(config, n_branches, merge_info)

        logger.success(
            f"Merge step completed: exited branch mode. "
            f"Features={config.collect_features}, Predictions={config.collect_predictions}"
            f"{' [UNSAFE]' if config.unsafe else ''}"
        )

        return result_context, StepOutput(metadata=metadata)

    def _refuse_merge(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse a merge that only DAG-ML runs."""
        raise NotImplementedError("Use nirs4all.run to merge predictions, separation branches and source branches through DAG-ML.")

    _collect_predictions = _refuse_merge
    _get_original_features = _refuse_merge
    _execute_disjoint_branch_merge: Callable[..., tuple["ExecutionContext", StepOutput]] = _refuse_merge
    _execute_source_branch_merge: Callable[..., tuple["ExecutionContext", StepOutput]] = _refuse_merge

    def _merge_fold_plans(self, dataset, context, branches, parts, info, output_as):
        """Keep selected raw feature blocks in the same order as the merge."""
        prefix = context.custom.pop("cv_preprocessing", None)
        plans = [prefix] if info.get("include_original") else []
        for index in info.get("feature_branches_used", []):
            branch = self._get_branch_context(branches, index)
            assert branch is not None
            child = branch.get("context")
            plan = child.custom.get("cv_preprocessing") if child is not None else None
            if plan is not None and info.get("source_branch_merge"):
                plan.replay.context.custom["_current_source_idx"] = index
                plan.replay.context.selector.processing = child.selector.processing
            plans.append(plan)
        first_plan = next((part for part in plans if part is not None), None)
        if first_plan is None:
            return
        if output_as != "features":
            raise ValueError("Fold-local branch feature merge is unsupported for non-matrix outputs")
        merged = first_plan.capture(dataset, context)
        merged.replay.input_step = min(plan.replay.start_step for plan in plans if plan is not None)
        merged.replay.shared_branch_input = not info.get("source_branch_merge") and not info.get("prediction_shape")
        if info.get("prediction_shape"):
            plans.append(None)
        merged.branches = [(part.shape[1], plan) for part, plan in zip(parts, plans, strict=True)]
        context.custom["cv_preprocessing"] = merged

    def _collect_branch_merge_parts(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        branch_contexts: list[dict[str, Any]],
        config: MergeConfig,
        n_branches: int,
        mode: str,
        prediction_store: Any | None,
    ) -> tuple[list[Any], dict[str, Any]]:
        """Collect the data parts that make up a (non-disjoint) branch merge.

        Gathers, in order: per-branch features (Phase 3), merged predictions
        (Phase 4), and the optional original pre-branch features. Mirrors the
        original inline accumulation exactly, including ordering and logging.

        Shared state in: ``dataset``, ``context``, ``branch_contexts``,
        ``config``, ``n_branches``, ``mode``, ``prediction_store``.
        Shared state out: ``(merged_parts, merge_info)`` consumed by
        :meth:`_apply_branch_merge_output`.
        """
        merged_parts: list[Any] = []
        merge_info: dict[str, Any] = {}

        # Phase 3: Feature merging
        if config.collect_features:
            feature_branches = config.get_feature_branches(n_branches)
            # When output_as="sources", preserve the preprocessing dimension (3D layout)
            # Otherwise flatten to 2D for horizontal concatenation
            preserve_preprocessing = config.output_as == "sources"
            features_list, feature_info = self._collect_features(
                dataset=dataset,
                branch_contexts=branch_contexts,
                branch_indices=feature_branches,
                on_missing=config.on_missing,
                on_shape_mismatch=config.on_shape_mismatch,
                preserve_preprocessing=preserve_preprocessing,
            )

            if features_list:
                merged_parts.extend(features_list)
                merge_info["feature_shapes"] = feature_info.get("shapes", [])
                merge_info["feature_branches_used"] = feature_info.get("branches_used", [])
                logger.info(
                    f"  Collected features from {len(features_list)} branches: "
                    f"shapes={feature_info.get('shapes', [])}"
                )

        # Phase 4: Prediction merging
        if config.collect_predictions:
            predictions_array, pred_info = self._collect_predictions(
                dataset=dataset,
                context=context,
                branch_contexts=branch_contexts,
                config=config,
                prediction_store=prediction_store,
                mode=mode,
            )

            if predictions_array is not None and predictions_array.size > 0:
                merged_parts.append(predictions_array)
                merge_info["prediction_shape"] = predictions_array.shape
                merge_info["prediction_models_used"] = pred_info.get("models_used", [])
                merge_info["prediction_branches_used"] = pred_info.get("branches_used", [])
                merge_info["oof_reconstruction"] = pred_info.get("oof_reconstruction", True)
                merge_info["prediction_selection"] = pred_info.get("selection_info", [])
                if pred_info.get("refit_reconstruction"):
                    merge_info["refit_reconstruction"] = True
                    merge_info["selection_source_pipeline_id"] = pred_info["selection_source_pipeline_id"]
                logger.info(
                    f"  Collected predictions: shape={predictions_array.shape}, "
                    f"models={pred_info.get('models_used', [])}"
                )

        # Include original pre-branch features if requested
        if config.include_original:
            original_features = self._get_original_features(dataset, context)
            if original_features is not None:
                # Prepend original features
                merged_parts.insert(0, original_features)
                merge_info["include_original"] = True
                merge_info["original_shape"] = original_features.shape
                logger.info(
                    f"  Prepended original features: shape={original_features.shape}"
                )

        return merged_parts, merge_info

    def _apply_branch_merge_output(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        config: MergeConfig,
        n_branches: int,
        branch_contexts: list[dict[str, Any]],
        merged_parts: list[Any],
        merge_info: dict[str, Any],
        is_source_branch_merge: bool,
    ) -> None:
        """Apply the ``output_as`` strategy to the collected merge parts.

        Dispatches on ``config.output_as`` ("sources"/"dict"/"features") when
        ``merged_parts`` is non-empty, otherwise warns. Mutates ``dataset``
        (adding merged features / consolidating sources) and ``merge_info``
        (recording shapes/keys) in place; returns nothing.

        Note: the ``output_as == "dict"`` branch builds a throwaway
        ``result_context`` exactly as the original did. That value was already
        discarded by the unconditional reassignment in the caller, so it stays
        a local here and is intentionally not returned (behavior-preserving).
        """
        # Handle output_as strategy
        if merged_parts:
            if config.output_as == "sources":
                # Each branch becomes a separate source
                # For source_branch: restore original sources with new features
                # For regular branch: create sources from branches
                merge_info["merged_shapes"] = [p.shape for p in merged_parts]

                for idx, part in enumerate(merged_parts):
                    source_name = f"merged_{idx}"
                    if config.source_names and idx < len(config.source_names):
                        source_name = config.source_names[idx]
                    elif is_source_branch_merge and idx < len(branch_contexts):
                        # Use original source name for source_branch merges
                        source_name = branch_contexts[idx].get("name", f"source_{idx}")

                    dataset.add_merged_features(
                        features=part,
                        processing_name=source_name,
                        source=idx
                    )
                    logger.info(f"  Source {idx} ({source_name}): shape={part.shape}")

                logger.info(f"  Merged {len(merged_parts)} branches → {len(merged_parts)} sources")

            elif config.output_as == "dict":
                # Store as structured dictionary in context for multi-input models
                merged_dict = {}
                for idx, part in enumerate(merged_parts):
                    source_name = f"branch_{idx}"
                    if config.source_names and idx < len(config.source_names):
                        source_name = config.source_names[idx]
                    elif is_source_branch_merge and idx < len(branch_contexts):
                        source_name = branch_contexts[idx].get("name", f"source_{idx}")
                    merged_dict[source_name] = part

                merge_info["merged_dict_keys"] = list(merged_dict.keys())

                # Store in context for downstream multi-input models
                result_context = context.copy()
                result_context.custom["merged_sources_dict"] = merged_dict
                logger.info(f"  Merged as dict with keys: {list(merged_dict.keys())}")

            else:  # output_as == "features" - legacy behavior
                # Concatenate all parts horizontally into single feature matrix
                merged_features = np.concatenate(merged_parts, axis=1)
                merge_info["merged_shape"] = merged_features.shape
                logger.info(f"  Final merged shape: {merged_features.shape}")

                # Build composite processing name from branch chains
                feature_branches = config.get_feature_branches(n_branches)
                processing_name = self._build_merged_processing_name(
                    branch_contexts, feature_branches
                )

                dataset.add_merged_features(
                    features=merged_features,
                    processing_name=processing_name,
                    source=0  # Primary source for merged features
                )

                # Remove other sources - output_as="features" consolidates to single source
                if dataset.features_sources() > 1:
                    dataset.keep_sources(0)
                    logger.info(f"  Consolidated to single source with shape {merged_features.shape}")
        else:
            logger.warning(
                "No features collected during merge. "
                "Dataset features unchanged."
            )

    def _finalize_branch_merge_context(
        self,
        context: "ExecutionContext",
        dataset: "SpectroDataset",
    ) -> "ExecutionContext":
        """Exit branch mode and re-sync context processing with the dataset.

        Produces a fresh context copy with all branch/source-branch flags
        cleared and ``with_processing`` rebuilt from the current dataset
        processing names. Returns the new ``result_context``.
        """
        # ALWAYS exit branch mode (both regular and source_branch)
        result_context = context.copy()
        result_context.custom["branch_contexts"] = []
        result_context.custom["in_branch_mode"] = False
        result_context.custom["source_branch_contexts"] = []
        result_context.custom["in_source_branch_mode"] = False

        # Update context processing to match the new dataset processing names
        # This is critical for subsequent transformers to correctly identify which
        # processings to operate on after a merge
        n_sources = dataset.features_sources()
        new_processing = []
        for sd_idx in range(n_sources):
            src_processings = list(dataset.features_processings(sd_idx))
            new_processing.append(src_processings)
        result_context = result_context.with_processing(new_processing)

        return result_context

    def _build_branch_merge_metadata(
        self,
        config: MergeConfig,
        n_branches: int,
        merge_info: dict[str, Any],
    ) -> dict[str, Any]:
        """Build the StepOutput metadata for a branch merge.

        Serializes the merge config for prediction-mode reproducibility and
        folds in the accumulated ``merge_info`` details. Emits the unsafe-merge
        warning (and records ``unsafe_merge``) when ``config.unsafe`` is set,
        identical to the original inline block.
        """
        # Build metadata with serialized config for prediction mode reproducibility
        metadata = {
            "merge_mode": config.get_merge_mode().value,
            "feature_branches": (
                config.get_feature_branches(n_branches)
                if config.collect_features else []
            ),
            "prediction_branches": (
                [pc.branch for pc in config.get_prediction_configs(n_branches)]
                if config.collect_predictions else []
            ),
            "include_original": config.include_original,
            "output_as": config.output_as,
            # Phase 8: Store serialized config for prediction mode
            "merge_config": config.to_dict(),
            **merge_info,  # Include merge details
        }

        # Add unsafe warning to metadata if applicable
        if config.unsafe:
            metadata["unsafe_merge"] = True
            logger.warning(
                "⚠️ UNSAFE MERGE: OOF reconstruction disabled for predictions. "
                "Training predictions are used directly, causing DATA LEAKAGE. "
                "Do NOT use for final model evaluation. "
                "Set unsafe=False (default) for production pipelines. "
                "[Error: MERGE-E025]"
            )

        return metadata

    @staticmethod
    def _attach_relation_meta_feature_plan(
        dataset: "SpectroDataset",
        meta_feature_plan: MetaFeaturePlan | None,
    ) -> None:
        """Persist replayable late-fusion alignment metadata on merged datasets."""
        if meta_feature_plan is None:
            dataset.__dict__.pop("_relation_meta_feature_plan", None)
            return
        dataset.__dict__["_relation_meta_feature_plan"] = meta_feature_plan.to_dict()

    def _validate_branches(
        self,
        config: MergeConfig,
        branch_contexts: list[dict[str, Any]]
    ) -> None:
        """Validate that specified branch indices exist.

        Args:
            config: Merge configuration
            branch_contexts: Available branch contexts

        Raises:
            ValueError: If any specified branch index is invalid.
        """
        n_branches = len(branch_contexts)
        available_indices = set(range(n_branches))
        available_names = {
            bc.get("name", f"branch_{bc['branch_id']}"): bc["branch_id"]
            for bc in branch_contexts
        }

        # Validate feature branches
        if config.collect_features and config.feature_branches != "all":
            # At this point, feature_branches is List[int] (not "all")
            feature_branch_list = config.feature_branches
            assert isinstance(feature_branch_list, list)  # Type narrowing
            self._validate_branch_indices(
                feature_branch_list,
                available_indices,
                available_names,
                "feature_branches"
            )

        # Validate prediction branches
        if config.collect_predictions:
            if config.has_per_branch_config():
                # At this point, prediction_configs is List[BranchPredictionConfig]
                assert config.prediction_configs is not None  # Type narrowing
                for pc in config.prediction_configs:
                    self._validate_branch_reference(
                        pc.branch,
                        available_indices,
                        available_names,
                        f"prediction_config[branch={pc.branch}]"
                    )
            elif config.prediction_branches != "all":
                # At this point, prediction_branches is List[int] (not "all")
                prediction_branch_list = config.prediction_branches
                assert isinstance(prediction_branch_list, list)  # Type narrowing
                self._validate_branch_indices(
                    prediction_branch_list,
                    available_indices,
                    available_names,
                    "prediction_branches"
                )

    def _validate_branch_indices(
        self,
        indices: list[int],
        available_indices: set,
        available_names: dict[str, int],
        context_name: str
    ) -> None:
        """Validate a list of branch indices.

        Args:
            indices: List of branch indices to validate
            available_indices: Set of valid branch indices
            available_names: Map of branch names to indices
            context_name: Name for error context

        Raises:
            ValueError: If any index is invalid.
        """
        for idx in indices:
            self._validate_branch_reference(
                idx, available_indices, available_names, context_name
            )

    def _validate_branch_reference(
        self,
        ref: int | str,
        available_indices: set,
        available_names: dict[str, int],
        context_name: str
    ) -> None:
        """Validate a single branch reference (index or name).

        Args:
            ref: Branch index (int) or name (str)
            available_indices: Set of valid branch indices
            available_names: Map of branch names to indices
            context_name: Name for error context

        Raises:
            ValueError: If reference is invalid.
        """
        if isinstance(ref, int):
            if ref not in available_indices:
                raise ValueError(
                    f"Invalid branch index in {context_name}: {ref}. "
                    f"Available indices: {sorted(available_indices)}. "
                    f"[Error: MERGE-E021]"
                )
        elif isinstance(ref, str):
            if ref not in available_names:
                raise ValueError(
                    f"Invalid branch name in {context_name}: '{ref}'. "
                    f"Available names: {list(available_names.keys())}. "
                    f"[Error: MERGE-E021]"
                )
        else:
            raise ValueError(
                f"Branch reference must be int or str, got {type(ref).__name__}: {ref}"
            )

    def _log_config(
        self,
        config: MergeConfig,
        n_branches: int,
        branch_contexts: list[dict[str, Any]] | None = None,
        prediction_store: Any | None = None,
        context: Optional["ExecutionContext"] = None,
    ) -> None:
        """Log merge configuration for debugging.

        Phase 6: Enhanced logging for mixed merge and asymmetric scenarios.

        Args:
            config: Merge configuration
            n_branches: Number of available branches
            branch_contexts: Optional branch contexts for asymmetric analysis
            prediction_store: Optional prediction store for model discovery
            context: Optional execution context
        """
        mode = config.get_merge_mode()

        # Phase 6: Log mixed merge detection
        if config.collect_features and config.collect_predictions:
            logger.info("  Mixed merge detected: collecting both features and predictions")

        if config.collect_features:
            feat_branches = config.get_feature_branches(n_branches)
            logger.info(f"  Features: collecting from branches {feat_branches}")

        if config.collect_predictions:
            if config.has_per_branch_config():
                # Type narrowing: has_per_branch_config() guarantees prediction_configs is not None
                assert config.prediction_configs is not None
                for pc in config.prediction_configs:
                    logger.info(
                        f"  Predictions: branch={pc.branch}, "
                        f"select={pc.select}, aggregate={pc.aggregate}"
                    )
            else:
                pred_branches = config.prediction_branches
                logger.info(
                    f"  Predictions: collecting from branches {pred_branches}, "
                    f"models={config.model_filter or 'all'}"
                )

        if config.include_original:
            logger.info("  Including original pre-branch features")

        if config.output_as != "features":
            logger.info(f"  Output target: {config.output_as}")

    # =========================================================================
    # Phase 3: Feature Extraction and Collection
    # =========================================================================

    def _collect_features(
        self,
        dataset: "SpectroDataset",
        branch_contexts: list[dict[str, Any]],
        branch_indices: list[int],
        on_missing: str = "error",
        on_shape_mismatch: str = "error",
        preserve_preprocessing: bool = False,
    ) -> tuple[list[np.ndarray], dict[str, Any]]:
        """Collect features from specified branches.

        Extracts features from each branch's feature snapshot. By default, features
        are extracted in 2D layout (samples, features) and are horizontally
        concatenated during merge. When preserve_preprocessing=True, features are
        extracted in 3D layout (samples, processings, features) to preserve the
        preprocessing dimension.

        Args:
            dataset: Dataset (used to get sample count for validation).
            branch_contexts: List of branch context dictionaries.
            branch_indices: List of branch indices to collect features from.
            on_missing: How to handle missing snapshots:
                - "error": Raise ValueError
                - "warn": Log warning and skip
                - "skip": Silent skip
            on_shape_mismatch: Reserved for future 3D layout support.
                In 2D layout (current default), features are simply concatenated
                and this parameter has no effect. Will be used when 3D layout
                is needed and number of processings must align:
                - "error": Raise ValueError if processings differ
                - "allow": Allow different processings (flatten to 2D)
                - "pad": Pad shorter to match longest processings
                - "truncate": Truncate longer to match shortest
            preserve_preprocessing: If True, preserve the preprocessing dimension
                by extracting in 3D layout. Used when output_as="sources".

        Returns:
            Tuple of (features_list, info_dict) where:
                - features_list: List of numpy arrays (2D or 3D), one per branch
                - info_dict: Dictionary with collection metadata

        Raises:
            ValueError: If branch is missing and on_missing="error", or
                if sample counts don't match.
        """
        features_list = []
        shapes = []
        branches_used = []
        expected_samples = dataset.num_samples
        layout = "3d" if preserve_preprocessing else "2d"

        for branch_idx in branch_indices:
            # Find branch context by index
            branch_ctx = self._get_branch_context(branch_contexts, branch_idx)

            if branch_ctx is None:
                msg = f"Branch {branch_idx} not found in branch contexts. [Error: MERGE-E021]"
                if on_missing == "error":
                    raise ValueError(msg)
                elif on_missing == "warn":
                    logger.warning(msg + " Skipping.")
                    continue
                else:  # skip
                    continue

            # Extract features from snapshot
            snapshot = branch_ctx.get("features_snapshot")
            if snapshot is None:
                msg = f"Branch {branch_idx} has no feature snapshot. [Error: MERGE-E001]"
                if on_missing == "error":
                    raise ValueError(msg)
                elif on_missing == "warn":
                    logger.warning(msg + " Skipping.")
                    continue
                else:  # skip
                    continue

            # Extract features from snapshot (2D or 3D based on preserve_preprocessing)
            try:
                features = self._extract_features_from_snapshot(
                    snapshot=snapshot,
                    expected_samples=expected_samples,
                    branch_idx=branch_idx,
                    layout=layout,
                )
            except ValueError as e:
                msg = f"Failed to extract features from branch {branch_idx}: {e}"
                if on_missing == "error":
                    raise ValueError(msg) from e
                elif on_missing == "warn":
                    logger.warning(msg + " Skipping.")
                    continue
                else:  # skip
                    continue

            features_list.append(features)
            shapes.append(features.shape)
            branches_used.append(branch_idx)

            logger.debug(
                f"Extracted features from branch {branch_idx}: "
                f"shape={features.shape}"
            )

        # Validate sample counts match
        if features_list:
            n_samples_list = [f.shape[0] for f in features_list]
            if len(set(n_samples_list)) > 1:
                raise ValueError(
                    f"Sample count mismatch across branches: {n_samples_list}. "
                    f"All branches must have the same number of samples. "
                    f"[Error: MERGE-E003]"
                )

        # Note: Shape mismatch checking is NOT performed for 2D feature collection.
        # In 2D layout, features from different branches are simply concatenated
        # horizontally, so different feature dimensions across branches is expected
        # and normal behavior. Shape mismatch handling (pad/truncate) only applies
        # when using 3D layout where the number of processings must align.
        # The on_shape_mismatch parameter is reserved for future 3D layout support.

        info = {
            "shapes": shapes,
            "branches_used": branches_used,
        }

        return features_list, info

    def _extract_features_from_snapshot(
        self,
        snapshot: list[Any],
        expected_samples: int,
        branch_idx: int,
        layout: str = "2d",
    ) -> np.ndarray:
        """Extract features from a branch's feature snapshot.

        The snapshot is either a list of FeatureSource objects (deep-copy mode)
        or a list of ``(SharedBlocks, proc_ids, headers, header_unit)`` tuples
        (CoW mode).  Each source contains a 3D array of shape
        ``(samples, processings, features)``.

        Args:
            snapshot: List of FeatureSource objects or CoW tuples from branch
                context.
            expected_samples: Expected number of samples.
            branch_idx: Branch index (for error messages).
            layout: Feature layout to extract:
                - "2d": Flatten to (n_samples, processings * features)
                - "3d": Preserve as (n_samples, processings, features)

        Returns:
            If layout="2d": 2D numpy array of shape (n_samples, total_features)
                containing all features from all sources and processings,
                concatenated horizontally.
            If layout="3d": 3D numpy array of shape (n_samples, processings, features)
                preserving the preprocessing dimension.

        Raises:
            ValueError: If snapshot is empty, sample count mismatches, or
                extraction fails.
        """
        if not snapshot:
            raise ValueError(
                f"Branch {branch_idx} snapshot is empty (no feature sources)"
            )

        source_features: list[np.ndarray] = []

        for src_idx, feature_source in enumerate(snapshot):
            # Handle CoW tuple format: (SharedBlocks, proc_ids, headers, header_unit)
            if isinstance(feature_source, tuple):
                shared_blocks = feature_source[0]
                arr_3d = shared_blocks.array  # shape: (samples, processings, features)
                n_samples = arr_3d.shape[0]
                if n_samples != expected_samples:
                    raise ValueError(
                        f"Branch {branch_idx} source {src_idx} has {n_samples} samples, "
                        f"expected {expected_samples}. [Error: MERGE-E003]"
                    )
                features = arr_3d.reshape(n_samples, -1) if layout == "2d" else arr_3d
            else:
                # FeatureSource object (deep-copy mode)
                n_samples = feature_source.num_samples
                if n_samples != expected_samples:
                    raise ValueError(
                        f"Branch {branch_idx} source {src_idx} has {n_samples} samples, "
                        f"expected {expected_samples}. [Error: MERGE-E003]"
                    )
                sample_indices = list(range(n_samples))
                try:
                    features = feature_source.x(indices=sample_indices, layout=layout)
                except Exception as e:
                    raise ValueError(
                        f"Failed to extract features from branch {branch_idx} "
                        f"source {src_idx}: {e}"
                    ) from e

            if features.size == 0:
                logger.warning(
                    f"Branch {branch_idx} source {src_idx} has empty features "
                    f"(shape: {features.shape})"
                )
                continue

            source_features.append(features)

        if not source_features:
            raise ValueError(
                f"Branch {branch_idx} has no extractable features "
                f"(all sources empty)"
            )

        # Concatenate all source features
        if len(source_features) == 1:
            return source_features[0]

        # For 2D layout, concatenate horizontally along axis=1
        # For 3D layout, concatenate along feature axis (axis=2)
        concat_axis = 1 if layout == "2d" else 2
        return np.concatenate(source_features, axis=concat_axis)

    @staticmethod
    def _shorten_processing_chain(processing_id: str) -> str:
        """Shorten a single processing ID string to a compact display form.

        Applies the same abbreviation logic as SpectroDataset.short_preprocessings_str().

        Args:
            processing_id: Raw processing ID (e.g., "raw_StandardNormalVariate_1_SavitzkyGolay_2")

        Returns:
            Shortened form (e.g., "SNV>SG")
        """
        replacements = [
            ("raw_", ""),
            ("SavitzkyGolay", "SG"),
            ("MultiplicativeScatterCorrection", "MSC"),
            ("StandardNormalVariate", "SNV"),
            ("FirstDerivative", "1stDer"),
            ("SecondDerivative", "2ndDer"),
            ("Detrend", "Detr"),
            ("Gaussian", "Gauss"),
            ("Haar", "Haar"),
            ("LogTransform", "Log"),
            ("MinMaxScaler", "MinMax"),
            ("RobustScaler", "Rbt"),
            ("StandardScaler", "Std"),
            ("QuantileTransformer", "Quant"),
            ("PowerTransformer", "Pow"),
        ]
        result = processing_id
        for long, short in replacements:
            result = result.replace(long, short)
        result = re.sub(r'_\d+_', '>', result)
        result = re.sub(r'_\d+', '', result)
        return result

    def _build_merged_processing_name(
        self,
        branch_contexts: list[dict[str, Any]],
        branch_indices: list[int],
    ) -> str:
        """Build a composite processing name from branch preprocessing chains.

        Extracts per-branch processing chains from branch contexts, shortens
        them, and joins with '+' to produce a descriptive merged processing name.

        Args:
            branch_contexts: List of branch context dictionaries.
            branch_indices: List of branch indices to include.

        Returns:
            Composite processing name (e.g., "SNV>SG+Std"), or "merged" as fallback.
        """
        if not branch_contexts or not branch_indices:
            return "merged"

        parts = []
        for idx in branch_indices:
            branch_ctx = self._get_branch_context(branch_contexts, idx)
            if branch_ctx is None:
                continue

            ctx = branch_ctx.get("context")
            if ctx is None or not hasattr(ctx, "selector"):
                continue

            processing = getattr(ctx.selector, "processing", None)
            if not processing:
                continue

            # processing is list[list[str]], take the last processing ID per source
            # (the most recent / fully-chained processing)
            for src_processings in processing:
                if src_processings:
                    chain = self._shorten_processing_chain(src_processings[-1])
                    if chain and chain != "raw":
                        parts.append(chain)

        return "+".join(parts) if parts else "merged"

    def _get_branch_context(
        self,
        branch_contexts: list[dict[str, Any]],
        branch_ref: int | str
    ) -> dict[str, Any] | None:
        """Get a branch context by index or name.

        Args:
            branch_contexts: List of branch context dictionaries.
            branch_ref: Branch index (int) or name (str).

        Returns:
            Branch context dictionary, or None if not found.
        """
        if isinstance(branch_ref, int):
            for bc in branch_contexts:
                if bc["branch_id"] == branch_ref:
                    return bc
        elif isinstance(branch_ref, str):
            for bc in branch_contexts:
                if bc.get("name") == branch_ref:
                    return bc
        return None

    def _execute_source_merge(
        self,
        step_info: "ParsedStep",
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute source merge operation (Phase 9).

        Combines features from multiple data sources in a multi-source dataset.
        This is distinct from branch merging - it operates on the data provenance
        dimension (different sensors/instruments) rather than pipeline execution
        dimension (parallel processing paths).

        Supports three merge strategies:
        - concat: Horizontal concatenation (2D result)
        - stack: Stack along new axis (3D result, requires uniform shapes)
        - dict: Keep as structured dictionary (for multi-input models)

        Args:
            step_info: Parsed step containing merge configuration
            dataset: Dataset to operate on
            context: Pipeline execution context
            runtime_context: Runtime infrastructure context
            source: Data source index
            mode: Execution mode ("train" or "predict")
            loaded_binaries: Pre-loaded binary objects for prediction mode
            prediction_store: External prediction store for model predictions

        Returns:
            Tuple of (updated_context, StepOutput)

        Raises:
            ValueError: If dataset has only one source (warning in single-source case).
        """
        # Parse configuration
        raw_config = step_info.original_step.get("merge_sources")
        config = self._parse_source_merge_config(raw_config)

        # Validate multi-source dataset
        n_sources = dataset.n_sources

        if n_sources == 0:
            raise ValueError(
                "merge_sources requires a dataset with feature sources. "
                "No sources found in dataset. "
                "[Error: MERGE-E024]"
            )

        if n_sources == 1:
            # Single source - warn but don't fail
            logger.warning(
                "merge_sources called on single-source dataset. "
                "This is a no-op - the dataset already has unified features. "
                "Consider removing this step. [Warning: MERGE-E024]"
            )
            return context.copy(), StepOutput(metadata={
                "source_merge": "no-op",
                "n_sources": 1,
                "reason": "single_source_dataset",
            })

        # Get source names for logging and selection
        source_names = self._get_source_names(dataset, n_sources)

        logger.info(
            f"Source merge: strategy={config.strategy}, "
            f"sources={config.sources}, n_sources={n_sources}"
        )

        # Resolve source indices
        try:
            source_indices = config.get_source_indices(source_names)
        except ValueError as e:
            raise ValueError(str(e)) from e

        if len(source_indices) < 2:
            logger.warning(
                f"Only {len(source_indices)} source(s) selected for merge. "
                "Merge requires at least 2 sources to be meaningful."
            )

        # Collect features from each source
        source_features, source_info = self._collect_source_features(
            dataset=dataset,
            context=context,
            source_indices=source_indices,
            source_names=source_names,
        )

        if not source_features:
            raise ValueError(
                "No features collected from any source. "
                "[Error: MERGE-E030]"
            )

        # Apply merge strategy
        strategy = config.get_strategy()

        merged_features, merge_info = self._apply_source_merge_strategy(
            config=config,
            strategy=strategy,
            source_features=source_features,
            source_indices=source_indices,
            source_names=source_names,
        )

        # Store merged features in dataset (strategy-specific) and update context
        result_context = self._store_source_merge_result(
            dataset=dataset,
            context=context,
            config=config,
            strategy=strategy,
            merged_features=merged_features,
        )

        # Build metadata
        metadata = {
            "merge_sources_strategy": config.strategy,
            "sources_used": [source_names[i] for i in source_indices],
            "source_indices": source_indices,
            "n_sources_merged": len(source_indices),
            "output_name": config.output_name,
            # Store config for prediction mode
            "source_merge_config": config.to_dict(),
            **merge_info,
        }

        return result_context, StepOutput(metadata=metadata)

    def _apply_source_merge_strategy(
        self,
        config: SourceMergeConfig,
        strategy: SourceMergeStrategy,
        source_features: dict[int, np.ndarray],
        source_indices: list[int],
        source_names: list[str],
    ) -> tuple["np.ndarray | dict[str, np.ndarray]", dict[str, Any]]:
        """Dispatch source-merge to the strategy-specific combiner for ``_execute_source_merge``.

        Args:
            config: Parsed source-merge configuration.
            strategy: Resolved merge strategy (``config.get_strategy()`` value).
            source_features: Collected feature arrays, one per selected source.
            source_indices: Resolved source indices.
            source_names: Source names aligned with ``source_indices``.

        Returns:
            Tuple of ``(merged_features, merge_info)`` where ``merged_features`` is
            an array (concat/stack) or a dict (dict strategy).

        Raises:
            ValueError: If ``strategy`` is not a recognized merge strategy.
        """
        merged_features: np.ndarray | dict[str, np.ndarray]
        if strategy == SourceMergeStrategy.CONCAT:
            merged_features, merge_info = self._merge_sources_concat(
                source_features=source_features,
                source_indices=source_indices,
                source_names=source_names,
            )
        elif strategy == SourceMergeStrategy.STACK:
            merged_features, merge_info = self._merge_sources_stack(
                source_features=source_features,
                source_indices=source_indices,
                source_names=source_names,
                on_incompatible=config.get_incompatible_strategy(),
            )
        elif strategy == SourceMergeStrategy.DICT:
            merged_features, merge_info = self._merge_sources_dict(
                source_features=source_features,
                source_indices=source_indices,
                source_names=source_names,
            )
        else:
            raise ValueError(f"Unknown merge strategy: {strategy}")

        return merged_features, merge_info

    def _store_source_merge_result(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        config: SourceMergeConfig,
        strategy: SourceMergeStrategy,
        merged_features: "np.ndarray | dict[str, np.ndarray]",
    ) -> "ExecutionContext":
        """Persist source-merge output and produce the updated context for ``_execute_source_merge``.

        For the dict strategy the merged sources are stored on the context for
        downstream use; for array strategies the merged features are written into
        the dataset and the context is flagged as merged.

        Args:
            dataset: Dataset to receive merged array features.
            context: Pipeline execution context to copy and update.
            config: Parsed source-merge configuration.
            strategy: Resolved merge strategy (``config.get_strategy()`` value).
            merged_features: Strategy output (array or dict of arrays).

        Returns:
            The updated (copied) execution context.
        """
        # Store merged features in dataset
        # For dict strategy, we need special handling
        if strategy == SourceMergeStrategy.DICT:
            # Dict strategy - store reference in context for downstream use
            result_context = context.copy()
            result_context.custom["merged_sources_dict"] = merged_features
            result_context.custom["source_merge_applied"] = True

            logger.info(
                f"Source merge (dict) completed: {len(merged_features)} sources preserved"
            )
        else:
            # Array strategies (concat/stack) - update dataset
            processing_name = config.output_name

            # Store as merged features
            if isinstance(merged_features, np.ndarray):
                dataset.add_merged_features(
                    features=merged_features,
                    processing_name=processing_name,
                    source=0  # Primary source for merged features
                )
                dataset.keep_sources(0)

            result_context = context.with_processing([list(dataset.features_processings(0))])
            result_context.custom["source_merge_applied"] = True

            if merged_features is not None:
                shape_str = str(merged_features.shape) if hasattr(merged_features, 'shape') else 'dict'
                logger.info(
                    f"Source merge ({config.strategy}) completed: shape={shape_str}"
                )

        return result_context

    def _parse_source_merge_config(
        self,
        raw_config: Any
    ) -> SourceMergeConfig:
        """Parse source merge configuration.

        Handles multiple syntax formats:
        - Simple string: "concat", "stack", "dict"
        - Dict with options: {"strategy": "stack", "sources": [...]}
        - Already parsed SourceMergeConfig

        Args:
            raw_config: Raw configuration from step

        Returns:
            Normalized SourceMergeConfig instance
        """
        if isinstance(raw_config, str):
            # Simple strategy string
            return SourceMergeConfig(strategy=raw_config)
        elif isinstance(raw_config, dict):
            # Dict configuration
            return SourceMergeConfig(
                strategy=raw_config.get("strategy", "concat"),
                sources=raw_config.get("sources", "all"),
                on_incompatible=raw_config.get("on_incompatible", "error"),
                output_name=raw_config.get("output_name", "merged"),
                preserve_source_info=raw_config.get("preserve_source_info", True),
            )
        elif isinstance(raw_config, SourceMergeConfig):
            return raw_config
        else:
            raise ValueError(
                f"Invalid merge_sources config type: {type(raw_config).__name__}. "
                f"Expected string, dict, or SourceMergeConfig."
            )

    def _get_source_names(
        self,
        dataset: "SpectroDataset",
        n_sources: int
    ) -> list[str]:
        """Get source names from dataset.

        Args:
            dataset: The dataset
            n_sources: Number of sources

        Returns:
            List of source names (generates default names if not available)
        """
        # Try to get source names from feature accessor
        try:
            source_names = []
            for i in range(n_sources):
                # Check if there's a name stored
                processings = dataset.features_processings(i)
                # Use first processing name or generate default
                if processings:
                    source_names.append(f"source_{i}")
                else:
                    source_names.append(f"source_{i}")
            return source_names
        except Exception:
            return [f"source_{i}" for i in range(n_sources)]

    def _collect_source_features(
        self,
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        source_indices: list[int],
        source_names: list[str],
    ) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
        """Collect features from specified sources.

        Args:
            dataset: The dataset
            context: Execution context
            source_indices: Which sources to collect
            source_names: Names for logging

        Returns:
            Tuple of (source_features dict, info dict)
        """
        source_features = {}
        shapes = {}

        for src_idx in source_indices:
            try:
                # Get features for this source
                # Use concat_source=False to get per-source data
                X = dataset.x(
                    selector=context.selector,
                    layout="2d",
                    concat_source=False,
                    include_augmented=True,
                    include_excluded=True
                )

                # X might be list or single array
                if isinstance(X, list):
                    if src_idx < len(X):
                        features = X[src_idx]
                    else:
                        logger.warning(
                            f"Source index {src_idx} out of range "
                            f"(got {len(X)} sources). Skipping."
                        )
                        continue
                else:
                    # Single source - only valid for index 0
                    if src_idx == 0:
                        features = X
                    else:
                        logger.warning(
                            f"Source index {src_idx} requested but dataset "
                            f"returned single array. Skipping."
                        )
                        continue

                source_features[src_idx] = features
                shapes[src_idx] = features.shape
                logger.debug(
                    f"Collected source {src_idx} ({source_names[src_idx]}): "
                    f"shape={features.shape}"
                )

            except Exception as e:
                logger.warning(
                    f"Failed to collect features from source {src_idx}: {e}"
                )
                continue

        info = {
            "source_shapes": shapes,
            "sources_collected": len(source_features),
        }

        return source_features, info

    def _merge_sources_concat(
        self,
        source_features: dict[int, np.ndarray],
        source_indices: list[int],
        source_names: list[str],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Merge sources by horizontal concatenation.

        Args:
            source_features: Dict mapping source index to feature array
            source_indices: Source indices in order
            source_names: Source names for logging

        Returns:
            Tuple of (merged 2D array, info dict)
        """
        arrays = []
        feature_counts = []

        for src_idx in source_indices:
            if src_idx in source_features:
                arr = source_features[src_idx]
                # Ensure 2D
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                elif arr.ndim > 2:
                    # Flatten to 2D
                    arr = arr.reshape(arr.shape[0], -1)
                arrays.append(arr)
                feature_counts.append(arr.shape[1])

        if not arrays:
            raise ValueError(
                "No arrays to concatenate. All sources failed to collect. "
                "[Error: MERGE-E030]"
            )

        # Validate sample counts match
        sample_counts = [arr.shape[0] for arr in arrays]
        if len(set(sample_counts)) > 1:
            raise ValueError(
                f"Sample count mismatch across sources: {sample_counts}. "
                f"All sources must have the same number of samples. "
                f"[Error: MERGE-E030]"
            )

        # Concatenate horizontally
        merged = np.concatenate(arrays, axis=1)

        info = {
            "merged_shape": merged.shape,
            "feature_counts_per_source": feature_counts,
            "total_features": merged.shape[1],
        }

        return merged, info

    def _merge_sources_stack(
        self,
        source_features: dict[int, np.ndarray],
        source_indices: list[int],
        source_names: list[str],
        on_incompatible: SourceIncompatibleStrategy,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Merge sources by stacking along new axis (3D result).

        Args:
            source_features: Dict mapping source index to feature array
            source_indices: Source indices in order
            source_names: Source names for logging
            on_incompatible: How to handle shape mismatches

        Returns:
            Tuple of (merged 3D array or 2D fallback, info dict)
        """
        arrays = []
        feature_dims = []

        for src_idx in source_indices:
            if src_idx in source_features:
                arr = source_features[src_idx]
                # Ensure 2D first
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                elif arr.ndim > 2:
                    arr = arr.reshape(arr.shape[0], -1)
                arrays.append(arr)
                feature_dims.append(arr.shape[1])

        if not arrays:
            raise ValueError(
                "No arrays to stack. All sources failed to collect. "
                "[Error: MERGE-E030]"
            )

        # Check if shapes are compatible for stacking
        shapes_compatible = len(set(feature_dims)) == 1

        if not shapes_compatible:
            logger.warning(
                f"Source feature dimensions differ: {feature_dims}. "
                f"Cannot stack directly (requires uniform dimensions)."
            )

            if on_incompatible == SourceIncompatibleStrategy.ERROR:
                raise ValueError(
                    f"Cannot stack sources with different feature dimensions: {feature_dims}. "
                    f"Use on_incompatible='flatten' to fall back to 2D concat, "
                    f"or 'pad'/'truncate' to align dimensions. "
                    f"[Error: MERGE-E030]"
                )
            elif on_incompatible == SourceIncompatibleStrategy.FLATTEN:
                logger.info("Falling back to 2D concatenation due to shape mismatch")
                return self._merge_sources_concat(
                    source_features, source_indices, source_names
                )
            elif on_incompatible == SourceIncompatibleStrategy.PAD:
                max_features = max(feature_dims)
                padded_arrays = []
                for arr in arrays:
                    if arr.shape[1] < max_features:
                        padding = np.zeros((arr.shape[0], max_features - arr.shape[1]))
                        arr = np.hstack([arr, padding])
                    padded_arrays.append(arr)
                arrays = padded_arrays
                logger.info(f"Padded all sources to {max_features} features")
            elif on_incompatible == SourceIncompatibleStrategy.TRUNCATE:
                min_features = min(feature_dims)
                truncated_arrays = [arr[:, :min_features] for arr in arrays]
                arrays = truncated_arrays
                logger.info(f"Truncated all sources to {min_features} features")

        # Stack along axis 1 to create (samples, sources, features)
        merged = np.stack(arrays, axis=1)

        info = {
            "merged_shape": merged.shape,
            "n_sources_stacked": len(arrays),
            "features_per_source": arrays[0].shape[1] if arrays else 0,
            "shape_adjustment": on_incompatible.value if not shapes_compatible else None,
        }

        return merged, info

    def _merge_sources_dict(
        self,
        source_features: dict[int, np.ndarray],
        source_indices: list[int],
        source_names: list[str],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Keep sources as structured dictionary.

        Args:
            source_features: Dict mapping source index to feature array
            source_indices: Source indices in order
            source_names: Source names for keys

        Returns:
            Tuple of (dict mapping source names to arrays, info dict)
        """
        result = {}
        shapes = {}

        for src_idx in source_indices:
            if src_idx in source_features:
                name = source_names[src_idx]
                arr = source_features[src_idx]
                # Ensure 2D
                if arr.ndim == 1:
                    arr = arr.reshape(-1, 1)
                elif arr.ndim > 2:
                    arr = arr.reshape(arr.shape[0], -1)
                result[name] = arr
                shapes[name] = arr.shape

        info = {
            "source_shapes": shapes,
            "n_sources": len(result),
            "output_format": "dict",
        }

        return result, info

    # =========================================================================
    # Phase 5: Branch Type Validation and Source Merge from Config
    # =========================================================================

    def _validate_branch_type_merge_strategy(
        self,
        config: MergeConfig,
        branch_type: str,
        branch_contexts: list[dict[str, Any]],
    ) -> None:
        """Validate that merge strategy matches branch type.

        Phase 5 addition: Auto-detect branch type and validate the merge
        strategy is appropriate for the branch type.

        Args:
            config: Merge configuration
            branch_type: Branch type from context ("duplication" or "separation")
            branch_contexts: List of branch context dictionaries

        Warns:
            If using features/predictions merge with separation branches without
            explicit concat mode.
            If using concat mode with duplication branches.
        """
        is_separation = branch_type == "separation"

        # Also check branch contexts for sample_indices (indicates separation)
        if not is_separation:
            for bc in branch_contexts:
                if bc.get("sample_indices") is not None:
                    is_separation = True
                    break

        # Check if using concat mode (explicit separation merge)
        using_concat = config.is_separation_merge

        if is_separation and not using_concat:
            # User is using separation branches but not concat mode
            # This is typically handled by disjoint branch detection
            # but let's log a helpful message
            logger.debug(
                "Separation branch detected. Using disjoint branch merge logic."
            )
        elif not is_separation and using_concat:
            # User explicitly requested concat merge but branches are duplication
            logger.warning(
                "⚠️ 'concat' merge mode requested but branches use duplication mode "
                "(all branches have same samples). Using regular feature merge instead. "
                "Use 'concat' only with separation branches (by_tag, by_metadata, by_filter, by_source)."
            )
            # Fall through to regular merge - will work but may not be what user expects

    def _execute_source_merge_from_config(
        self,
        step_info: "ParsedStep",
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int,
        mode: str,
        source_merge_config: SourceMergeConfig,
        loaded_binaries: list[tuple[str, Any]] | None,
        prediction_store: Any | None,
        meta_feature_plan: MetaFeaturePlan | None = None,
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute source merge using SourceMergeConfig from merge keyword.

        Phase 5: Handles {"merge": {"sources": "concat"|"stack"|"dict"}} syntax
        by delegating to the source merge implementation.

        Args:
            step_info: Parsed step containing merge configuration
            dataset: Dataset to operate on
            context: Pipeline execution context
            runtime_context: Runtime infrastructure context
            source: Data source index
            mode: Execution mode ("train" or "predict")
            source_merge_config: Source merge configuration
            meta_feature_plan: Optional late-fusion/meta-feature replay plan from the merge config
            loaded_binaries: Pre-loaded binary objects for prediction mode
            prediction_store: External prediction store for model predictions

        Returns:
            Tuple of (updated_context, StepOutput)
        """
        # Validate multi-source dataset
        n_sources = dataset.n_sources

        if n_sources == 0:
            raise ValueError(
                "merge with sources requires a dataset with feature sources. "
                "No sources found in dataset. "
                "[Error: MERGE-E024]"
            )

        if n_sources == 1:
            # Single source - warn but don't fail
            logger.warning(
                "merge with sources called on single-source dataset. "
                "This is a no-op - the dataset already has unified features. "
                "Consider removing this step. [Warning: MERGE-E024]"
            )
            return context.copy(), StepOutput(metadata={
                "source_merge": "no-op",
                "n_sources": 1,
                "reason": "single_source_dataset",
            })

        # Get source names for logging and selection
        source_names = self._get_source_names(dataset, n_sources)

        logger.info(
            f"Source merge (via merge keyword): strategy={source_merge_config.strategy}, "
            f"sources={source_merge_config.sources}, n_sources={n_sources}"
        )

        # Resolve source indices
        try:
            source_indices = source_merge_config.get_source_indices(source_names)
        except ValueError as e:
            raise ValueError(str(e)) from e

        if len(source_indices) < 2:
            logger.warning(
                f"Only {len(source_indices)} source(s) selected for merge. "
                "Merge requires at least 2 sources to be meaningful."
            )

        # Collect features from each source
        source_features, source_info = self._collect_source_features(
            dataset=dataset,
            context=context,
            source_indices=source_indices,
            source_names=source_names,
        )

        if not source_features:
            raise ValueError(
                "No features collected from any source. "
                "[Error: MERGE-E030]"
            )

        # Apply merge strategy
        strategy = source_merge_config.get_strategy()

        merged_features_src: np.ndarray | dict[str, np.ndarray]
        if strategy == SourceMergeStrategy.CONCAT:
            merged_features_src, merge_info = self._merge_sources_concat(
                source_features=source_features,
                source_indices=source_indices,
                source_names=source_names,
            )
        elif strategy == SourceMergeStrategy.STACK:
            merged_features_src, merge_info = self._merge_sources_stack(
                source_features=source_features,
                source_indices=source_indices,
                source_names=source_names,
                on_incompatible=source_merge_config.get_incompatible_strategy(),
            )
        elif strategy == SourceMergeStrategy.DICT:
            merged_features_src, merge_info = self._merge_sources_dict(
                source_features=source_features,
                source_indices=source_indices,
                source_names=source_names,
            )
        else:
            raise ValueError(f"Unknown merge strategy: {strategy}")

        # Store merged features in dataset
        if strategy == SourceMergeStrategy.DICT:
            # Dict strategy - store reference in context for downstream use
            result_context = context.copy()
            result_context.custom["merged_sources_dict"] = merged_features_src
            result_context.custom["source_merge_applied"] = True

            logger.info(
                f"Source merge (dict) completed: {len(merged_features_src)} sources preserved"
            )
        else:
            # Array strategies (concat/stack) - update dataset
            processing_name = source_merge_config.output_name

            # Store as merged features
            if isinstance(merged_features_src, np.ndarray):
                dataset.add_merged_features(
                    features=merged_features_src,
                    processing_name=processing_name,
                    source=0  # Primary source for merged features
                )
                dataset.keep_sources(0)

            result_context = context.with_processing([list(dataset.features_processings(0))])
            result_context.custom["source_merge_applied"] = True

            if merged_features_src is not None:
                shape_str = str(merged_features_src.shape) if hasattr(merged_features_src, 'shape') else 'dict'
                logger.info(
                    f"Source merge ({source_merge_config.strategy}) completed: shape={shape_str}"
                )

        self._attach_relation_meta_feature_plan(dataset, meta_feature_plan)

        # Build metadata
        metadata = {
            "merge_sources_strategy": source_merge_config.strategy,
            "sources_used": [source_names[i] for i in source_indices],
            "source_indices": source_indices,
            "n_sources_merged": len(source_indices),
            "output_name": source_merge_config.output_name,
            # Store config for prediction mode
            "source_merge_config": source_merge_config.to_dict(),
            **merge_info,
        }

        branches = context.custom.get("source_branch_contexts")
        if branches and mode == "train":
            info = {"source_branch_merge": True, "feature_branches_used": source_indices}
            parts = [source_features[i] for i in source_indices]
            self._merge_fold_plans(dataset, result_context, branches, parts, info, "features" if strategy == SourceMergeStrategy.CONCAT else strategy)

        return result_context, StepOutput(metadata=metadata)

__all__ = [
    "MergeController",
    "MergeConfigParser",
    "SourceMergeConfig",
    "DisjointBranchAnalysis",
    "detect_disjoint_branches",
]
