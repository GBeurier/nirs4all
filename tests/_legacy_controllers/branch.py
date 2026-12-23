"""Separation branches and refit chains of the former engine, for tests only.

The package keeps the duplication branches that it still runs, in ``nirs4all.controllers.data.branch``.
"""

import contextlib
import copy
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from nirs4all.controllers.data.branch import BranchController as DuplicationBranchController
from nirs4all.core.logging import get_logger
from nirs4all.pipeline.execution.result import StepOutput

logger = get_logger(DuplicationBranchController.__module__)

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.steps.parser import ParsedStep


class BranchController(DuplicationBranchController):
    """Partition the samples or the sources between branches, like the former engine."""

    # =========================================================================
    # Separation Branch Execution (New in v2)
    # =========================================================================

    def _execute_separation_branch(
        self,
        step_info: "ParsedStep",
        raw_def: dict[str, Any],
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute separation branch (samples partitioned).

        Dispatches to the appropriate handler based on separation type.
        """
        if "by_tag" in raw_def:
            return self._execute_by_tag(
                raw_def, dataset, context, runtime_context,
                source, mode, loaded_binaries, prediction_store
            )
        elif "by_metadata" in raw_def:
            return self._execute_by_metadata(
                raw_def, dataset, context, runtime_context,
                source, mode, loaded_binaries, prediction_store
            )
        elif "by_filter" in raw_def:
            return self._execute_by_filter(
                raw_def, dataset, context, runtime_context,
                source, mode, loaded_binaries, prediction_store
            )
        elif "by_source" in raw_def:
            return self._execute_by_source(
                raw_def, dataset, context, runtime_context,
                source, mode, loaded_binaries, prediction_store
            )
        else:
            raise ValueError(
                "Unknown separation branch type. "
                "Expected one of: by_tag, by_metadata, by_filter, by_source"
            )

    def _execute_by_tag(
        self,
        raw_def: dict[str, Any],
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute separation branch by tag values.

        Syntax:
            {"branch": {
                "by_tag": "tag_name",
                "values": {"branch1": True, "branch2": False},  # Optional
                "steps": [...],  # Shared steps for all branches
            }}
        """
        from nirs4all.controllers.data.branch_utils import (
            group_samples_by_value_mapping,
        )

        tag_name = raw_def["by_tag"]
        value_mapping = raw_def.get("values")
        steps = raw_def.get("steps", [])

        # Check if tag exists
        if not dataset.has_tag(tag_name):
            available_tags = dataset.tags
            raise ValueError(
                f"Tag '{tag_name}' not found in dataset. "
                f"Available tags: {available_tags}. "
                f"Ensure the tag is created with {{'tag': Filter()}} before branching."
            )

        logger.info(f"Creating separation branches by tag '{tag_name}'")

        # Get tag values for all samples (training partition in train mode)
        selector = context.selector.copy()
        if mode == "train":
            selector = context.with_partition("train").selector
            selector.include_augmented = False

        sample_indices = dataset._indexer.x_indices(
            selector, include_augmented=False, include_excluded=False
        )

        if len(sample_indices) == 0:
            logger.warning("No samples found for separation branch")
            return context, StepOutput()

        # Get tag values for these samples. `get_tag` returns the whole column
        # in row order (an "indices" selector key is not honored by the query
        # builder), so select rows positionally — mirroring the by_metadata
        # column lookup. `.tolist()` yields native Python scalars: numpy bool_
        # is not a `bool`, so `parse_value_condition` would reject it.
        all_tag_values = dataset.get_tag(tag_name)
        tag_values = all_tag_values[sample_indices].tolist()

        # Build value mapping if not provided
        if value_mapping is None:
            # Auto-detect unique values
            unique_values = sorted(set(tag_values))
            value_mapping = {str(v): v for v in unique_values}
            logger.info(f"  Auto-detected {len(unique_values)} unique tag values: {unique_values}")

        # Group samples by value mapping
        groups = group_samples_by_value_mapping(tag_values, value_mapping)

        # Full-universe routing (all partitions): the concat-merge reassembly
        # needs every dataset row's owning branch, not just the train rows the
        # branch executes on. Tag values exist for every sample, so the same
        # value mapping routes the whole universe.
        universe_indices = self._universe_indices(dataset, context)
        universe_tags = all_tag_values[universe_indices].tolist()
        universe_groups = self._to_universe_groups(
            group_samples_by_value_mapping(universe_tags, value_mapping), universe_indices
        )

        return self._execute_separation_branches(
            groups=groups,
            sample_indices=sample_indices,
            steps=steps,
            dataset=dataset,
            context=context,
            runtime_context=runtime_context,
            source=source,
            mode=mode,
            loaded_binaries=loaded_binaries,
            prediction_store=prediction_store,
            separation_type="by_tag",
            separation_key=tag_name,
            universe_groups=universe_groups,
        )

    def _execute_by_metadata(
        self,
        raw_def: dict[str, Any],
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute separation branch by metadata column.

        Syntax:
            {"branch": {
                "by_metadata": "column_name",
                "values": {"branch1": ["A", "B"], "branch2": ["C"]},  # Optional grouping
                "steps": [...],  # Shared steps for all branches
                "min_samples": 10,  # Optional minimum samples per branch
            }}
        """

        column = raw_def["by_metadata"]
        value_mapping = raw_def.get("values")
        steps = raw_def.get("steps", [])
        min_samples = raw_def.get("min_samples", 1)

        # Check if metadata column exists
        available_cols = dataset.metadata_columns
        if column not in available_cols:
            raise ValueError(
                f"Metadata column '{column}' not found. "
                f"Available columns: {available_cols}"
            )

        logger.info(f"Creating separation branches by metadata column '{column}'")

        # Get sample indices
        selector = context.selector.copy()
        if mode == "train":
            selector = context.with_partition("train").selector
            selector.include_augmented = False

        sample_indices = dataset._indexer.x_indices(
            selector, include_augmented=False, include_excluded=False
        )

        if len(sample_indices) == 0:
            logger.warning("No samples found for separation branch")
            return context, StepOutput()

        # Metadata is filtered and origin-aligned by the same selector as X;
        # physical sample IDs cannot index its compact result positionally.
        column_values = dataset.metadata_column(column, selector, include_augmented=False)

        # Build value mapping if not provided
        if value_mapping is None:
            unique_values = sorted(set(column_values))
            value_mapping = {str(v): [v] for v in unique_values}
            logger.info(f"  Auto-detected {len(unique_values)} unique values: {unique_values[:10]}{'...' if len(unique_values) > 10 else ''}")

        # Group samples - for metadata, values in mapping are lists of allowed values
        groups: dict[str, list[int]] = {}
        for branch_name, allowed_values in value_mapping.items():
            if not isinstance(allowed_values, (list, tuple, set)):
                allowed_values = [allowed_values]
            allowed_set = set(allowed_values)

            indices = [
                i for i, val in enumerate(column_values)
                if val in allowed_set
            ]
            groups[branch_name] = indices

        # Filter out branches with too few samples
        skipped = []
        for branch_name in list(groups.keys()):
            if len(groups[branch_name]) < min_samples:
                skipped.append((branch_name, len(groups[branch_name])))
                del groups[branch_name]

        if skipped:
            logger.warning(f"  Skipped {len(skipped)} branches below min_samples={min_samples}: {skipped}")

        # Full-universe routing for the concat-merge reassembly (mirrors
        # `groups` over every partition's rows). Branches dropped by
        # min_samples stay dropped: their samples are not reassembled.
        universe_indices = self._universe_indices(dataset, context)
        universe_values = dataset.metadata_column(column, {"sample": universe_indices.tolist()}, include_augmented=False)
        universe_groups: dict[str, list[int]] = {}
        for branch_name, allowed_values in value_mapping.items():
            if branch_name not in groups:
                continue
            if not isinstance(allowed_values, (list, tuple, set)):
                allowed_values = [allowed_values]
            allowed_set = set(allowed_values)
            universe_groups[branch_name] = [
                int(universe_indices[i])
                for i, val in enumerate(universe_values)
                if val in allowed_set
            ]

        return self._execute_separation_branches(
            groups=groups,
            sample_indices=sample_indices,
            steps=steps,
            dataset=dataset,
            context=context,
            runtime_context=runtime_context,
            source=source,
            mode=mode,
            loaded_binaries=loaded_binaries,
            prediction_store=prediction_store,
            separation_type="by_metadata",
            separation_key=column,
            universe_groups=universe_groups,
        )

    def _execute_by_filter(
        self,
        raw_def: dict[str, Any],
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute separation branch by filter result.

        Creates two branches: one for samples passing the filter, one for failing.

        Syntax:
            {"branch": {
                "by_filter": FilterInstance(),  # or serialized filter dict
                "steps": [...],  # Shared steps for all branches
                "names": ["passing", "failing"],  # Optional branch names
            }}
        """
        from nirs4all.operators.filters.native import resolve_sample_filter

        filter_spec = raw_def["by_filter"]
        steps = raw_def.get("steps", [])
        names = raw_def.get("names", ["passing", "failing"])

        filter_obj = resolve_sample_filter(filter_spec)
        if filter_obj is None:
            raise ValueError(
                f"by_filter expects a SampleFilter (instance, n4m role token or serialized dict), got {type(filter_spec).__name__}"
            )

        logger.info(f"Creating separation branches by filter {filter_obj.__class__.__name__}")

        # Get sample indices
        selector = context.selector.copy()
        if mode == "train":
            selector = context.with_partition("train").selector
            selector.include_augmented = False

        sample_indices = dataset._indexer.x_indices(
            selector, include_augmented=False, include_excluded=False
        )

        if len(sample_indices) == 0:
            logger.warning("No samples found for separation branch")
            return context, StepOutput()

        # Get X and y for filter
        X = cast(np.ndarray, dataset.x(selector, layout="2d", concat_source=True, include_augmented=False, include_excluded=False))
        y = dataset.y(selector, include_augmented=False, include_excluded=False)

        # Fit and apply filter
        filter_obj.fit(X, y)
        mask = filter_obj.get_mask(X, y)  # True = passing, False = failing

        # Create groups
        passing_indices = [i for i, m in enumerate(mask) if m]
        failing_indices = [i for i, m in enumerate(mask) if not m]

        groups = {
            names[0]: passing_indices,
            names[1]: failing_indices,
        }

        logger.info(f"  Filter result: {len(passing_indices)} passing, {len(failing_indices)} failing")

        # Full-universe routing for the concat-merge reassembly: the filter is
        # FIT on the train selector above (no leakage) and its fitted bounds
        # route every partition's rows, so train rows keep the exact same
        # branch membership and test rows get a deterministic branch.
        universe_selector = context.selector.copy()
        universe_selector.include_augmented = False
        universe_indices = self._universe_indices(dataset, context)
        X_all = cast(np.ndarray, dataset.x(universe_selector, layout="2d", concat_source=True, include_augmented=False, include_excluded=False))
        y_all = dataset.y(universe_selector, include_augmented=False, include_excluded=False)
        universe_mask = filter_obj.get_mask(X_all, y_all)
        universe_groups = {
            names[0]: [int(universe_indices[i]) for i, m in enumerate(universe_mask) if m],
            names[1]: [int(universe_indices[i]) for i, m in enumerate(universe_mask) if not m],
        }

        # Persist filter for prediction mode
        all_artifacts = []
        if mode == "train":
            artifact = (filter_obj, f"branch_filter_{runtime_context.next_op()}", "sklearn")
            all_artifacts.append(artifact)

        result_context, output = self._execute_separation_branches(
            groups=groups,
            sample_indices=sample_indices,
            steps=steps,
            dataset=dataset,
            context=context,
            runtime_context=runtime_context,
            source=source,
            mode=mode,
            loaded_binaries=loaded_binaries,
            prediction_store=prediction_store,
            separation_type="by_filter",
            separation_key=filter_obj.__class__.__name__,
            universe_groups=universe_groups,
            parent_artifacts=all_artifacts,
        )

        return result_context, output

    def _execute_by_source(
        self,
        raw_def: dict[str, Any],
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple["ExecutionContext", StepOutput]:
        """Execute per-source branching.

        This absorbs the functionality of SourceBranchController.

        Syntax:
            {"branch": {
                "by_source": True,  # or "auto"
                "steps": {  # Per-source steps
                    "NIR": [SNV(), SavitzkyGolay()],
                    "markers": [VarianceThreshold()],
                },
            }}

            # Or with shared steps
            {"branch": {
                "by_source": True,
                "steps": [MinMaxScaler()],  # Applied to all sources
            }}
        """
        steps = raw_def.get("steps", {})

        # Validate dataset, resolve source names, and parse step configuration.
        n_sources, source_names, source_steps = self._parse_by_source_steps(steps, dataset)

        # V3: Start branch step recording in trace
        recorder = runtime_context.trace_recorder
        if recorder is not None:
            recorder.start_branch_step(
                step_index=runtime_context.step_number,
                branch_count=n_sources,
                operator_config={"by_source": True, "n_sources": n_sources, "mode": "separation"},
            )

        # Store initial state
        initial_context = context.copy()
        initial_processing = copy.deepcopy(context.selector.processing)

        # Get current processing chains for all sources
        current_processing = list(context.selector.processing) if context.selector.processing else []
        while len(current_processing) < n_sources:
            src_idx = len(current_processing)
            current_processing.append(dataset.features_processings(src_idx))

        # Track new processing chains per source
        new_processing_per_source: list[list[str]] = [list(p) for p in current_processing]

        # Execute per-source pipelines
        source_contexts: list[dict[str, Any]] = []
        all_artifacts = []
        initial_chain = recorder.current_chain() if recorder is not None else None

        for src_idx, src_name in enumerate(source_names):
            source_entry, source_artifacts, updated_processing = self._execute_single_source(
                src_idx=src_idx,
                src_name=src_name,
                source_steps=source_steps,
                n_sources=n_sources,
                current_processing=current_processing,
                initial_context=initial_context,
                context=context,
                recorder=recorder,
                initial_chain=initial_chain,
                dataset=dataset,
                runtime_context=runtime_context,
                mode=mode,
                loaded_binaries=loaded_binaries,
                prediction_store=prediction_store,
            )
            all_artifacts.extend(source_artifacts)
            if updated_processing is not None:
                new_processing_per_source[src_idx] = updated_processing
            source_contexts.append(source_entry)

        # V3: End branch step in trace
        if recorder is not None:
            recorder.end_step()

        return self._build_by_source_result(
            context=context,
            new_processing_per_source=new_processing_per_source,
            source_contexts=source_contexts,
            n_sources=n_sources,
            source_names=source_names,
            all_artifacts=all_artifacts,
        )

    def _parse_by_source_steps(
        self,
        steps: Any,
        dataset: "SpectroDataset",
    ) -> tuple[int, list[str], dict[str, Any]]:
        """Validate the dataset and resolve per-source step configuration.

        Args:
            steps: Raw ``steps`` value from the branch definition.
            dataset: Target multi-source dataset.

        Returns:
            ``(n_sources, source_names, source_steps)`` where ``source_steps``
            maps each source name to its list of pipeline steps.
        """
        # Validate multi-source dataset
        n_sources = dataset.n_sources
        if n_sources == 0:
            raise ValueError(
                "by_source requires a dataset with feature sources. "
                "No sources found in dataset."
            )

        if n_sources == 1:
            logger.warning(
                "by_source called on single-source dataset. "
                "This is effectively a no-op. Consider removing this step."
            )

        # Get source names
        source_names = self._get_source_names(dataset, n_sources)
        logger.info(f"Creating separation branches by source: {n_sources} sources")

        # Parse steps configuration
        if isinstance(steps, dict):
            # Per-source steps: {"NIR": [...], "markers": [...]}
            unknown_sources = [name for name in steps if name not in source_names]
            if unknown_sources:
                raise ValueError(
                    f"Unknown source names in by_source: {unknown_sources}. "
                    f"Available sources: {source_names}"
                )
            source_steps = steps
        elif isinstance(steps, list):
            # Shared steps for all sources
            source_steps = dict.fromkeys(source_names, steps)
        else:
            source_steps = {name: [] for name in source_names}

        return n_sources, source_names, source_steps

    def _execute_single_source(
        self,
        src_idx: int,
        src_name: str,
        source_steps: dict[str, Any],
        n_sources: int,
        current_processing: list,
        initial_context: "ExecutionContext",
        context: "ExecutionContext",
        recorder: Any,
        initial_chain: Any,
        dataset: "SpectroDataset",
        runtime_context: "RuntimeContext",
        mode: str,
        loaded_binaries: list[tuple[str, Any]] | None,
        prediction_store: Any | None,
    ) -> tuple[dict[str, Any], list, list[str] | None]:
        """Execute the pipeline steps for a single source branch.

        Args:
            src_idx: Index of this source.
            src_name: Name of this source.
            source_steps: Mapping of source name to step list.
            n_sources: Total number of sources.
            current_processing: Current processing chains for all sources.
            initial_context: Snapshot of the context before any source ran.
            context: Original execution context (for branch path lookup).
            recorder: Trace recorder (may be ``None``).
            initial_chain: Common prefix before any source sub-pipeline ran.
            dataset: Target dataset.
            runtime_context: Active runtime context.
            mode: Execution mode ("train"/"predict"/"explain").
            loaded_binaries: Default binaries for this step.
            prediction_store: Prediction store for sub-step execution.

        Returns:
            ``(source_entry, source_artifacts, updated_processing)`` where
            ``updated_processing`` is the new processing chain for this source
            or ``None`` when it should be left unchanged.
        """
        branch_steps = source_steps.get(src_name, [])

        logger.info(f"  Source '{src_name}' (index {src_idx}): {self._get_step_names(branch_steps) or '[passthrough]'}")

        # V3: Enter source context in trace recorder
        if recorder is not None:
            recorder.enter_branch(src_idx)
            if initial_chain is not None:
                recorder.reset_chain_to(initial_chain)

        # Create context with processing for only this source
        source_specific_processing = []
        for i in range(n_sources):
            if i == src_idx:
                source_specific_processing.append(list(current_processing[i]))
            else:
                source_specific_processing.append([])  # Empty = skip this source

        source_context = initial_context.copy()
        source_context = source_context.with_processing(source_specific_processing)
        source_context.custom["_current_source_idx"] = src_idx
        source_context.custom["_current_source_name"] = src_name
        # Set branch info
        parent_branch_path = context.selector.branch_path or []
        new_branch_path = parent_branch_path + [src_idx]
        source_context.selector = source_context.selector.with_branch(
            branch_id=src_idx,
            branch_name=src_name,
            branch_path=new_branch_path
        )

        # Get source-specific binaries for prediction mode
        source_binaries = loaded_binaries
        if mode in ("predict", "explain") and runtime_context.artifact_loader:
            source_binaries = runtime_context.artifact_loader.get_step_binaries(
                runtime_context.step_number, branch_id=src_idx
            )
            if not source_binaries:
                source_binaries = loaded_binaries

        # Execute source pipeline steps
        source_artifacts: list = []
        for substep_idx, substep in enumerate(branch_steps):
            if runtime_context.step_runner:
                runtime_context.substep_number = substep_idx
                if recorder is not None:
                    op_type, op_class = self._extract_substep_info(substep)
                    recorder.start_branch_substep(
                        parent_step_index=runtime_context.step_number,
                        branch_id=src_idx,
                        operator_type=op_type,
                        operator_class=op_class,
                        substep_index=substep_idx,
                        branch_name=src_name,
                    )
                result = runtime_context.step_runner.execute(
                    step=substep,
                    dataset=dataset,
                    context=source_context,
                    runtime_context=runtime_context,
                    loaded_binaries=source_binaries,
                    prediction_store=prediction_store
                )
                if recorder is not None:
                    recorder.end_step(is_model=op_type in ("model", "meta_model"))
                source_context = result.updated_context
                source_artifacts.extend(result.artifacts)

        # V3: Exit source context in trace recorder
        if recorder is not None:
            recorder.exit_branch()

        # Update new processing for this source from the context
        updated_processing: list[str] | None = None
        if source_context.selector.processing and len(source_context.selector.processing) > src_idx:
            updated_processing = list(source_context.selector.processing[src_idx])

        # Store the source context
        source_entry = {
            "branch_id": src_idx,
            "source_id": src_idx,
            "name": src_name,
            "source_name": src_name,
            "context": source_context,
            "features_snapshot": None,
            "pipeline_steps": branch_steps,
            "branch_mode": "separation",
        }

        logger.success(f"  Source '{src_name}' processing completed")

        return source_entry, source_artifacts, updated_processing

    def _build_by_source_result(
        self,
        context: "ExecutionContext",
        new_processing_per_source: list[list[str]],
        source_contexts: list[dict[str, Any]],
        n_sources: int,
        source_names: list[str],
        all_artifacts: list,
    ) -> tuple["ExecutionContext", StepOutput]:
        """Assemble the result context and step output for by-source branching.

        Args:
            context: Original execution context.
            new_processing_per_source: Combined processing chains per source.
            source_contexts: Per-source context records for later merges.
            n_sources: Total number of sources.
            source_names: Resolved source names.
            all_artifacts: Artifacts accumulated across all sources.

        Returns:
            ``(result_context, StepOutput)``.
        """
        # Build updated context with combined processing from all sources
        result_context = context.copy()
        result_context = result_context.with_processing(new_processing_per_source)

        # Store source contexts for later merge operations
        result_context.custom["source_branch_contexts"] = source_contexts
        result_context.custom["branch_contexts"] = source_contexts
        result_context.custom["in_source_branch_mode"] = True
        result_context.custom["in_branch_mode"] = True
        result_context.custom["branch_type"] = "separation"
        result_context.custom["separation_type"] = "by_source"

        # Build metadata
        metadata = {
            "branch_count": n_sources,
            "branch_mode": "separation",
            "separation_type": "by_source",
            "n_sources": n_sources,
            "source_names": source_names,
        }

        logger.success(f"Source branch step completed: {n_sources} sources processed")

        return result_context, StepOutput(
            artifacts=all_artifacts,
            metadata=metadata
        )

    @staticmethod
    def _universe_indices(dataset: "SpectroDataset", context: "ExecutionContext") -> np.ndarray:
        """All dataset row indices in the current context, partition-unrestricted.

        The concat-merge reassembly must know every row's owning branch (test
        rows included), while train-mode branch execution only routes the train
        partition. The unrestricted context selector is exactly the universe
        the non-train mode already uses.
        """
        universe_selector = context.selector.copy()
        universe_selector.include_augmented = False
        return dataset._indexer.x_indices(  # noqa: SLF001
            universe_selector, include_augmented=False, include_excluded=False
        )

    @staticmethod
    def _to_universe_groups(local_groups: dict[str, list[int]], universe_indices: np.ndarray) -> dict[str, list[int]]:
        """Convert value-mapping groups (local positions) to global dataset row indices."""
        return {
            name: [int(universe_indices[i]) for i in local]
            for name, local in local_groups.items()
        }

    def _execute_separation_branches(
        self,
        groups: dict[str, list[int]],
        sample_indices: np.ndarray,
        steps: list[Any],
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Any | None = None,
        separation_type: str = "unknown",
        separation_key: str = "",
        universe_groups: dict[str, list[int]] | None = None,
        parent_artifacts: list[Any] | None = None,
    ) -> tuple["ExecutionContext", StepOutput]:
        """Common execution logic for separation branches.

        Args:
            groups: Dict mapping branch names to lists of local indices (into sample_indices)
            sample_indices: Array of actual sample indices in the dataset
            steps: Pipeline steps to execute in each branch (shared list or
                per-branch dict keyed by branch name / partition value)
            universe_groups: Optional dict mapping branch names to GLOBAL
                dataset row indices across ALL partitions — the full-universe
                routing the concat-merge reassembly uses. Falls back to the
                branch's own (train) samples when absent.
            ... (other args same as execute)
        """
        n_branches = len(groups)
        if n_branches == 0:
            logger.warning("No branches after grouping, skipping separation branch")
            return context, StepOutput()

        # V3: Start branch step recording in trace
        recorder = runtime_context.trace_recorder
        if recorder is not None:
            recorder.start_branch_step(
                step_index=runtime_context.step_number,
                branch_count=n_branches,
                operator_config={
                    "separation_type": separation_type,
                    "separation_key": separation_key,
                    "mode": "separation",
                },
            )

        # Parent-owned artifacts must be recorded before child steps take over
        # the trace. Returning their raw tuples after branch finalization loses
        # their owner and leaves the executor with no active step to record.
        all_artifacts = list(parent_artifacts or [])
        if all_artifacts and runtime_context.artifact_registry is not None and runtime_context.save_artifacts:
            from nirs4all.pipeline.execution.step_artifacts import process_step_artifacts

            all_artifacts = process_step_artifacts(
                all_artifacts, step_number=runtime_context.step_number, save_artifacts=True,
                runtime_context=runtime_context, context=context,
            )

        # Determine CoW mode from cache config
        use_cow = self._use_cow_snapshots(runtime_context)

        logger.info(f"  Creating {n_branches} separation branches ({separation_type})")

        # Store initial context as snapshot
        initial_context = context.copy()
        initial_processing = copy.deepcopy(context.selector.processing)
        initial_features_snapshot = self._snapshot_features(dataset, use_cow=use_cow)
        context.custom["pre_branch_features_snapshot"] = self._snapshot_features(dataset)

        # V3: Snapshot chain state
        initial_chain = recorder.current_chain() if recorder else None
        if recorder is not None:
            recorder.end_step()

        # In predict/explain mode, filter to target branch if specified
        target_branch_id = None
        if mode in ("predict", "explain") and hasattr(runtime_context, 'target_model') and runtime_context.target_model:
            target_branch_id = runtime_context.target_model.get("branch_id")

        # Process each group/branch
        branch_contexts: list[dict[str, Any]] = []

        for branch_id, (branch_name, local_indices) in enumerate(groups.items()):
            # Skip if not target branch in predict mode
            if target_branch_id is not None and branch_id != target_branch_id:
                continue

            branch_dict, branch_artifacts = self._execute_single_separation_branch(
                branch_id=branch_id,
                branch_name=branch_name,
                local_indices=local_indices,
                sample_indices=sample_indices,
                universe_sample_indices=universe_groups.get(branch_name) if universe_groups else None,
                steps=steps,
                dataset=dataset,
                context=context,
                runtime_context=runtime_context,
                initial_context=initial_context,
                initial_processing=initial_processing,
                initial_features_snapshot=initial_features_snapshot,
                initial_chain=initial_chain,
                recorder=recorder,
                mode=mode,
                use_cow=use_cow,
                loaded_binaries=loaded_binaries,
                prediction_store=prediction_store,
                separation_type=separation_type,
                separation_key=separation_key,
            )
            branch_contexts.append(branch_dict)
            all_artifacts.extend(branch_artifacts)

        return self._finalize_separation_branches(
            branch_contexts=branch_contexts,
            all_artifacts=all_artifacts,
            context=context,
            recorder=recorder,
            initial_features_snapshot=initial_features_snapshot,
            use_cow=use_cow,
            separation_type=separation_type,
            separation_key=separation_key,
        )

    def _execute_single_separation_branch(
        self,
        branch_id: int,
        branch_name: str,
        local_indices: list[int],
        sample_indices: np.ndarray,
        universe_sample_indices: list[int] | None,
        steps: list[Any],
        dataset: "SpectroDataset",
        context: "ExecutionContext",
        runtime_context: "RuntimeContext",
        initial_context: "ExecutionContext",
        initial_processing: list[Any],
        initial_features_snapshot: list[Any],
        initial_chain: Any,
        recorder: Any,
        mode: str,
        use_cow: bool,
        loaded_binaries: list[tuple[str, Any]] | None,
        prediction_store: Any | None,
        separation_type: str,
        separation_key: str,
    ) -> tuple[dict[str, Any], list[Any]]:
        """Execute a single separation branch and build its context dict.

        Shared state in: initial_context/processing/features/chain snapshots,
        parent ``context`` (for branch_path), ``dataset`` (restored then mutated
        in place), ``runtime_context`` (artifact_load_counter/substep_number
        mutated), ``recorder`` (trace mutated), ``prediction_store``.

        Shared state out: returns the branch context dict to append to
        ``branch_contexts`` and the list of artifacts produced by this branch
        (to extend ``all_artifacts``). The dataset is left snapshotted after the
        branch's processing, matching the original in-loop behavior.
        """
        # Convert local indices to actual sample indices
        branch_sample_indices = sample_indices[local_indices] if local_indices else np.array([], dtype=int)

        logger.info(f"    Branch {branch_id} '{branch_name}': {len(branch_sample_indices)} samples")

        # V3: Enter branch context
        if recorder is not None:
            recorder.enter_branch(branch_id)
            if initial_chain is not None:
                recorder.reset_chain_to(initial_chain)

        # Restore features to initial state
        self._restore_features(dataset, initial_features_snapshot, use_cow=use_cow)

        # Create isolated context for this branch
        branch_context = initial_context.copy()

        # Build branch_path
        parent_branch_path = context.selector.branch_path or []
        new_branch_path = parent_branch_path + [branch_id]

        branch_context.selector = branch_context.selector.with_branch(
            branch_id=branch_id,
            branch_name=branch_name,
            branch_path=new_branch_path
        )
        branch_context.selector.processing = copy.deepcopy(initial_processing)

        # Store sample partition info for downstream controllers
        branch_context.custom["sample_partition"] = {
            "sample_indices": branch_sample_indices.tolist() if isinstance(branch_sample_indices, np.ndarray) else list(branch_sample_indices),
            "n_samples": len(branch_sample_indices),
            "separation_type": separation_type,
            "separation_key": separation_key,
        }
        if universe_sample_indices is not None:
            # Full-universe membership (all partitions) — consumed by the
            # concat-merge reassembly so every dataset row (test included)
            # is rebuilt from its owning branch's transformed features.
            branch_context.custom["sample_partition"]["all_sample_indices"] = list(universe_sample_indices)
            branch_context.custom["sample_partition"]["sample_indices"] = list(universe_sample_indices)

        # Reset artifact counter
        if runtime_context:
            runtime_context.artifact_load_counter = {}

        # Get branch-specific binaries
        branch_binaries = loaded_binaries
        if mode in ("predict", "explain") and runtime_context.artifact_loader:
            branch_binaries = runtime_context.artifact_loader.get_step_binaries(
                runtime_context.step_number, branch_id=branch_id
            )
            if not branch_binaries:
                branch_binaries = loaded_binaries

        branch_artifacts: list[Any] = []

        # Resolve per-branch steps: `steps` is either a shared list (every
        # branch runs the same sub-pipeline) or a per-branch dict keyed by
        # branch name / partition value (D06 syntax).
        branch_steps = self._resolve_branch_steps(steps, branch_name)

        # Execute branch steps
        for substep_idx, substep in enumerate(branch_steps):
            if runtime_context.step_runner:
                runtime_context.substep_number = substep_idx

                if recorder is not None:
                    op_type, op_class = self._extract_substep_info(substep)
                    recorder.start_branch_substep(
                        parent_step_index=runtime_context.step_number,
                        branch_id=branch_id,
                        operator_type=op_type,
                        operator_class=op_class,
                        substep_index=substep_idx,
                        branch_name=branch_name,
                    )

                result = runtime_context.step_runner.execute(
                    step=substep,
                    dataset=dataset,
                    context=branch_context,
                    runtime_context=runtime_context,
                    loaded_binaries=branch_binaries,
                    prediction_store=prediction_store
                )

                if recorder is not None:
                    is_model = op_type in ("model", "meta_model")
                    recorder.end_step(is_model=is_model)

                branch_context = result.updated_context
                branch_artifacts.extend(result.artifacts)

        # V3: Snapshot chain and exit branch
        branch_chain_snapshot = recorder.current_chain() if recorder else None
        if recorder is not None:
            recorder.exit_branch()

        # Snapshot features after processing
        branch_features_snapshot = self._snapshot_features(dataset, use_cow=use_cow)

        # Store branch context
        branch_dict = {
            "branch_id": branch_id,
            "name": branch_name,
            "context": branch_context,
            "features_snapshot": branch_features_snapshot,
            "chain_snapshot": branch_chain_snapshot,
            "branch_mode": "separation",
            "sample_indices": branch_sample_indices.tolist() if isinstance(branch_sample_indices, np.ndarray) else list(branch_sample_indices),
            "use_cow": use_cow,
        }

        logger.success(f"    Branch {branch_id} '{branch_name}' completed")

        return branch_dict, branch_artifacts

    def _finalize_separation_branches(
        self,
        branch_contexts: list[dict[str, Any]],
        all_artifacts: list[Any],
        context: "ExecutionContext",
        recorder: Any,
        initial_features_snapshot: list[Any],
        use_cow: bool,
        separation_type: str,
        separation_key: str,
    ) -> tuple["ExecutionContext", StepOutput]:
        """Finalize separation branch execution after all branches have run.

        Shared state in: the accumulated ``branch_contexts`` and ``all_artifacts``,
        the parent ``context`` (for existing branches + result base), ``recorder``
        (trace end), and the ``initial_features_snapshot`` to release.

        Shared state out: returns the ``(result_context, StepOutput)`` tuple that
        ``_execute_separation_branches`` returns to its caller.
        """
        # V3: End branch step
        if recorder is not None:
            recorder.end_step()

        # Release the initial snapshot (no longer needed after all branches executed)
        self._release_snapshot(initial_features_snapshot, use_cow=use_cow)

        # Handle nested branching
        existing_branches = context.custom.get("branch_contexts", [])
        new_branch_contexts = self._multiply_branch_contexts(existing_branches, branch_contexts, context.custom.get("cv_preprocessing")) if existing_branches else branch_contexts

        # Update result context
        result_context = context.copy()
        result_context.custom["branch_contexts"] = new_branch_contexts
        result_context.custom["in_branch_mode"] = True
        result_context.custom["branch_type"] = "separation"
        result_context.custom["separation_type"] = separation_type

        logger.success(f"Separation branch step completed with {len(new_branch_contexts)} branch(es)")

        return result_context, StepOutput(
            artifacts=all_artifacts,
            metadata={
                "branch_count": len(new_branch_contexts),
                "branch_mode": "separation",
                "separation_type": separation_type,
                "separation_key": separation_key,
            }
        )

    # =========================================================================
    # Helper Methods
    # =========================================================================

    @staticmethod
    def _update_best_refit_chains(
        best_chains: dict,
        prediction_store: Any,
        n_pred_before: int,
        branch_steps: list,
        pipeline_id: str | None = None,
        config_name: str | None = None,
    ) -> None:
        """Update the best-refit-chains accumulator after a branch variant.

        Extracts predictions added during this branch variant, groups by
        model_name, computes average val_score per model, and updates the
        accumulator if this variant produced a better score.

        Each model's entry stores only the preprocessing steps + its own
        model step (not other models in the same branch variant).

        Args:
            best_chains: Accumulator dict (model_name -> BestChainEntry).
            prediction_store: Predictions instance with new entries appended.
            n_pred_before: Buffer length before this branch variant started.
            branch_steps: Expanded steps for this branch variant.
            pipeline_id: Source CV pipeline ID for this branch variant.
            config_name: Source CV config name for this branch variant.
        """
        n_pred_after = prediction_store.num_predictions
        if n_pred_after <= n_pred_before:
            return

        new_entries = prediction_store.slice_after(n_pred_before).iter_entries()

        # Separate branch_steps into preprocessing and model steps.
        preprocessing_steps, model_steps_by_name = BranchController._split_branch_steps(branch_steps)

        # Track candidate variants per model. A single branch variant can emit
        # multiple candidate chains for the same model (for example from
        # finetuning). Refit must keep the best candidate chain, not the mean
        # across all candidates under the model identity.
        candidate_data = BranchController._collect_refit_candidates(new_entries)

        # Pick the best candidate chain per model identity within this branch.
        best_candidate_by_model = BranchController._select_best_refit_candidates(candidate_data)

        # Update accumulator for each model
        BranchController._apply_best_refit_candidates(
            best_chains=best_chains,
            best_candidate_by_model=best_candidate_by_model,
            preprocessing_steps=preprocessing_steps,
            model_steps_by_name=model_steps_by_name,
            branch_steps=branch_steps,
            pipeline_id=pipeline_id,
            config_name=config_name,
        )

    @staticmethod
    def _load_best_params(raw: Any) -> dict:
        """Normalize serialized best_params for candidate matching."""
        if isinstance(raw, str):
            import json
            with contextlib.suppress(json.JSONDecodeError, TypeError):
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            return {}
        if isinstance(raw, dict):
            return raw
        return {}

    @staticmethod
    def _stable_serialize(raw: Any) -> str:
        """Build a stable key for grouping candidate chains."""
        import json

        params = BranchController._load_best_params(raw)
        try:
            return json.dumps(params, sort_keys=True, default=str)
        except Exception:
            return str(params)

    @staticmethod
    def _normalize_model_identity(raw_class: Any, raw_name: Any) -> str:
        """Use model class identity for refit grouping.

        Refit should happen once per model type, even when generator-expanded
        branches assign different user-facing names to the same class.
        """
        if isinstance(raw_class, str) and raw_class:
            return raw_class.rsplit(".", 1)[-1]
        if raw_class is not None:
            return type(raw_class).__name__
        if isinstance(raw_name, str) and raw_name:
            return raw_name
        return "unknown_model"

    @staticmethod
    def _split_branch_steps(branch_steps: list) -> tuple[list, dict[str, dict]]:
        """Split branch steps into preprocessing and named model steps.

        Args:
            branch_steps: Expanded steps for a branch variant.

        Returns:
            ``(preprocessing_steps, model_steps_by_name)`` where model steps are
            dicts carrying a ``"model"`` key, keyed by their resolved name.
        """
        preprocessing_steps: list = []
        model_steps_by_name: dict[str, dict] = {}
        for step in branch_steps:
            if isinstance(step, dict) and "model" in step:
                name = step.get("name") or type(step["model"]).__name__
                model_steps_by_name[name] = step
            else:
                preprocessing_steps.append(step)
        return preprocessing_steps, model_steps_by_name

    @staticmethod
    def _collect_refit_candidates(new_entries: Any) -> dict[tuple[str, str, str], dict[str, Any]]:
        """Group new prediction entries into per-model candidate chains.

        Args:
            new_entries: Iterable of prediction entries appended during the
                branch variant.

        Returns:
            Mapping of ``(model_identity, preprocessings, params_key)`` to the
            candidate record (model identity/name, metric, best_params, avg and
            per-fold scores).
        """
        candidate_data: dict[tuple[str, str, str], dict[str, Any]] = {}

        for entry in new_entries:
            model_name = entry.get("model_name")
            val_score = entry.get("val_score")
            if (
                model_name is None
                or val_score is None
                or entry.get("refit_context") is not None
            ):
                continue

            model_name = str(model_name)
            model_identity = BranchController._normalize_model_identity(
                entry.get("model_classname") or entry.get("model_class"),
                model_name,
            )
            best_params = BranchController._load_best_params(entry.get("best_params"))
            candidate_key = (
                model_identity,
                str(entry.get("preprocessings") or ""),
                BranchController._stable_serialize(best_params),
            )
            candidate = candidate_data.setdefault(
                candidate_key,
                {
                    "model_identity": model_identity,
                    "model_name": model_name,
                    "metric": entry.get("metric", "rmse"),
                    "best_params": best_params,
                    "avg_score": None,
                    "fold_scores": {},
                },
            )

            fold_id = str(entry.get("fold_id") or "")
            if fold_id == "avg":
                candidate["avg_score"] = float(val_score)
                continue
            if fold_id in {"w_avg", "final"}:
                continue

            # Use one score per CV fold. Multiple partition rows for the same
            # fold should not change the candidate's CV ranking.
            candidate["fold_scores"].setdefault(fold_id, float(val_score))

        return candidate_data

    @staticmethod
    def _select_best_refit_candidates(
        candidate_data: dict[tuple[str, str, str], dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Reduce candidate chains to the best one per model identity.

        Args:
            candidate_data: Output of :meth:`_collect_refit_candidates`.

        Returns:
            Mapping of model identity to the winning candidate record (model
            name, average val score, best_params, metric).
        """
        from nirs4all.core.metrics import infer_ascending as _infer_ascending

        best_candidate_by_model: dict[str, dict[str, Any]] = {}
        for candidate in candidate_data.values():
            if candidate["avg_score"] is not None:
                candidate_score = float(candidate["avg_score"])
            else:
                fold_scores = list(candidate["fold_scores"].values())
                if not fold_scores:
                    continue
                candidate_score = float(sum(fold_scores) / len(fold_scores))

            model_identity = str(candidate["model_identity"])
            metric = str(candidate.get("metric", "rmse"))
            ascending = _infer_ascending(metric)
            current_best = best_candidate_by_model.get(model_identity)
            if current_best is not None:
                is_better = (
                    (ascending and candidate_score < current_best["avg_val_score"])
                    or (not ascending and candidate_score > current_best["avg_val_score"])
                )
                if not is_better:
                    continue
            best_candidate_by_model[model_identity] = {
                "model_identity": model_identity,
                "model_name": candidate["model_name"],
                "avg_val_score": candidate_score,
                "best_params": candidate.get("best_params", {}),
                "metric": metric,
            }

        return best_candidate_by_model

    @staticmethod
    def _apply_best_refit_candidates(
        best_chains: dict,
        best_candidate_by_model: dict[str, dict[str, Any]],
        preprocessing_steps: list,
        model_steps_by_name: dict[str, dict],
        branch_steps: list,
        pipeline_id: str | None,
        config_name: str | None,
    ) -> None:
        """Update the accumulator with winning candidates that beat existing ones.

        Mutates ``best_chains`` in place: for each model identity, replaces the
        stored entry only when the candidate's average val score improves on the
        existing entry (or no entry exists yet).

        Args:
            best_chains: Accumulator dict (model identity -> BestChainEntry).
            best_candidate_by_model: Winning candidates from
                :meth:`_select_best_refit_candidates`.
            preprocessing_steps: Preprocessing steps shared by the branch.
            model_steps_by_name: Model steps keyed by resolved name.
            branch_steps: Full expanded steps (fallback for missing model step).
            pipeline_id: Source CV pipeline ID for this branch variant.
            config_name: Source CV config name for this branch variant.
        """
        import copy

        from nirs4all.core.metrics import infer_ascending as _infer_ascending
        from nirs4all.pipeline.config.context import BestChainEntry

        for model_identity, candidate in best_candidate_by_model.items():
            avg_score = float(candidate["avg_val_score"])
            metric = str(candidate["metric"])
            ascending = _infer_ascending(metric)

            existing = best_chains.get(model_identity)
            if existing is not None:
                is_better = (
                    (ascending and avg_score < existing.avg_val_score)
                    or (not ascending and avg_score > existing.avg_val_score)
                )
                if not is_better:
                    continue

            # Build model-specific steps: preprocessing + only this model's step
            model_step = model_steps_by_name.get(str(candidate["model_name"]))
            if model_step is not None:
                model_specific_steps = preprocessing_steps + [model_step]
            else:
                # Fallback: store full branch_steps (shouldn't happen)
                model_specific_steps = branch_steps

            best_chains[model_identity] = BestChainEntry(
                model_name=str(candidate["model_name"]),
                avg_val_score=avg_score,
                branch_steps=copy.deepcopy(model_specific_steps),
                best_params=dict(candidate.get("best_params", {})),
                metric=metric,
                pipeline_id=str(pipeline_id or ""),
                config_name=str(config_name or ""),
            )

    def _get_source_names(
        self,
        dataset: "SpectroDataset",
        n_sources: int
    ) -> list[str]:
        """Get source names from dataset."""
        try:
            source_names = []
            for i in range(n_sources):
                if hasattr(dataset, 'source_name'):
                    name = dataset.source_name(i)
                    if name:
                        source_names.append(name)
                        continue
                source_names.append(f"source_{i}")
            return source_names
        except Exception:
            return [f"source_{i}" for i in range(n_sources)]
