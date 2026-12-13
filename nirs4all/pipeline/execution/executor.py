"""Pipeline executor for executing a single pipeline on a single dataset."""
import contextlib
import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional
from uuid import uuid4

from nirs4all.core.logging import get_logger
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.config.context import ExecutionContext
from nirs4all.pipeline.steps.step_runner import StepRunner
from nirs4all.pipeline.trace import TraceRecorder

logger = get_logger(__name__)

# Default RSS threshold for memory warnings (MB).
_DEFAULT_MEMORY_WARNING_THRESHOLD_MB = 3072

@dataclass
class _StepArtifactValue:
    """Persist a tuple producer's lookup name with its fitted value."""

    name: str
    value: Any
    replay: Any = None

    def __getattr__(self, name: str) -> Any:
        # Unpickling probes attributes before the value field is restored.
        if name == "value":
            raise AttributeError(name)
        return getattr(self.value, name)


class _StepArtifactNames:
    """Expose producer names for tuple artifacts while retaining chain lookup."""

    def __init__(self, provider: Any) -> None:
        self.provider = provider

    def __getattr__(self, name: str) -> Any:
        return getattr(self.provider, name)

    def get_artifacts_for_step(self, *args: Any, **kwargs: Any) -> list[tuple[str, Any]]:
        artifacts = self.provider.get_artifacts_for_step(*args, **kwargs)
        return [(obj.name, obj.value) if isinstance(obj, _StepArtifactValue) else (artifact_id, obj)
                for artifact_id, obj in artifacts]


class PipelineExecutor:
    """Executes a single pipeline configuration on a single dataset.

    Handles:
    - Step-by-step execution
    - Context propagation
    - Artifact management via WorkspaceStore
    - Predictions accumulation for this pipeline

    Attributes:
        step_runner: Executes individual steps
        store: WorkspaceStore for SQLite-backed persistence
        verbose: Verbosity level
        mode: Execution mode (train/predict/explain)
        continue_on_error: Whether to continue on step failures
        artifact_registry: Registry for v2 artifact management
    """

    def __init__(
        self,
        step_runner: StepRunner,
        verbose: int = 0,
        mode: str = "train",
        continue_on_error: bool = False,
        store: Any = None,
        save_artifacts: bool = True,
        save_charts: bool = True,
        artifact_loader: Any = None,
        artifact_registry: Any = None
    ) -> None:
        """Initialize pipeline executor.

        Args:
            step_runner: Step runner for executing individual steps
            verbose: Verbosity level
            mode: Execution mode (train/predict/explain)
            continue_on_error: Whether to continue on step failures
            store: WorkspaceStore for SQLite-backed persistence
            save_artifacts: Whether to save binary artifacts
            save_charts: Whether to save visual outputs
            artifact_loader: Artifact loader for predict/explain modes
            artifact_registry: Artifact registry for v2 artifact management
        """
        self.step_runner = step_runner
        self.verbose = verbose
        self.mode = mode
        self.continue_on_error = continue_on_error
        self.store = store
        self.save_artifacts = save_artifacts
        self.save_charts = save_charts
        self.artifact_loader = artifact_loader
        self.artifact_registry = artifact_registry

        # Execution state
        self.step_number = 0
        self.substep_number = -1
        self.operation_count = 0
        self._shape_metadata_cache: dict[tuple[Any, ...], tuple[tuple[int, int], list[tuple[int, ...]]]] = {}
        self._synced_artifact_ids: set[str] = set()

    def initialize_context(self, dataset: SpectroDataset) -> ExecutionContext:
        """Initialize ExecutionContext for pipeline execution.

        Args:
            dataset: Dataset to create context for

        Returns:
            Initialized ExecutionContext
        """
        from nirs4all.pipeline.config.context import DataSelector, PipelineState, StepMetadata

        selector = DataSelector(
            partition=None,
            processing=[["raw"]] * dataset.features_sources(),
            layout="2d",
            concat_source=True
        )

        state = PipelineState(
            y_processing="numeric",
            step_number=0,
            mode=self.mode
        )

        metadata = StepMetadata()

        # Get aggregate setting from dataset for propagation through pipeline
        aggregate_column = dataset.aggregate

        return ExecutionContext(
            selector=selector,
            state=state,
            metadata=metadata,
            aggregate_column=aggregate_column
        )

    def execute(
        self,
        steps: list[Any],
        config_name: str,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,  # RuntimeContext
        prediction_store: Predictions | None = None,
        generator_choices: list[dict[str, Any]] | None = None,
        original_template: Any | None = None,
    ) -> None:
        """Execute pipeline steps sequentially on dataset.

        Args:
            steps: List of pipeline steps to execute
            config_name: Pipeline configuration name
            dataset: Dataset to process
            context: Initial execution context
            runtime_context: Runtime infrastructure context
            prediction_store: Prediction store for accumulating results
            generator_choices: List of generator choices that produced this pipeline
            original_template: Original authoring-time template for run reload

        Raises:
            RuntimeError: If pipeline execution fails
        """
        # Reset state for this execution
        self.step_number = 0
        self.substep_number = -1
        self.operation_count = 0
        self._shape_metadata_cache.clear()

        logger.starting(f"Starting pipeline {config_name} on dataset {dataset.name}")

        # Compute pipeline hash for identification
        pipeline_hash = self._compute_pipeline_hash(steps)
        start_time = time.monotonic()

        # Begin pipeline in store and wire runtime context
        store, pipeline_id, pipeline_uid = self._begin_pipeline(
            steps,
            config_name,
            dataset,
            runtime_context,
            generator_choices,
            original_template,
            pipeline_hash,
        )

        # Initialize prediction store if not provided
        if prediction_store is None:
            prediction_store = Predictions()

        # Initialize trace recorder for execution trace recording
        trace_recorder = None
        if self.mode == "train" and runtime_context:
            from nirs4all.pipeline.config.context import ExecutionPhase

            trace_recorder = TraceRecorder(
                pipeline_uid=pipeline_uid or "",
                metadata={"dataset": dataset.name, "config_name": config_name,
                          "refit": getattr(runtime_context, "phase", None) == ExecutionPhase.REFIT},
            )
            runtime_context.trace_recorder = trace_recorder

        # Execute all steps
        all_artifacts: list[Any] = []
        steps_completed = False
        capture_started = False
        try:
            if self.mode == "train" and self.save_artifacts and runtime_context is not None and runtime_context.artifact_registry is not None:
                from nirs4all.pipeline.execution.fitted import prepare_sequential_fitted_capture

                previous_training = runtime_context.fitted_training_steps
                previous_predictors = runtime_context.fitted_predictors
                previous_output = runtime_context.fitted_feature_output
                capture_started = prepare_sequential_fitted_capture(steps, runtime_context)
                if capture_started:
                    runtime_context.fitted_predictors = {}
                    context.custom.pop("_fitted_input", None)
            context, dataset = self._execute_steps(
                steps,
                dataset,
                context,
                runtime_context,
                prediction_store,
                all_artifacts
            )

            steps_completed = True
            self._finalize_pipeline(
                steps,
                config_name,
                dataset,
                runtime_context,
                prediction_store,
                all_artifacts,
                trace_recorder,
                store,
                pipeline_id,
                start_time,
            )

        except Exception as e:
            # A later step must not erase predictions from earlier completed
            # models. Persist their trace/artifacts, while retaining failure as
            # the authoritative pipeline status. Never retry failed finalization.
            if not steps_completed and self.mode == "train" and store and pipeline_id and prediction_store.num_predictions:
                try:
                    with store.transaction():
                        self._finalize_pipeline(
                            steps, config_name, dataset, runtime_context, prediction_store,
                            all_artifacts, trace_recorder, store, pipeline_id, start_time,
                            partial=True,
                        )
                except Exception as persistence_error:
                    logger.error(f"Could not persist completed models from failed pipeline {config_name}: {persistence_error}")
            # Fail pipeline in store.  Use try/except to prevent store
            # errors from masking the original pipeline error (e.g. SQLite
            # lock conflicts from concurrent processes).
            if self.mode == "train" and store and pipeline_id:
                with contextlib.suppress(Exception):
                    store.fail_pipeline(pipeline_id, str(e))
            logger.error(
                f"Pipeline {config_name} on dataset {dataset.name} "
                f"failed: {str(e)}"
            )
            import traceback
            traceback.print_exc()
            raise
        finally:
            if capture_started:
                runtime_context.capture_fitted_predictor = False
                runtime_context.fitted_training_steps = previous_training
                runtime_context.fitted_predictors = previous_predictors
                runtime_context.fitted_feature_output = previous_output
                context.custom.pop("_fitted_input", None)

    def _begin_pipeline(
        self,
        steps: list[Any],
        config_name: str,
        dataset: SpectroDataset,
        runtime_context: Any,
        generator_choices: list[dict[str, Any]] | None,
        original_template: Any | None,
        pipeline_hash: str,
    ) -> tuple[Any, Any, Any]:
        """Begin the pipeline in the store and wire the runtime context.

        Resolves the active store, opens a pipeline row in train mode (or builds a
        temporary UID otherwise), and propagates pipeline identifiers and persistence
        flags onto the runtime context.

        Shared state in: pipeline configuration and identifying inputs.
        Shared state out: ``(store, pipeline_id, pipeline_uid)`` consumed by the
        trace recorder, finalization, and failure handling in :meth:`execute`.

        Returns:
            Tuple of (store, pipeline_id, pipeline_uid).
        """
        # Begin pipeline in store (if in train mode)
        pipeline_id = None
        pipeline_uid = None
        store = runtime_context.store if runtime_context else self.store

        if self.mode == "train" and store:
            run_id = runtime_context.run_id if runtime_context else None
            if run_id:
                pipeline_id = store.begin_pipeline(
                    run_id=run_id,
                    name=config_name,
                    expanded_config=steps,
                    generator_choices=generator_choices or [],
                    dataset_name=dataset.name,
                    dataset_hash=dataset.content_hash(),
                    original_template=original_template,
                )
                # Use pipeline_id as pipeline_uid for backward compatibility
                pipeline_uid = pipeline_id

                # Set on runtime_context
                if runtime_context:
                    runtime_context.pipeline_uid = pipeline_uid
                    runtime_context.pipeline_id = pipeline_id
                    runtime_context.pipeline_name = config_name
        else:
            # For predict/explain modes, use temporary UID
            pipeline_uid = f"temp_{pipeline_hash}"

        # Artifact identity must distinguish executions even for memory-only or
        # parallel workers without a store. Configuration names are not unique:
        # the same pipeline can fit different data in consecutive runs.
        if self.mode == "train" and pipeline_id is None:
            pipeline_uid = str(uuid4())
        if runtime_context and self.mode == "train":
            runtime_context.pipeline_uid = pipeline_uid

        # Always set pipeline_name on runtime context for controllers
        if runtime_context:
            if not runtime_context.pipeline_name:
                runtime_context.pipeline_name = config_name
            runtime_context.save_artifacts = self.save_artifacts
            runtime_context.save_charts = self.save_charts

        return store, pipeline_id, pipeline_uid

    def _finalize_pipeline(
        self,
        steps: list[Any],
        config_name: str,
        dataset: SpectroDataset,
        runtime_context: Any,
        prediction_store: Predictions,
        all_artifacts: list[Any],
        trace_recorder: Any,
        store: Any,
        pipeline_id: Any,
        start_time: float,
        *,
        partial: bool = False,
    ) -> None:
        """Persist completed model evidence; partial failures never become successes.

        Runs the post-execution success path: build chains from the trace, flush
        artifact-registry records, flush predictions, complete the pipeline row, and
        log the best result. Intended to run inside the ``try`` block of
        :meth:`execute` so any failure propagates to the shared failure handler.

        Shared state in: the artifacts, trace recorder, store handles, and timing
        produced earlier in :meth:`execute`.
        Shared state out: none returned; side effects on ``store``,
        ``self._synced_artifact_ids``, and logging.
        """
        # Build chain from trace and save to store
        if trace_recorder is not None and store and pipeline_id:
            from nirs4all.pipeline.storage.chain_builder import ChainBuilder
            relation_replay_manifest = self._relation_replay_manifest_from_dataset(dataset)
            trace = trace_recorder.finalize(
                preprocessing_chain=dataset.short_preprocessings_str(),
                metadata={"n_steps": len(steps), "n_artifacts": len(all_artifacts)}
            )
            chain_builder = ChainBuilder(trace, self.artifact_registry)
            for chain_data in chain_builder.build_all():
                if partial and not chain_data.get("fold_artifacts"):
                    continue
                if relation_replay_manifest is not None:
                    chain_data = {**chain_data, "relation_replay_manifest": relation_replay_manifest}
                store.save_chain(pipeline_id=pipeline_id, **chain_data)

            # Flush ArtifactRegistry records to WorkspaceStore so that
            # chain replay and export can load artifacts via the store.
            # Only register artifacts not yet synced (tracked via _synced_artifact_ids).
            if self.artifact_registry is not None:
                for record in self.artifact_registry.get_all_records():
                    if record.artifact_id in self._synced_artifact_ids:
                        continue
                    store.register_existing_artifact(
                        artifact_id=record.artifact_id,
                        path=record.path,
                        content_hash=record.content_hash,
                        operator_class=record.class_name,
                        artifact_type=record.artifact_type.value,
                        format=record.format,
                        size_bytes=record.size_bytes,
                    )
                    self._synced_artifact_ids.add(record.artifact_id)

        # Flush predictions to store so they can be looked up by ID
        if self.mode == "train" and store and pipeline_id and prediction_store.num_predictions > 0:
            self._flush_predictions_to_store(
                store,
                pipeline_id,
                prediction_store,
                runtime_context=runtime_context,
                require_exact_chain=partial,
            )

        if partial:
            return

        # Complete pipeline in store
        if self.mode == "train" and store and pipeline_id:
            duration_ms = int((time.monotonic() - start_time) * 1000)
            best_val = 0.0
            best_test = 0.0
            metric = ""
            if prediction_store.num_predictions > 0:
                # Get the avg fold entry (RMSECV) instead of best single fold
                avg_entry = prediction_store.get_best(ascending=None, fold_id="avg")
                if avg_entry:
                    best_val = avg_entry.get("val_score", 0.0) or 0.0
                    best_test = avg_entry.get("test_score", 0.0) or 0.0
                    metric = avg_entry.get("metric", "") or ""
                else:
                    # Fallback to best entry if no avg fold exists
                    pipeline_best = prediction_store.get_best(ascending=None, score_scope="all")
                    if pipeline_best:
                        best_val = pipeline_best.get("val_score", 0.0) or 0.0
                        best_test = pipeline_best.get("test_score", 0.0) or 0.0
                        metric = pipeline_best.get("metric", "") or ""
            store.complete_pipeline(
                pipeline_id=pipeline_id,
                best_val=best_val,
                best_test=best_test,
                metric=metric,
                duration_ms=duration_ms,
            )

        # Print best result if predictions were generated
        if prediction_store.num_predictions > 0:
            # Use None for ascending to let ranker infer from metric
            pipeline_best = prediction_store.get_best(
                ascending=None, score_scope="all"
            )
            if pipeline_best:
                logger.success(f"Pipeline Best: {Predictions.pred_short_string(pipeline_best)}")

            logger.debug(
                f"Pipeline {config_name} completed successfully "
                f"on dataset {dataset.name}"
            )

    @staticmethod
    def _relation_replay_manifest_from_dataset(dataset: SpectroDataset) -> Any | None:
        """Build the optional N9 relation replay manifest carried by a materialized dataset."""
        materialization_manifest = getattr(dataset, "__dict__", {}).get("_relation_materialization_manifest")
        if materialization_manifest is None:
            return None
        if not isinstance(materialization_manifest, Mapping):
            raise ValueError(
                "Dataset relation materialization manifest must be a mapping so it can be saved for replay."
            )
        try:
            from nirs4all.data.relation_replay_manifest import build_relation_replay_manifest

            fit_influence_policy = getattr(dataset, "__dict__", {}).get("_relation_fit_influence_policy")
            meta_feature_plan = getattr(dataset, "__dict__", {}).get("_relation_meta_feature_plan")
            return build_relation_replay_manifest(
                materialization=materialization_manifest,
                fit_influence_policy=fit_influence_policy,
                meta_feature_plan=meta_feature_plan,
            )
        except ValueError as exc:
            raise ValueError(
                "Dataset relation replay metadata is invalid and cannot be saved for replay."
            ) from exc

    def _flush_predictions_to_store(
        self,
        store: Any,
        pipeline_id: str,
        prediction_store: Predictions,
        runtime_context: Any = None,
        *,
        require_exact_chain: bool = False,
    ) -> None:
        """Flush in-memory predictions to the SQLite store.

        Maps each prediction to its corresponding chain via step_idx → model_step_idx,
        preserving the Predictions object's short ID as the store prediction_id.
        """
        chains_df = store.get_chains_for_pipeline(pipeline_id)
        if chains_df.is_empty():
            return

        # Build row cache for disambiguating chains that share the same model_step_idx
        chain_rows = list(chains_df.iter_rows(named=True))

        def _parse_branch_path(value: Any) -> list[int]:
            if isinstance(value, list):
                return [int(v) for v in value]
            if isinstance(value, str) and value:
                try:
                    decoded = json.loads(value)
                    if isinstance(decoded, list):
                        return [int(v) for v in decoded]
                except (TypeError, ValueError):
                    return []
            return []

        if require_exact_chain:
            # A failed model can already have emitted predictions for its first
            # folds, but its step was omitted from the completed execution trace.
            # Do not let the normal compatibility fallback attach those rows to
            # the preceding successful model's chain.
            completed = Predictions()
            completed.extend_from_list([
                prediction for prediction in prediction_store.iter_entries()
                if any(
                    int(prediction.get("step_idx", 0) or 0) == int(row.get("model_step_idx", 0) or 0)
                    and (prediction.get("model_classname") or prediction.get("model_class")) == row.get("model_class")
                    and (
                        prediction.get("branch_id") is None
                        or _parse_branch_path(row.get("branch_path"))[:1] == [int(prediction["branch_id"])]
                    )
                    for row in chain_rows
                )
            ])
            prediction_store = completed

        def _register_first(mapping: dict[Any, str], key: Any, chain_id: str) -> None:
            if key not in mapping:
                mapping[key] = chain_id

        step_rows_present: set[int] = set()
        first_by_scope: dict[int | None, str] = {}
        first_by_scope_branch: dict[tuple[int | None, int], str] = {}
        first_by_scope_class: dict[tuple[int | None, str], str] = {}
        first_by_scope_preproc: dict[tuple[int | None, str], str] = {}
        first_by_scope_branch_class: dict[tuple[int | None, int, str], str] = {}
        first_by_scope_branch_preproc: dict[tuple[int | None, int, str], str] = {}
        first_by_scope_class_preproc: dict[tuple[int | None, str, str], str] = {}
        first_by_scope_branch_class_preproc: dict[tuple[int | None, int, str, str], str] = {}

        for row in chain_rows:
            chain_id = str(row["chain_id"])
            step_idx = int(row.get("model_step_idx", 0) or 0)
            step_rows_present.add(step_idx)

            branch_path = _parse_branch_path(row.get("branch_path"))
            branch_root = int(branch_path[0]) if branch_path else None
            model_class = str(row.get("model_class") or "")
            preprocessings = str(row.get("preprocessings") or "")

            for scope in (None, step_idx):
                _register_first(first_by_scope, scope, chain_id)

                if branch_root is not None:
                    _register_first(first_by_scope_branch, (scope, branch_root), chain_id)

                if model_class:
                    _register_first(first_by_scope_class, (scope, model_class), chain_id)

                if preprocessings:
                    _register_first(first_by_scope_preproc, (scope, preprocessings), chain_id)

                if branch_root is not None and model_class:
                    _register_first(
                        first_by_scope_branch_class,
                        (scope, branch_root, model_class),
                        chain_id,
                    )

                if branch_root is not None and preprocessings:
                    _register_first(
                        first_by_scope_branch_preproc,
                        (scope, branch_root, preprocessings),
                        chain_id,
                    )

                if model_class and preprocessings:
                    _register_first(
                        first_by_scope_class_preproc,
                        (scope, model_class, preprocessings),
                        chain_id,
                    )

                if branch_root is not None and model_class and preprocessings:
                    _register_first(
                        first_by_scope_branch_class_preproc,
                        (scope, branch_root, model_class, preprocessings),
                        chain_id,
                    )

        chains_by_artifact: dict[str, list[dict[str, Any]]] = {}
        for row in chain_rows:
            fold_artifacts = row.get("fold_artifacts") or {}
            if isinstance(fold_artifacts, str):
                fold_artifacts = json.loads(fold_artifacts)
            for artifact_id in set(fold_artifacts.values()):
                chains_by_artifact.setdefault(artifact_id, []).append(row)

        def _select_chain_id(pred: dict[str, Any]) -> str:
            """Match an exact fitted artifact before metadata-only summaries."""
            artifact_id = pred.get("model_artifact_id")
            if artifact_id:
                candidates = chains_by_artifact.get(artifact_id, [])
                branch_path = pred.get("branch_path")
                if branch_path:
                    candidates = [row for row in candidates if _parse_branch_path(row.get("branch_path")) == branch_path]
                elif pred.get("branch_id") is not None:
                    candidates = [row for row in candidates
                                  if _parse_branch_path(row.get("branch_path"))[:1] == [int(pred["branch_id"])]]
                candidates = [row for row in candidates if row.get("model_step_idx") == pred.get("step_idx")]
                if len(candidates) != 1:
                    raise ValueError(
                        f"Cannot persist fitted prediction {pred.get('model_name')!r}: artifact {artifact_id!r} "
                        f"must identify exactly one chain at its producing step/branch; found {len(candidates)}."
                    )
                return str(candidates[0]["chain_id"])
            step_idx = int(pred.get("step_idx", 0) or 0)
            scope = step_idx if step_idx in step_rows_present else None
            selected_chain_id = first_by_scope.get(scope) or first_by_scope.get(None)
            if selected_chain_id is None and chain_rows:
                selected_chain_id = str(chain_rows[0]["chain_id"])

            branch_id = pred.get("branch_id")
            branch_key: int | None = None
            branch_applied = False
            if branch_id is not None:
                try:
                    branch_key = int(branch_id)
                except (TypeError, ValueError):
                    branch_key = None

                if branch_key is not None:
                    branch_candidate = first_by_scope_branch.get((scope, branch_key))
                    if branch_candidate is not None:
                        selected_chain_id = branch_candidate
                        branch_applied = True

            model_classname = pred.get("model_classname") or pred.get("model_class")
            class_key = str(model_classname) if model_classname else None
            class_applied = False
            if class_key:
                if branch_applied and branch_key is not None:
                    class_candidate = first_by_scope_branch_class.get((scope, branch_key, class_key))
                else:
                    class_candidate = first_by_scope_class.get((scope, class_key))

                if class_candidate is not None:
                    selected_chain_id = class_candidate
                    class_applied = True

            preprocessings = pred.get("preprocessings")
            preproc_key = str(preprocessings) if preprocessings else None
            if preproc_key:
                if branch_applied and class_applied and branch_key is not None and class_key is not None:
                    preproc_candidate = first_by_scope_branch_class_preproc.get(
                        (scope, branch_key, class_key, preproc_key)
                    )
                elif branch_applied and branch_key is not None:
                    preproc_candidate = first_by_scope_branch_preproc.get((scope, branch_key, preproc_key))
                elif class_applied and class_key is not None:
                    preproc_candidate = first_by_scope_class_preproc.get((scope, class_key, preproc_key))
                else:
                    preproc_candidate = first_by_scope_preproc.get((scope, preproc_key))

                if preproc_candidate is not None:
                    selected_chain_id = preproc_candidate

            return str(selected_chain_id or "")

        refit_fold_override = None
        refit_context_override = None
        if runtime_context is not None:
            refit_fold_override = getattr(runtime_context, "refit_fold_id", None)
            refit_context_override = getattr(runtime_context, "refit_context_name", None)
            if getattr(runtime_context, "phase", None) is not None:
                from nirs4all.pipeline.config.context import ExecutionPhase

                if runtime_context.phase == ExecutionPhase.REFIT:
                    refit_fold_override = refit_fold_override or "final"

        prediction_store.flush(
            pipeline_id=pipeline_id,
            store=store,
            chain_id_resolver=_select_chain_id,
            fold_id_override=str(refit_fold_override) if refit_fold_override is not None else None,
            refit_context_override=refit_context_override,
        )

        # Update chain summary columns with CV/final scores (bulk)
        chain_ids = [str(row["chain_id"]) for row in chain_rows]
        if chain_ids and hasattr(store, "bulk_update_chain_summaries"):
            store.bulk_update_chain_summaries(chain_ids)
        elif hasattr(store, "update_chain_summary"):
            for chain_row in chain_rows:
                store.update_chain_summary(str(chain_row["chain_id"]))

    def _execute_steps(
        self,
        steps: list[Any],
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,
        prediction_store: Predictions,
        all_artifacts: list[Any]
    ) -> tuple[ExecutionContext, SpectroDataset]:
        """Execute all steps in sequence.

        Handles pipeline branching: when a branch step is encountered, subsequent
        steps are executed on each branch context independently.

        Args:
            steps: List of steps to execute
            dataset: Dataset to process
            context: Current execution context
            runtime_context: Runtime infrastructure context
            prediction_store: Prediction store
            all_artifacts: List to accumulate artifacts

        Returns:
            Updated execution context and current dataset
        """
        if self.mode in ("predict", "explain") and runtime_context is not None:
            provider = runtime_context.artifact_provider
            if provider is not None and not isinstance(provider, _StepArtifactNames):
                runtime_context.artifact_provider = _StepArtifactNames(provider)

        if self.mode in ("predict", "explain"):
            self._set_cv_replay_bounds(context, runtime_context, list(range(1, len(steps) + 1)))
        elif runtime_context is not None:
            from nirs4all.pipeline.config.context import ExecutionPhase
            from nirs4all.pipeline.execution.refit.executor import _step_is_splitter

            def needs_fold_plan(step: Any) -> bool:
                if isinstance(step, list):
                    return any(needs_fold_plan(item) for item in step)
                if isinstance(step, dict):
                    if "branch" in step:
                        branch = step["branch"]
                        children = branch.get("steps", []) if isinstance(branch, dict) else branch
                        return any(needs_fold_plan(child) for child in children.values()) if isinstance(children, dict) else needs_fold_plan(children)
                    if "finetune_params" in step:
                        return True
                return _step_is_splitter(step)

            # A refit with a captured graph owns its replay. Otherwise keep
            # branch paths and source schemas with the model that consumed them.
            if runtime_context.phase == ExecutionPhase.REFIT:
                runtime_context._cv_planning = not runtime_context.capture_fitted_predictor
            else:
                runtime_context._cv_planning = bool(dataset.folds) or needs_fold_plan(steps)

        for step in steps:
            self.step_number += 1
            self.substep_number = 0
            self.operation_count = 0

            # Sync step number to runtime_context
            if runtime_context:
                runtime_context.step_number = self.step_number
                runtime_context.substep_number = self.substep_number
                runtime_context.operation_count = self.operation_count
                runtime_context.reset_processing_counter()  # Reset for unique artifact IDs within step

            # Update context with current step number
            if isinstance(context, ExecutionContext):
                context = context.with_step_number(self.step_number)

            # Load binaries if in prediction/explain mode
            loaded_binaries = None
            if self.mode in ("predict", "explain") and self.artifact_loader:
                loaded_binaries = self.artifact_loader.get_step_binaries(self.step_number)
                if self.verbose > 1 and loaded_binaries:
                    print(f"Loaded {', '.join(b[0] for b in loaded_binaries)} binaries for step {self.step_number}")

            # Check if we're in branch mode and this is NOT a branch step
            branch_contexts = context.custom.get("branch_contexts", [])
            is_branch_step = isinstance(step, dict) and "branch" in step
            # Merge steps need access to all branch contexts, so they execute globally
            is_merge_step = isinstance(step, dict) and "merge" in step

            if branch_contexts and not is_branch_step and not is_merge_step:
                # Execute step on each branch context
                context = self._execute_step_on_branches(
                    step=step,
                    dataset=dataset,
                    context=context,
                    runtime_context=runtime_context,
                    loaded_binaries=loaded_binaries,
                    prediction_store=prediction_store,
                    all_artifacts=all_artifacts
                )
                context, dataset = self._consume_dataset_override(context, dataset)
            else:
                # Normal execution (single context)
                context = self._execute_single_step(
                    step=step,
                    dataset=dataset,
                    context=context,
                    runtime_context=runtime_context,
                    loaded_binaries=loaded_binaries,
                    prediction_store=prediction_store,
                    all_artifacts=all_artifacts
                )
                context, dataset = self._consume_dataset_override(context, dataset)

        return context, dataset

    def _consume_dataset_override(
        self,
        context: ExecutionContext,
        current_dataset: SpectroDataset,
    ) -> tuple[ExecutionContext, SpectroDataset]:
        """Promote a controller-provided dataset override to the pipeline dataset."""
        override = self._peek_dataset_override(context)
        if override is None:
            return context, current_dataset

        sentinel = object()
        saved_override = context.custom.pop("dataset_override", sentinel)
        try:
            result_context = context.copy()
        finally:
            if saved_override is not sentinel:
                context.custom["dataset_override"] = saved_override
        result_context = result_context.with_processing([["raw"]] * override.features_sources())
        result_context.aggregate_column = override.aggregate
        logger.debug(
            f"Dataset override consumed after step {self.step_number}: "
            f"{current_dataset.name} -> {override.name}"
        )
        return result_context, override

    @staticmethod
    def _peek_dataset_override(context: ExecutionContext) -> SpectroDataset | None:
        override = context.custom.get("dataset_override")
        if override is None:
            return None
        if not isinstance(override, SpectroDataset):
            raise TypeError(
                "ExecutionContext.custom['dataset_override'] must be a SpectroDataset, "
                f"got {type(override).__name__}."
            )
        return override

    def _execute_step_on_branches(
        self,
        step: Any,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,
        loaded_binaries: list | None = None,
        prediction_store: Predictions | None = None,
        all_artifacts: list | None = None
    ) -> ExecutionContext:
        """Execute a step on all branch contexts.

        Args:
            step: Step to execute
            dataset: Dataset to process
            context: Context containing branch_contexts in custom dict
            runtime_context: Runtime infrastructure context
            loaded_binaries: Pre-loaded binaries for predict mode
            prediction_store: Prediction store
            all_artifacts: List to accumulate artifacts

        Returns:
            Updated context with updated branch contexts
        """
        branch_contexts = context.custom.get("branch_contexts", [])

        if not branch_contexts:
            # No branches, execute normally
            return self._execute_single_step(
                step, dataset, context, runtime_context,
                loaded_binaries, prediction_store, all_artifacts
            )

        logger.debug(f"Executing step on {len(branch_contexts)} branch(es)")

        updated_branch_contexts: list[Any] = []

        for branch_info in branch_contexts:
            self._execute_step_on_single_branch(
                step=step,
                dataset=dataset,
                runtime_context=runtime_context,
                loaded_binaries=loaded_binaries,
                prediction_store=prediction_store,
                all_artifacts=all_artifacts,
                branch_info=branch_info,
                updated_branch_contexts=updated_branch_contexts,
            )

        # Update context with new branch contexts
        result_context = context.copy()
        result_context.custom["branch_contexts"] = updated_branch_contexts

        # Sync operation_count back from runtime_context
        if runtime_context:
            self.operation_count = runtime_context.operation_count

        return result_context

    def _restore_branch_snapshot(
        self,
        dataset: SpectroDataset,
        branch_info: dict,
        runtime_context: Any,
    ) -> None:
        """Restore dataset features and trace chain from a branch snapshot.

        Reinstates the per-branch feature sources (CoW or deep-copy) and, when
        present, the trace recorder's operator chain so that this branch's
        post-branch steps see the data and chain produced by that branch.

        Shared state in/out: mutates ``dataset._features`` and, when a chain
        snapshot exists, ``runtime_context.trace_recorder``.
        """
        # Restore dataset features from branch snapshot if available
        # This ensures each branch's post-branch steps (like model) use the correct
        # feature data that was produced by that branch's preprocessing steps
        features_snapshot = branch_info.get("features_snapshot")
        if features_snapshot is not None:
            from nirs4all.controllers.data.branch import BranchController
            BranchController()._restore_features(dataset, features_snapshot, use_cow=branch_info.get("use_cow", False))

        # V3: Restore chain state from branch snapshot if available
        # This ensures each branch's post-branch steps use the correct operator chain
        # for artifact ID generation (fixes MetaModel chain_path issues across branches)
        chain_snapshot = branch_info.get("chain_snapshot")
        if chain_snapshot is not None and runtime_context and runtime_context.trace_recorder:
            runtime_context.trace_recorder.reset_chain_to(chain_snapshot)

    def _resolve_branch_binaries(
        self,
        branch_context: ExecutionContext,
        branch_id: Any,
        runtime_context: Any,
        loaded_binaries: list | None,
    ) -> list | None:
        """Resolve the binaries to inject for a branch step in predict/explain mode.

        Returns ``None`` in train mode. Otherwise tries the artifact provider
        (minimal pipeline) then the artifact loader, with the full ``branch_path``
        preferred over a bare ``branch_id``, and finally falls back to the
        non-branch ``loaded_binaries``.

        Shared state in: ``branch_context`` selector, ``loaded_binaries``.
        Shared state out: returns ``branch_binaries`` for this branch.
        """
        # For predict mode, load binaries specifically for this branch
        branch_binaries = None
        if self.mode in ("predict", "explain"):
            # Get the full branch_path from context (handles nested branches)
            branch_path = getattr(branch_context.selector, 'branch_path', None)

            # First try artifact_provider (for minimal pipeline)
            if runtime_context and hasattr(runtime_context, 'artifact_provider') and runtime_context.artifact_provider:
                # Use artifact_provider for minimal pipeline prediction
                # Try to get branch-specific artifacts
                branch_binaries = runtime_context.artifact_provider.get_artifacts_for_step(
                    self.step_number, branch_path=branch_path, branch_id=branch_id
                )
                if not branch_binaries:
                    # Try without branch qualifier (may be a non-branch step artifact)
                    branch_binaries = runtime_context.artifact_provider.get_artifacts_for_step(self.step_number)
            elif self.artifact_loader:
                # Fallback to artifact_loader for traditional prediction
                if branch_path:
                    # Use full branch_path for proper nested branch matching
                    branch_binaries = self.artifact_loader.get_step_binaries(
                        self.step_number, branch_path=branch_path
                    )
                else:
                    # Fallback to simple branch_id
                    branch_binaries = self.artifact_loader.get_step_binaries(
                        self.step_number, branch_id=branch_id
                    )

            if not branch_binaries:
                # Fallback to non-branch binaries if no branch-specific ones exist
                branch_binaries = loaded_binaries

        return branch_binaries

    def _execute_step_on_single_branch(
        self,
        step: Any,
        dataset: SpectroDataset,
        runtime_context: Any,
        loaded_binaries: list | None,
        prediction_store: Predictions | None,
        all_artifacts: list | None,
        branch_info: dict,
        updated_branch_contexts: list[Any],
    ) -> None:
        """Execute a step on one branch and record the resulting branch context.

        Runs the body of the per-branch loop for a single ``branch_info``: restore
        snapshot, resolve binaries, record trace start/shapes, execute the step,
        record end/output/artifacts, and append the updated branch context to
        ``updated_branch_contexts``. On failure with ``continue_on_error`` the
        original ``branch_info`` is appended and a warning logged; otherwise a
        ``RuntimeError`` is raised, propagating out of the loop exactly as before.

        Shared state in/out: appends to ``updated_branch_contexts`` and extends
        ``all_artifacts``; mutates ``dataset`` and ``runtime_context`` via the
        snapshot restore, trace recording, and step execution.
        """
        branch_id = branch_info["branch_id"]
        branch_name = branch_info["name"]
        branch_context = branch_info["context"]

        self._restore_branch_snapshot(dataset, branch_info, runtime_context)

        logger.debug(f"Branch {branch_id} ({branch_name})")

        # Update step number on branch context
        branch_context = branch_context.with_step_number(self.step_number)

        branch_binaries = self._resolve_branch_binaries(
            branch_context, branch_id, runtime_context, loaded_binaries
        )

        # Extract operator info for trace recording
        operator_type, operator_class, operator_config = self._extract_step_info(step)

        # Get branch_path from context
        branch_path = getattr(branch_context.selector, 'branch_path', [])
        branch_name_ctx = getattr(branch_context.selector, 'branch_name', '') or ''

        # Record step start in execution trace for this branch
        if runtime_context:
            runtime_context.record_step_start(
                step_index=self.step_number,
                operator_type=operator_type,
                operator_class=operator_class,
                operator_config=operator_config,
                branch_path=branch_path,
                branch_name=branch_name_ctx or branch_name,
                mode=self.mode
            )
            # Record input shapes for branch step (parity with non-branch execution)
            self._record_dataset_shapes(
                dataset,
                branch_context,
                runtime_context,
                is_input=True,
            )

        # Execute step on this branch
        try:
            step_result = self.step_runner.execute(
                step=step,
                dataset=dataset,
                context=branch_context,
                runtime_context=runtime_context,
                loaded_binaries=branch_binaries,
                prediction_store=prediction_store
            )

            # Record output shapes after execution for branch steps
            if runtime_context:
                self._record_dataset_shapes(
                    dataset,
                    step_result.updated_context,
                    runtime_context,
                    is_input=False,
                )

            # Process artifacts
            processed_artifacts = self._process_step_artifacts(
                step_result.artifacts,
                runtime_context=runtime_context,
                branch_id=branch_id,
                branch_name=branch_name,
                context=step_result.updated_context,
            )
            if all_artifacts is not None:
                all_artifacts.extend(processed_artifacts)

            # Record step end in execution trace
            if runtime_context:
                is_model = operator_type in ("model", "meta_model")
                runtime_context.record_step_end(is_model=is_model)

            from nirs4all.controllers.data.branch import BranchController

            # Update branch context
            updated_branch_contexts.append({
                "branch_id": branch_id,
                "name": branch_name,
                "context": step_result.updated_context,
                # Preserve any additional metadata
                **{k: v for k, v in branch_info.items()
                   if k not in ("branch_id", "name", "context", "features_snapshot")},
                "features_snapshot": BranchController()._snapshot_features(
                    dataset, use_cow=branch_info.get("use_cow", False)
                ),
            })

        except Exception as e:
            # Record step end even on failure
            if runtime_context:
                runtime_context.record_step_end(skip_trace=True)
            from nirs4all.analysis.results import TransferSelectionError

            TransferSelectionError.reraise_if_present(e)
            if self.continue_on_error:
                logger.warning(f"Branch {branch_id} step {self.step_number} failed: {str(e)}")
                # Keep original context on failure
                updated_branch_contexts.append(branch_info)
            else:
                raise RuntimeError(
                    f"Pipeline step {self.step_number} failed on branch {branch_id}: {str(e)}"
                ) from e

    def _set_cv_replay_bounds(self, context: ExecutionContext, runtime_context: Any, indices: list[int]) -> None:
        from nirs4all.pipeline.execution.preprocessing import FoldPreprocessedModel

        if runtime_context is None or runtime_context.artifact_provider is None:
            return
        for index in indices:
            artifacts = runtime_context.artifact_provider.get_artifacts_for_step(index)
            for _, model in artifacts:
                if isinstance(model, FoldPreprocessedModel):
                    context.custom["cv_replay_bounds"] = (model.preprocessing.start_step, index)
                    return

    def _execute_single_step(
        self,
        step: Any,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,
        loaded_binaries: list | None = None,
        prediction_store: Predictions | None = None,
        all_artifacts: list | None = None
    ) -> ExecutionContext:
        """Execute a single step (non-branched).

        Args:
            step: Step to execute
            dataset: Dataset to process
            context: Current execution context
            runtime_context: Runtime infrastructure context
            loaded_binaries: Pre-loaded binaries for predict mode
            prediction_store: Prediction store
            all_artifacts: List to accumulate artifacts

        Returns:
            Updated context
        """
        # Handle subpipelines in training mode: iterate substeps individually
        # so each operator gets its own step cache check. This enables prefix
        # sharing across generator variants (e.g., _cartesian_ combinations that
        # share the same first transform get a cache hit on the second variant).
        # In predict/explain mode, delegate to StepRunner for target_sub_index handling.
        if isinstance(step, list) and self.mode == "train":
            for substep_idx, substep in enumerate(step):
                if runtime_context:
                    runtime_context.substep_number = substep_idx
                context = self._execute_single_step(
                    substep, dataset, context, runtime_context,
                    loaded_binaries, prediction_store, all_artifacts
                )
            if runtime_context:
                runtime_context.substep_number = -1
            return context

        # Extract operator info for trace recording
        operator_type, operator_class, operator_config = self._extract_step_info(step)

        # Record step start in execution trace
        if runtime_context:
            branch_path = getattr(context.selector, 'branch_path', [])
            branch_name = getattr(context.selector, 'branch_name', '') or ''
            runtime_context.record_step_start(
                step_index=self.step_number,
                operator_type=operator_type,
                operator_class=operator_class,
                operator_config=operator_config,
                branch_path=branch_path,
                branch_name=branch_name,
                mode=self.mode
            )
            # Record input shapes before execution
            self._record_dataset_shapes(dataset, context, runtime_context, is_input=True)

        from nirs4all.pipeline.execution.preprocessing import feature_step

        if self.mode in ("predict", "explain") and feature_step(step)[0]:
            bounds = context.custom.get("cv_replay_bounds")
            if bounds and bounds[0] <= self.step_number <= bounds[1]:
                return context

        # --- Step cache: lookup before execution ---
        step_cache = getattr(runtime_context, 'step_cache', None) if runtime_context else None
        step_cacheable = False
        pre_step_data_hash = None

        if step_cache is not None and self.mode == "train" and self._is_step_cacheable(step):
            step_cacheable = True
            step_hash = self._step_cache_key_hash(step)

            t_hash = time.monotonic()
            pre_step_data_hash = self._step_cache_data_hash(dataset)
            step_cache.record_hash_time(time.monotonic() - t_hash)

            selector = context.selector if isinstance(context, ExecutionContext) else None

            cached_state = step_cache.get(step_hash, pre_step_data_hash, selector)
            if cached_state is not None:
                from nirs4all.pipeline.execution.preprocessing import observe_feature_step
                observe_feature_step(step, dataset, context, runtime_context)
                # Cache hit: restore and skip execution (CoW — near-free)
                step_cache.restore(cached_state, dataset)
                if cached_state.processing_names:
                    context = context.with_processing(cached_state.processing_names)
                logger.debug(
                    f"Step {self.step_number}: cache hit "
                    f"(step={step_hash[:8]}, data={pre_step_data_hash[:8]})"
                )
                # Record output shapes after restore
                if runtime_context:
                    self._record_dataset_shapes(dataset, context, runtime_context, is_input=False)
                    is_model = operator_type in ("model", "meta_model")
                    runtime_context.record_step_end(is_model=is_model)
                return context

        try:
            # Execute step via step runner
            step_result = self.step_runner.execute(
                step=step,
                dataset=dataset,
                context=context,
                runtime_context=runtime_context,
                loaded_binaries=loaded_binaries,
                prediction_store=prediction_store
            )

            logger.debug(f"Step {self.step_number} completed with {len(step_result.artifacts)} artifacts")
            if self.verbose > 1:
                logger.debug(str(dataset))

            output_dataset = self._peek_dataset_override(step_result.updated_context) or dataset

            # Per-step memory logging (Phase 1.5)
            self._log_step_memory(output_dataset, operator_class, runtime_context)

            # Record output shapes after execution
            if runtime_context:
                self._record_dataset_shapes(output_dataset, step_result.updated_context, runtime_context, is_input=False)

            # Process artifacts (persist via store if needed)
            processed_artifacts = self._process_step_artifacts(
                step_result.artifacts,
                runtime_context=runtime_context,
                context=step_result.updated_context,
            )
            if all_artifacts is not None:
                all_artifacts.extend(processed_artifacts)

            # Save step outputs to disk and log to store
            store = runtime_context.store if runtime_context else self.store
            pipeline_id = runtime_context.pipeline_id if runtime_context else None
            if store and pipeline_id and self.save_charts:
                for output in step_result.outputs:
                    if isinstance(output, tuple) and len(output) >= 3:
                        data, name, type_hint = output
                        # Write output file to workspace/outputs/
                        outputs_dir = store.workspace_path / "outputs"
                        outputs_dir.mkdir(parents=True, exist_ok=True)
                        filename = f"{name}.{type_hint}"
                        output_path = outputs_dir / filename
                        if isinstance(data, bytes):
                            output_path.write_bytes(data)
                        elif isinstance(data, str):
                            output_path.write_text(data)
                        store.log_step(
                            pipeline_id=pipeline_id,
                            step_idx=self.step_number,
                            operator_class=operator_class,
                            event="output",
                            message=f"Output: {filename}",
                            details={"name": name, "type": type_hint, "path": str(output_path)},
                        )

            # Update context
            context = step_result.updated_context

            # --- Step cache: store after execution ---
            if step_cacheable and pre_step_data_hash is not None and step_cache is not None:
                step_cache.put(step_hash, pre_step_data_hash, dataset, selector)

            # Sync operation_count back from runtime_context
            if runtime_context:
                self.operation_count = runtime_context.operation_count

            # Record step end in execution trace
            if runtime_context:
                # Determine if this is a model step (check for model operator type)
                is_model = operator_type in ("model", "meta_model")
                runtime_context.record_step_end(is_model=is_model)

        except Exception as e:
            # Record step end even on failure
            if runtime_context:
                runtime_context.record_step_end(skip_trace=True)
            from nirs4all.analysis.results import TransferSelectionError

            TransferSelectionError.reraise_if_present(e)
            if self.continue_on_error:
                logger.warning(f"Step {self.step_number} failed but continuing: {str(e)}")
            else:
                raise RuntimeError(f"Pipeline step {self.step_number} failed: {str(e)}") from e

        return context

    def _process_step_artifacts(
        self,
        artifacts: list[Any],
        runtime_context: Any = None,
        branch_id: int | None = None,
        branch_name: str | None = None,
        context: ExecutionContext | None = None,
        replay: Any = None,
    ) -> list[Any]:
        """Process and persist step artifacts via WorkspaceStore.

        Args:
            artifacts: Raw artifacts from step execution
            runtime_context: Runtime context with store reference
            branch_id: Optional branch ID for artifact naming
            branch_name: Optional branch name for metadata

        Returns:
            List of processed artifact metadata
        """
        from nirs4all.pipeline.execution.result import ArtifactMeta
        from nirs4all.pipeline.storage.artifacts.types import ArtifactRecord

        store = runtime_context.store if runtime_context else self.store

        processed_artifacts: list[Any] = []
        if replay is not None:
            replay.artifacts[self.step_number] = [(a[1], a[0]) for a in artifacts if isinstance(a, tuple) and len(a) >= 3]
        for artifact in artifacts:
            if isinstance(artifact, ArtifactRecord):
                # v2 system: ArtifactRecord from registry.register()
                # Convert to dict for manifest storage
                processed_artifacts.append(artifact.to_dict())
            elif isinstance(artifact, (ArtifactMeta, dict)):
                # Legacy: already persisted
                meta = artifact
                # Add branch metadata if applicable
                if branch_id is not None and isinstance(meta, dict):
                    meta = dict(meta)  # Copy to avoid mutation
                    meta["branch_id"] = branch_id
                    meta["branch_name"] = branch_name
                processed_artifacts.append(meta)
            elif isinstance(artifact, tuple) and len(artifact) >= 2:
                # New: (obj, name, format_hint)
                obj, name = artifact[0], artifact[1]
                format_hint = artifact[2] if len(artifact) > 2 else None

                registry = getattr(runtime_context, "artifact_registry", None) if runtime_context else self.artifact_registry
                if registry is not None and self.save_artifacts and runtime_context is not None:
                    from nirs4all.controllers.transforms.transformer import TransformerMixinController
                    record = TransformerMixinController()._persist_transformer(
                        runtime_context=runtime_context,
                        transformer=_StepArtifactValue(name, obj, replay),
                        name=name,
                        context=context or ExecutionContext(),
                        processing_index=runtime_context.next_processing_index(),
                        format_hint="joblib",
                    )
                    processed_artifacts.append(record.to_dict())
                    continue

                # Preserve the store-only path for executors without a registry.
                if branch_id is not None:
                    name = f"{name}_b{branch_id}"

                if store and self.save_artifacts:
                    # Persist via WorkspaceStore
                    artifact_id = store.save_artifact(
                        obj=obj,
                        operator_class=name,
                        artifact_type="step_artifact",
                        format=format_hint or "joblib",
                    )
                    meta = {
                        "artifact_id": artifact_id,
                        "name": name,
                        "step_number": self.step_number,
                        "branch_id": branch_id,
                        "branch_name": branch_name,
                    }
                    processed_artifacts.append(meta)

        return processed_artifacts

    def _extract_step_info(self, step: Any) -> tuple:
        """Extract operator information from a step for trace recording.

        Args:
            step: Pipeline step configuration

        Returns:
            Tuple of (operator_type, operator_class, operator_config)
        """
        operator_type = ""
        operator_class = ""
        operator_config = {}

        if isinstance(step, dict):
            # Common step keys for operator type detection
            type_keywords = {
                "model": "model",
                "meta_model": "meta_model",
                "transform": "transform",
                "y_processing": "y_processing",
                "feature_augmentation": "feature_augmentation",
                "concat_transform": "concat_transform",
                "sample_partitioner": "sample_partitioner",
                "sample_augmentation": "sample_augmentation",
                "resampler": "resampler",
                "feature_selection": "feature_selection",
                "outlier_excluder": "outlier_excluder",
                "sample_filter": "sample_filter",
                "splitter": "splitter",
                "branch": "branch",
                "merge": "merge",
                "source_branch": "source_branch",
                "merge_sources": "merge_sources",
                "preprocessing": "preprocessing",
            }

            for key, op_type in type_keywords.items():
                if key in step:
                    operator_type = op_type
                    operator_value = step[key]

                    # Extract meaningful class name(s) from the operator value
                    operator_class = self._extract_operator_class_name(operator_value, key)

                    # Store sanitized config (avoid storing large objects)
                    try:
                        import json
                        json.dumps(step, default=str)  # Test if serializable
                        operator_config = step
                    except (TypeError, ValueError):
                        operator_config = {"_type": str(type(step))}
                    break
            else:
                # Check for serialized class format: {'class': 'module.ClassName', 'params': {...}}
                if 'class' in step:
                    class_path = step['class']
                    if isinstance(class_path, str) and '.' in class_path:
                        operator_class = class_path.split('.')[-1]
                        # Infer type from module path
                        class_path_lower = class_path.lower()
                        if 'model_selection' in class_path_lower or 'fold' in operator_class.lower() or 'split' in operator_class.lower():
                            operator_type = "splitter"
                        elif 'cross_decomposition' in class_path_lower or 'linear_model' in class_path_lower or 'ensemble' in class_path_lower:
                            operator_type = "model"
                        elif 'preprocessing' in class_path_lower or 'scaler' in operator_class.lower():
                            operator_type = "transform"
                        elif 'feature_selection' in class_path_lower:
                            operator_type = "feature_selection"
                        else:
                            operator_type = "operator"
                        operator_config = step
                    else:
                        operator_type = "config"
                        operator_class = str(class_path) if class_path else "config"
                else:
                    # Dict without recognized keyword - just record type as dict
                    operator_type = "config"
                    operator_class = str(type(step).__name__)
        elif hasattr(step, '__class__') and not isinstance(step, (str, int, float, bool, type(None))):
            # Raw class instance (e.g., sklearn transformer, cross-validator)
            class_name = step.__class__.__name__
            operator_class = class_name

            # Infer operator type from module or class patterns
            module = step.__class__.__module__
            if 'cross_decomposition' in module or 'linear_model' in module or 'ensemble' in module:
                operator_type = "model"
            elif 'model_selection' in module or 'Fold' in class_name or 'Split' in class_name:
                operator_type = "splitter"
            elif 'preprocessing' in module or 'Scaler' in class_name:
                operator_type = "transform"
            elif 'feature_selection' in module:
                operator_type = "feature_selection"
            else:
                operator_type = "operator"
        elif isinstance(step, str):
            # String step - could be a serialized class path like 'sklearn.preprocessing._data.MinMaxScaler'
            # or a command like 'chart_2d'
            if '.' in step:
                # Likely a fully qualified class path
                operator_class = step.split('.')[-1]  # Extract just the class name

                # Infer operator type from the module path
                step_lower = step.lower()
                if 'cross_decomposition' in step_lower or 'linear_model' in step_lower or 'ensemble' in step_lower:
                    operator_type = "model"
                elif 'model_selection' in step_lower or 'fold' in operator_class.lower() or 'split' in operator_class.lower():
                    operator_type = "splitter"
                elif 'preprocessing' in step_lower or 'scaler' in operator_class.lower():
                    operator_type = "transform"
                elif 'feature_selection' in step_lower:
                    operator_type = "feature_selection"
                elif 'nirs4all.operators.transforms' in step:
                    operator_type = "transform"
                else:
                    operator_type = "operator"
            else:
                # Simple command name (e.g., 'chart_2d')
                operator_type = "command"
                operator_class = step

        return operator_type, operator_class, operator_config

    def _extract_operator_class_name(self, value: Any, keyword: str = "") -> str:
        """Extract a meaningful class name from an operator value.

        Handles various cases:
        - Direct class instances (e.g., MinMaxScaler())
        - Class references (e.g., MinMaxScaler)
        - Lists of operators (e.g., [SNV(), FirstDerivative()])
        - Dicts with operator configuration
        - Strings (e.g., class paths)

        Args:
            value: The operator value to extract name from
            keyword: The keyword context (e.g., 'model', 'feature_augmentation')

        Returns:
            Human-readable operator class name
        """
        # Handle None
        if value is None:
            return "None"

        # Handle string values
        if isinstance(value, str):
            # For strings like 'sklearn.preprocessing.MinMaxScaler', extract last part
            return value.split('.')[-1] if '.' in value else value

        # Handle class references (not instances)
        if isinstance(value, type):
            return value.__name__

        # Handle lists of operators
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return "[]"
            # Extract names from first few items
            names = []
            for item in value[:3]:  # Limit to first 3 for readability
                name = self._extract_operator_class_name(item, keyword)
                if name and name not in ('dict', 'list', 'tuple'):
                    names.append(name)
            if names:
                result = ", ".join(names)
                if len(value) > 3:
                    result += f" (+{len(value) - 3})"
                return result
            return f"[{len(value)} items]"

        # Handle dicts with class specification
        if isinstance(value, dict):
            # Check for common class keys
            for class_key in ('class', 'function', 'type', 'model', 'operator'):
                if class_key in value:
                    class_val = value[class_key]
                    if isinstance(class_val, str):
                        return class_val.split('.')[-1] if '.' in class_val else class_val
                    elif hasattr(class_val, '__name__'):
                        return str(class_val.__name__)
                    elif hasattr(class_val, '__class__'):
                        return str(class_val.__class__.__name__)

            # For sample_augmentation dicts, show transformer count
            if 'transformers' in value:
                transformers = value['transformers']
                count = value.get('count', 1)
                if isinstance(transformers, (list, tuple)):
                    names = [self._extract_operator_class_name(t) for t in transformers[:2]]
                    names = [n for n in names if n not in ('dict', 'list')]
                    if names:
                        return f"{', '.join(names)} x{count}"
                return f"[{len(transformers)} aug] x{count}"

            # For concat_transform with operations
            if 'operations' in value:
                ops = value['operations']
                return self._extract_operator_class_name(ops, keyword)

            return "config"

        # Handle class instances with __class__ attribute
        if hasattr(value, '__class__'):
            class_name: str = value.__class__.__name__
            # Skip generic Python types
            if class_name not in ('dict', 'list', 'tuple', 'set', 'str', 'int', 'float', 'bool', 'NoneType'):
                return class_name

        return str(type(value).__name__)

    def _record_dataset_shapes(
        self,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,
        is_input: bool = True
    ) -> None:
        """Record dataset shapes to the execution trace.

        Captures both 2D layout shape and 3D per-source feature shapes.

        Args:
            dataset: The dataset to measure
            context: Execution context with selector
            runtime_context: Runtime context with trace recorder
            is_input: True to record input shapes, False for output shapes
        """
        if self.verbose < 2:
            return

        if runtime_context is None or getattr(runtime_context, "trace_recorder", None) is None:
            return

        try:
            cache_key = self._shape_cache_key(dataset, context)
            cached_shapes = self._shape_metadata_cache.get(cache_key)

            if cached_shapes is None:
                # Get 2D layout shape (samples x features)
                X_2d = dataset.x(context.selector, layout="2d", include_excluded=False)
                if isinstance(X_2d, list):
                    # Multi-source with concat
                    layout_shape = (X_2d[0].shape[0], sum(x.shape[1] for x in X_2d))
                else:
                    layout_shape = X_2d.shape

                # Get 3D per-source shapes (samples x processings x features)
                X_3d = dataset.x(
                    context.selector,
                    layout="3d",
                    concat_source=False,
                    include_excluded=False,
                )
                if not isinstance(X_3d, list):
                    X_3d = [X_3d]

                features_shapes = [x.shape for x in X_3d]
                self._shape_metadata_cache[cache_key] = (layout_shape, features_shapes)
            else:
                layout_shape, features_shapes = cached_shapes

            # Record to trace
            if is_input:
                runtime_context.record_input_shapes(
                    input_shape=layout_shape,
                    features_shape=features_shapes
                )
            else:
                runtime_context.record_output_shapes(
                    output_shape=layout_shape,
                    features_shape=features_shapes
                )

        except Exception:
            # Shape recording is non-critical, don't fail the step
            pass

    def _shape_cache_key(
        self,
        dataset: SpectroDataset,
        context: ExecutionContext,
    ) -> tuple[Any, ...]:
        """Build a cache key for repeated shape tracing lookups."""
        selector = getattr(context, "selector", None)

        if selector is None:
            selector_key: tuple[Any, ...] = ("none",)
        else:
            if isinstance(selector, dict):
                partition = selector.get("partition")
                fold_id = selector.get("fold_id")
                include_augmented = bool(selector.get("include_augmented", False))
            else:
                partition = getattr(selector, "partition", None)
                fold_id = getattr(selector, "fold_id", None)
                include_augmented = bool(getattr(selector, "include_augmented", False))

            processing = getattr(selector, "processing", None)
            if processing is None and isinstance(selector, dict):
                processing = selector.get("processing")
            processing_key = tuple(tuple(chain) for chain in (processing or []))

            branch_path = getattr(selector, "branch_path", None)
            if branch_path is None and isinstance(selector, dict):
                branch_path = selector.get("branch_path")
            branch_key = tuple(branch_path or [])

            tag_filters = getattr(selector, "tag_filters", None)
            if tag_filters is None and isinstance(selector, dict):
                tag_filters = selector.get("tag_filters")
            tags_key = tuple(sorted((str(k), str(v)) for k, v in tag_filters.items())) if isinstance(tag_filters, dict) else str(tag_filters)

            selector_key = (
                str(partition),
                processing_key,
                str(fold_id),
                include_augmented,
                branch_key,
                tags_key,
            )

        source_shapes = []
        features = getattr(dataset, "_features", None)
        sources = getattr(features, "sources", []) if features is not None else []
        for source in sources:
            source_shapes.append(
                (
                    int(getattr(source, "num_processings", 0) or 0),
                    int(getattr(source, "num_features", 0) or 0),
                )
            )

        dataset_key = (
            int(getattr(dataset, "num_samples", 0) or 0),
            tuple(source_shapes),
        )

        return dataset_key + selector_key

    def _log_step_memory(self, dataset: SpectroDataset, operator_class: str, runtime_context: Any = None) -> None:
        """Log per-step memory stats and warn on high RSS.

        At verbose >= 2, logs dataset shape, steady-state nbytes, and process RSS.
        Always emits a warning when RSS exceeds the configured threshold.

        Args:
            dataset: Current dataset to measure.
            operator_class: Name of the step operator (for log messages).
            runtime_context: Optional RuntimeContext carrying CacheConfig.
        """
        from nirs4all.utils.memory import estimate_dataset_bytes, format_bytes, get_process_rss_mb

        cache_config = getattr(runtime_context, 'cache_config', None) if runtime_context else None
        if cache_config and not cache_config.log_step_memory:
            return

        rss_mb = get_process_rss_mb()

        if self.verbose >= 2:
            steady_bytes = estimate_dataset_bytes(dataset)
            n_samples = dataset.num_samples
            n_proc = dataset._features.num_processings
            n_feat = dataset._features.num_features
            logger.info(
                f"[Step {self.step_number}] {operator_class} | "
                f"shape: {n_samples}x{n_proc}x{n_feat} | "
                f"steady: {format_bytes(steady_bytes)} | RSS: {rss_mb:.1f} MB"
            )

        threshold_mb = cache_config.memory_warning_threshold_mb if cache_config else _DEFAULT_MEMORY_WARNING_THRESHOLD_MB
        if rss_mb > threshold_mb:
            logger.warning(
                f"Process RSS at {rss_mb / 1024:.1f} GB "
                f"(threshold: {threshold_mb / 1024:.1f} GB) "
                f"after step {operator_class}"
            )

    def _is_step_cacheable(self, step: Any) -> bool:
        """Check if a step supports step-level caching.

        Parses the step and routes to the controller to check
        ``supports_step_cache()``.

        For subpipelines (nested lists), cacheability is determined
        recursively: a subpipeline is cacheable only if every effective
        substep (non-skip step) is cacheable.
        """
        try:
            from nirs4all.pipeline.steps.parser import StepType
            parsed = self.step_runner.parser.parse(step)
            if parsed.metadata.get("skip", False):
                return False
            if parsed.step_type == StepType.SUBPIPELINE:
                substeps = parsed.metadata.get("steps", [])
                if not isinstance(substeps, list) or not substeps:
                    return False

                has_effective_substep = False
                for substep in substeps:
                    sub_parsed = self.step_runner.parser.parse(substep)
                    if sub_parsed.metadata.get("skip", False):
                        continue
                    has_effective_substep = True
                    if not self._is_step_cacheable(substep):
                        return False
                return has_effective_substep
            controller = self.step_runner.router.route(parsed, step)
            return bool(controller.supports_step_cache())
        except Exception:
            return False

    def _step_cache_key_hash(self, step: Any) -> str:
        """Compute a hash of the step configuration for cache keying."""
        step_json = json.dumps(step, sort_keys=True, default=str).encode()
        return hashlib.md5(step_json).hexdigest()[:16]

    def _step_cache_data_hash(self, dataset: SpectroDataset) -> str:
        """Compute a cache input hash that includes features and index state.

        Feature bytes alone are not sufficient for safe reuse: preprocessing
        fit subsets can change when index state changes (e.g. excluded samples,
        partition/group/branch assignments, tag columns) even if feature arrays
        are unchanged.

        Returns:
            Stable hash string used as the StepCache data-hash component.
        """
        feature_hash = dataset.content_hash()
        index_hash = self._index_state_hash(dataset)
        return f"{feature_hash}:{index_hash}"

    @staticmethod
    def _index_state_hash(dataset: SpectroDataset) -> str:
        """Hash the dataset index table to detect selection-state mutations."""
        try:
            index_df = dataset._indexer.df
            columns = sorted(index_df.columns)
            if not columns:
                return "no-index-cols"

            # The single seed is supported by both Polars 1 and Polars 2.
            row_hashes = index_df.select(columns).hash_rows(seed=0)
            arr = row_hashes.to_numpy()

            hasher = hashlib.sha256()
            hasher.update(str(arr.shape[0]).encode())
            hasher.update(arr.tobytes())
            return hasher.hexdigest()[:16]
        except Exception as exc:
            raise RuntimeError(
                "Cannot safely cache preprocessing: dataset index could not be hashed"
            ) from exc

    def _compute_pipeline_hash(self, steps: list[Any]) -> str:
        """Compute MD5 hash of pipeline configuration.

        Args:
            steps: Pipeline steps

        Returns:
            6-character hash string
        """
        pipeline_json = json.dumps(steps, sort_keys=True, default=str).encode('utf-8')
        return hashlib.md5(pipeline_json).hexdigest()[:6]

    def next_op(self) -> int:
        """Get the next operation ID (for compatibility)."""
        self.operation_count += 1
        return self.operation_count

    def execute_minimal(
        self,
        steps: list[Any],
        minimal_pipeline: Any,  # MinimalPipeline
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,  # RuntimeContext
        prediction_store: Predictions | None = None
    ) -> None:
        """Execute minimal pipeline for prediction.

        This method executes only the steps from a MinimalPipeline, which
        represents the subset of the full pipeline needed to replay a prediction.
        It's the key optimization of Phase 5: instead of replaying the entire
        original pipeline, we only run the required steps.

        The method:
        1. Uses the minimal pipeline's step list (not full pipeline)
        2. Injects artifacts via the artifact_provider in runtime_context
        3. Runs controllers in predict mode
        4. Skips steps not in the minimal pipeline

        Args:
            steps: List of step configs (from minimal_pipeline.steps[i].step_config)
            minimal_pipeline: MinimalPipeline with artifact mappings
            dataset: Dataset to process
            context: Execution context
            runtime_context: Runtime context with artifact_provider
            prediction_store: Optional prediction store

        Note:
            The artifact_provider in runtime_context should be a MinimalArtifactProvider
            that provides artifacts by step index from the MinimalPipeline.
        """
        logger.info(f"Executing minimal pipeline: {len(steps)} steps")
        self._set_cv_replay_bounds(context, runtime_context, [s.step_index for s in minimal_pipeline.steps])
        if runtime_context is not None and runtime_context.artifact_provider is not None:
            provider = runtime_context.artifact_provider
            if not isinstance(provider, _StepArtifactNames):
                runtime_context.artifact_provider = _StepArtifactNames(provider)


        # Reset state
        self.step_number = 0
        self.substep_number = -1
        self.operation_count = 0

        if prediction_store is None:
            prediction_store = Predictions()

        # Get target branch_path from the model step
        # All steps need to use this branch for filtering artifacts
        target_branch_path = None
        if minimal_pipeline and hasattr(minimal_pipeline, 'model_step_index'):
            model_idx = minimal_pipeline.model_step_index
            if model_idx and hasattr(minimal_pipeline, 'get_step'):
                model_step = minimal_pipeline.get_step(model_idx)
                if model_step and model_step.branch_path:
                    target_branch_path = model_step.branch_path

        # Track previous step_index to avoid resetting counters for substeps with same step_index
        prev_step_idx = None

        # Execute each step using original step indices from MinimalPipeline
        # This ensures step_number matches training-time indices for artifact lookups
        for list_idx, step in enumerate(steps):
            # Get original step index from minimal pipeline
            step_idx = minimal_pipeline.steps[list_idx].step_index if hasattr(minimal_pipeline, 'steps') and list_idx < len(minimal_pipeline.steps) else list_idx + 1  # Fallback to 1-based enumeration

            if step is None:
                logger.debug(f"Step {step_idx}: skipped (no config)")
                continue

            self.step_number = step_idx
            self.substep_number = 0
            self.operation_count = 0

            # Sync to runtime_context
            if runtime_context:
                runtime_context.step_number = self.step_number
                runtime_context.substep_number = self.substep_number
                runtime_context.operation_count = self.operation_count
                # Only reset counters when step_index changes (not for substeps with same step_index)
                if step_idx != prev_step_idx:
                    runtime_context.reset_processing_counter()

            prev_step_idx = step_idx

            # Update context with step number
            context = context.with_step_number(self.step_number)

            # For branch steps, don't pre-filter artifacts by branch_path
            # The branch controller needs all artifacts, and internal transformers
            # will filter by their branch context when looking up artifacts
            is_branch_step = isinstance(step, dict) and "branch" in step
            is_merge_step = isinstance(step, dict) and "merge" in step
            branch_path = None if is_branch_step else target_branch_path

            # Get substep_index from minimal pipeline step for artifact filtering
            substep_index = None
            if hasattr(minimal_pipeline, 'steps') and list_idx < len(minimal_pipeline.steps):
                substep_index = minimal_pipeline.steps[list_idx].substep_index

            # Get binaries from artifact_provider instead of artifact_loader
            loaded_binaries = None
            if runtime_context and runtime_context.artifact_provider:
                # Use artifact_provider for minimal pipeline prediction
                # Pass branch_path to filter artifacts for multi-branch pipelines
                # (except for branch steps which need all artifacts)
                # Pass substep_index to filter artifacts for branch substeps
                artifacts = runtime_context.artifact_provider.get_artifacts_for_step(
                    step_idx, branch_path=branch_path, substep_index=substep_index
                )
                if artifacts:
                    loaded_binaries = artifacts  # Already in (name, obj) format
                    logger.debug(f"Loaded {len(artifacts)} artifact(s) for step {step_idx} (substep={substep_index})")
            elif self.mode in ("predict", "explain") and self.artifact_loader:
                # Fallback to artifact_loader
                loaded_binaries = self.artifact_loader.get_step_binaries(self.step_number)

            # Check for branch contexts (already computed is_branch_step above)
            branch_contexts = context.custom.get("branch_contexts", [])

            # Execute on branches for post-branch steps, but not for:
            # - branch steps (they create branches)
            # - merge steps (they consume branches and exit branch mode)
            if branch_contexts and not is_branch_step and not is_merge_step:
                # Execute on each branch
                context = self._execute_step_on_branches(
                    step=step,
                    dataset=dataset,
                    context=context,
                    runtime_context=runtime_context,
                    loaded_binaries=loaded_binaries,
                    prediction_store=prediction_store,
                    all_artifacts=[]
                )
                context, dataset = self._consume_dataset_override(context, dataset)
            else:
                # Single context execution
                context = self._execute_single_step(
                    step=step,
                    dataset=dataset,
                    context=context,
                    runtime_context=runtime_context,
                    loaded_binaries=loaded_binaries,
                    prediction_store=prediction_store,
                    all_artifacts=[]
                )
                context, dataset = self._consume_dataset_override(context, dataset)

        logger.success(f"Minimal pipeline completed: {prediction_store.num_predictions} predictions")
