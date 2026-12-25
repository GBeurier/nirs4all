"""Run a nirs4all pipeline on the **dag-ml** engine and return a ``RunResult`` (ADR-17 backend).

This is the operational seam for ``engine="dag-ml"``: it assembles the executable compat DSL,
drives ``dag-ml-cli`` through the nirs4all process adapter, and maps dag-ml's **native**
``bundle.scores`` — per-fold validation RMSE/R², the cross-fold OOF average (``cv_best_score``)
and the final-test score (``best_rmse``), all computed in Rust — into an in-memory
:class:`~nirs4all.data.predictions.Predictions`, wrapped in a :class:`~nirs4all.api.result.RunResult`.

The public API persists a workspace projection of the executed results. Supports the
vertical-slice shape (feature transforms + one model + an OOF/KFold-style splitter). Non-partition
CV (e.g. ``ShuffleSplit``) is not yet supported by the dag-ml ``FoldSet`` (see migration notes).

The implementation is split across cohesive sibling modules — this module owns the entry point
(:func:`run_via_dagml`) and the path dispatch (:func:`_dispatch_run`); the detectors, dataset
materialization, exclude/tag resolution, fold construction, score mapping, and the per-shape
``_run_*`` paths live in :mod:`.detect`, :mod:`.dataset`, :mod:`.exclude`, :mod:`.folds`,
:mod:`.result`, and :mod:`.run_paths` respectively. The names re-exported below keep the historical
``nirs4all.pipeline.dagml.run_backend`` import surface stable.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import os
import shutil
import sys
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import yaml

from nirs4all.api.result import RunResult
from nirs4all.core.metrics import is_higher_better
from nirs4all.data.predictions import Predictions

from .dataset import _DATASET_TRANSPORT_PREPARED, _dataset_inputs, _materialize_dataset, _reloadable_path
from .detect import (
    _detect_all_branches_metamodel,
    _detect_by_source_auto_models,
    _detect_by_source_branch,
    _detect_by_source_distinct_preproc_concat,
    _detect_by_source_stacking_branch,
    _detect_checkpoint_before_duplication_branch,
    _detect_checkpoint_inside_duplication_feature_merge,
    _detect_duplication_branch,
    _detect_feature_merge_choices,
    _detect_feature_merge_step,
    _detect_named_metamodel_feature_stack,
    _detect_named_multi_level_metamodel,
    _detect_proba_mean_stacking_branch,
    _detect_rep_fusion,
    _detect_rep_to_sources_by_source,
    _detect_separation_branch,
    _detect_separation_preproc_concat,
    _detect_sequential_metamodel,
    _detect_source_concat_merge,
    _detect_stacking_branch,
    _fusion_merge_aggregate,
    _generation_kind,
    _has_step,
    _is_augmentation_step,
    _is_constrained_operator_generator,
    _is_duplication_branch_step,
    _is_flat_single_operator_generator,
    _is_stacking_merge_step,
    _is_unconstrained_operator_generator,
    _merged_feature_branches,
    _reads_test_rows,
    model_step_name,
    steps_with_fit_inputs,
    with_prepared_rows,
)
from .envelope import resolve_source_names
from .errors import BRANCH_FORMS, ONE_RECIPE_EACH, DagMlUnavailable, DagMlUnsupported, _OperatorLoweringUnsupported
from .exclude import _excluded_from_pool, _resolve_exclude, _resolve_tags
from .finetune_lowering import (
    PUBLIC_DAGML_SELECTION_METRICS,
    _is_supported_native_refit_params_noop,
    lower_deterministic_finetune_params_to_generators,
    reject_native_training_param_overrides,
)
from .folds import (
    FoldDraws,
    _build_folds,
    _has_repeated_samples,
    _is_repetition_dataset,
    _repetition_groups_for_pool,
    check_repetition_columns,
    lower_fold_file_holdout,
    use_attached_folds,
    use_declared_groups,
    validate_repetition_holdout,
    validation_holdout_conflict,
    warn_about_inner_folds,
    warn_about_split_options,
)
from .methods_lane import NATIVE_METHODS_LANE, lane_record, merge_lane_records, record_execution_lane, result_lane_record
from .methods_operands import USED_METHODS_STEP, bind_reference_source
from .native_results import native_results_enabled, write_native_results
from .operator_failure import report_failed_variants
from .result import _project_operator_sweep, _variant_cv_score
from .run_paths import (
    _FUSION_MERGE_NODE_ID,
    _augmentation_is_leakage_free,
    _branch_merge_transformer_step,
    _canonical_source_branch,
    _operator_is_stateless,
    _reshape_for_rep_fusion,
    _run_augmentation,
    _run_augmentation_full_train,
    _run_by_source_auto_models,
    _run_by_source_branch,
    _run_by_source_stacking_branch,
    _run_checkpoint_before_duplication_branch,
    _run_checkpoint_inside_duplication_feature_merge,
    _run_concrete,
    _run_duplication_branch,
    _run_native_generation,
    _run_native_operator_generation,
    _run_operator_variants,
    _run_rep_fusion,
    _run_rep_to_sources_by_source,
    _run_repetition,
    _run_separation_branch,
    _run_separation_preproc_concat,
    _run_source_concat_merge,
    _run_stacking_branch,
)
from .steps import _expand_operator_generators, _is_split_step, _restore_networks

if TYPE_CHECKING:
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    from .host_workspace import HostPublication
    from .independent_outputs import Output
    from .multimodal_tuning import CompletedMultimodalTuning


def _default_dagml_cli() -> Path:
    """Prefer the current checkout's CLI over older release/RC build artifacts."""
    explicit = os.environ.get("N4A_DAGML_CLI")
    if explicit:
        return Path(explicit).expanduser()

    workspace = Path(__file__).resolve().parents[4]
    candidates = [
        workspace / "dag-ml" / "target" / "debug" / "dag-ml-cli",
        workspace / "dag-ml" / "target" / "release" / "dag-ml-cli",
        workspace / "RC-v1-dagml" / "target" / "debug" / "dag-ml-cli",
        workspace / "RC-v1-dagml" / "target" / "release" / "dag-ml-cli",
    ]
    return next((path for path in candidates if path.exists()), candidates[0])


_DEFAULT_CLI = _default_dagml_cli()

# Names re-exported for the stable ``nirs4all.pipeline.dagml.run_backend`` import surface (the parity
# suite and any caller import these private helpers directly from this module).
__all__ = [
    "DagMlUnavailable",
    "DagMlUnsupported",
    "_FUSION_MERGE_NODE_ID",
    "_augmentation_is_leakage_free",
    "_build_folds",
    "_canonical_source_branch",
    "_detect_all_branches_metamodel",
    "_detect_by_source_branch",
    "_detect_by_source_distinct_preproc_concat",
    "_detect_by_source_stacking_branch",
    "_detect_duplication_branch",
    "_detect_named_metamodel_feature_stack",
    "_detect_proba_mean_stacking_branch",
    "_detect_rep_fusion",
    "_detect_separation_branch",
    "_detect_separation_preproc_concat",
    "_detect_source_concat_merge",
    "_detect_stacking_branch",
    "_excluded_from_pool",
    "_fusion_merge_aggregate",
    "_generation_kind",
    "_is_augmentation_step",
    "_is_flat_single_operator_generator",
    "_is_stacking_merge_step",
    "_is_unconstrained_operator_generator",
    "_operator_is_stateless",
    "_repetition_groups_for_pool",
    "_reshape_for_rep_fusion",
    "_run_separation_preproc_concat",
    "_resolve_exclude",
    "_run_native_operator_generation",
    "_run_by_source_stacking_branch",
    "_run_rep_fusion",
    "_run_source_concat_merge",
    "preflight_dagml_backend",
    "run_via_dagml",
]


def _has_finetune_params(pipeline: list[Any]) -> bool:
    """Whether a model step declares a deterministic or host parameter search."""
    return any(isinstance(step, dict) and "finetune_params" in step for step in pipeline)


def _training_loss_generation_kind(pipeline: list[Any]) -> str:
    """Classify generators while ignoring validated differentiable fit metadata."""

    return _generation_kind(
        [
            {key: value for key, value in step.items() if key != "train_params"}
            if isinstance(step, dict)
            else step
            for step in pipeline
        ]
    )


def _metric_objective(metric: str) -> str:
    """Return the native selection direction implied by a metric name."""

    return "maximize" if is_higher_better(metric) else "minimize"


def _lower_public_finetune_params(pipeline: Any) -> tuple[list[Any], dict[str, str]]:
    """Select and validate the parameter-search profile before DAG routing."""

    steps = list(pipeline)
    if not _has_finetune_params(steps):
        return steps, {}
    from .host_finetune import is_host_finetune, validate_host_finetune

    host_steps = [step for step in steps if isinstance(step, dict) and isinstance(step.get("finetune_params"), dict) and is_host_finetune(step["finetune_params"])]
    if host_steps:
        host_ids = {id(step) for step in host_steps}
        if any(isinstance(step, dict) and "finetune_params" in step and id(step) not in host_ids for step in steps):
            raise NotImplementedError("Mixed deterministic and host optimizer profiles require separate concrete pipelines")
        return [
            {**step, "finetune_params": validate_host_finetune(step["finetune_params"])} if id(step) in host_ids else step
            for step in steps
        ], {}
    try:
        return lower_deterministic_finetune_params_to_generators(
            steps,
            context="public engine='dag-ml'",
            supported_selection_metrics=PUBLIC_DAGML_SELECTION_METRICS,
        )
    except (TypeError, ValueError) as exc:
        raise NotImplementedError(
            f"engine='dag-ml' supports only deterministic finetune_params.model_params grids/ranges natively; adaptive n4m/Optuna finetune_params still require the Python optimizer path. Details: {exc}"
        ) from exc


# Residual options supported by this executor. Unknown options are rejected
# before work; there is no implicit legacy execution.
_HONORED_RUNNER_KWARGS: frozenset[str] = frozenset(
    {"workspace_path", "store_run_id", "should_stop", "cpu_threads", "gpu_devices"}
)
_DISABLED_UI_RUNNER_KWARGS: frozenset[str] = frozenset({"show_progress_bar", "show_spinner"})

_PERSISTENCE_REJECT_MESSAGES: dict[str, str] = {
    "store_run_id": "engine='dag-ml' cannot yet attach execution to an existing store_run_id.",
    "keep_datasets": "engine='dag-ml' does not yet persist dataset snapshots.",
}


def _native_refit_quota(refit: Any) -> int:
    """Resolve the single supported OOF criterion before any training."""
    if refit is True:
        return 1
    if refit is False or refit is None or (isinstance(refit, (dict, list)) and not refit):
        return 0
    criterion = refit[0] if isinstance(refit, list) and len(refit) == 1 else refit
    if isinstance(criterion, dict):
        top_k = criterion.get("top_k", 1)
        defaults = {"ranking": "rmsecv", "metric": "", "selection_level": None, "refit_mode": "refit_one", "reduction_plan": None}
        if (type(top_k) is int and top_k > 0 and criterion.keys() <= defaults.keys() | {"top_k"}
                and all(criterion.get(key, value) == value for key, value in defaults.items())):
            return top_k
    raise DagMlUnsupported(f"engine='dag-ml' cannot honor custom refit selection {refit!r}.")


def _reject_unsupported_run_options(*, refit: Any, project: str | None, session: Any, cache: Any, runner_kwargs: dict[str, Any]) -> int:
    """Validate execution options before any operator or durable write.

    General sessions own DAG results without a PipelineRunner. Workspace and
    project options are handled by the post-execution storage projection.
    Unsupported refit/cache/runner options remain explicit parity gaps, never
    invitations to run a different engine after failure.
    """
    quota = _native_refit_quota(refit)
    if session is not None:
        session._prepare_dagml_run()
    if cache is not None:
        raise DagMlUnsupported("engine='dag-ml' runs no nirs4all StepCache, so it cannot honor a CacheConfig.")
    # Unknown execution options are refused before work, never silently dropped.
    for key, value in runner_kwargs.items():
        if key in _HONORED_RUNNER_KWARGS:
            continue
        if key == "continue_on_error" and value is False:
            continue
        # DAG-ML does not create the legacy progress UI, so an explicit false
        # value is honored.  A true value remains unsupported and must not be
        # silently ignored.
        if key in _DISABLED_UI_RUNNER_KWARGS and value is False:
            continue
        if key in _PERSISTENCE_REJECT_MESSAGES:
            raise DagMlUnsupported(_PERSISTENCE_REJECT_MESSAGES[key])
        if key in {"log_file", "log_format", "json_output", "use_unicode", "use_colors"}:
            call = "log_file=True, log_dir=<folder>" if key == "log_file" else f"{key}=..."
            raise DagMlUnsupported(f"{key!r} is not an option of run(). Call nirs4all.core.logging.configure_logging({call}) before the run.")
        raise DagMlUnsupported(f"engine='dag-ml' does not yet honor the run() option {key!r}.")
    return quota


def preflight_dagml_backend(cli: str, *, generated_views: bool = False) -> None:
    """Require a Python binding for generated views, or either static DAG mechanism.

    Availability failure is reported to the caller before execution. It never
    changes the selected engine or retries with PipelineRunner.
    """
    from .in_process_runner import _dagml_extension_loads, in_process_enabled

    if (in_process_enabled() or generated_views) and _dagml_extension_loads():
        return
    if generated_views:
        raise DagMlUnavailable("generated data views require a working DAG-ML Python binding in the execution environment")
    if Path(cli).exists():
        return
    raise DagMlUnavailable(
        "the dag-ml backend is not available: the in-process extension 'dag_ml._dag_ml' did not load "
        f"and the dag-ml-cli binary was not found at {cli} (build it: cargo build -p dag-ml-cli --release). "
        "Install a working DAG-ML runtime before retrying."
    )


def _normalize_public_pipeline_input(pipeline: Any) -> Any:
    """Load the documented file and mapping forms into their step list."""
    from nirs4all.pipeline import PipelineConfigs
    from nirs4all.pipeline.config.step_options import warn_unused_root_keys, warn_unused_step_keys

    from .steps import settle_steps

    def reject_ambiguous_wrapper(definition: Any) -> None:
        if isinstance(definition, dict) and "steps" in definition and "pipeline" in definition:
            raise ValueError("pipeline mappings must use either 'steps' or 'pipeline', not both")
        if isinstance(definition, dict) and ("steps" in definition or "pipeline" in definition):
            warn_unused_root_keys(definition)

    if isinstance(pipeline, PipelineConfigs):
        warn_unused_step_keys(pipeline.original_template)
        if len(pipeline.steps) == 1:
            return settle_steps(pipeline.steps[0])
        settle_steps(pipeline.original_template)
    if isinstance(pipeline, (Path, str)):
        serialized = str(pipeline)
        steps = PipelineConfigs._load_steps(serialized)
        source = (
            Path(serialized).read_text(encoding="utf-8")
            if serialized.endswith((".json", ".yaml", ".yml"))
            else serialized
        )
        reject_ambiguous_wrapper(yaml.safe_load(source))
        warn_unused_step_keys(steps)
        return settle_steps(steps)
    if isinstance(pipeline, dict) and ("steps" in pipeline or "pipeline" in pipeline):
        reject_ambiguous_wrapper(pipeline)
        pipeline = PipelineConfigs._load_steps(pipeline)
    warn_unused_step_keys(pipeline)
    return settle_steps(pipeline)


def run_via_dagml(
    pipeline: Any,
    dataset: Any,
    *,
    name: str = "",
    random_state: int | None = None,
    refit: bool | dict[str, Any] | list[dict[str, Any]] | None = True,
    project: str | None = None,
    session: Any | None = None,
    cache: Any | None = None,
    runner_kwargs: dict[str, Any] | None = None,
    dagml_cli: str | Path | None = None,
    venv_python: str | None = None,
    workdir: str | Path | None = None,
    save_charts: bool = True,
    plots_visible: bool = False,
    results_path: str | Path | None = None,
    verbose: int = 0,
    save_artifacts: bool | None = None,
    report_naming: str = "nirs",
    resolved_config_name: str | None = None,
    output: Output | None = None,
    _model_step: int | None = None,
    _recipe_part: dict[str, Any] | None = None,
    _several_candidates: bool = False,
    _folds_choose: bool = False,
    _multimodal_tuning: CompletedMultimodalTuning | None = None,
    _random_numbers_continue: bool = False,
    _waiting: list[HostPublication] | None = None,
) -> RunResult:
    """Execute a general pipeline and project its scored results.

    The Rust in-process/CLI runtime is chosen by the execution router. The
    public API supplies save_artifacts=True by default. Core receives the
    experiment, exact predictions and supported fitted model together.
    False omits fitted model persistence; an explicitly requested workspace or
    project still receives metadata/arrays. None is the internal direct-call
    memory-only mode. An explicit results_path
    independently requests the verified native results format.

    project tags the stored run; session retains the scored result and workspace
    without constructing PipelineRunner. verbose configures logging, and
    report_naming selects the existing NIRS/ML metric display labels. Samples
    with a missing selected target are excluded from training and scoring and
    predicted afterwards (see :mod:`.target_missing`). Remaining unsupported
    execution options are rejected before operators execute.
    """
    pipeline = _normalize_public_pipeline_input(pipeline)
    # Validate execution and presentation options before any operator runs.
    if isinstance(verbose, bool) or not isinstance(verbose, int) or verbose not in range(4):
        raise ValueError("verbose must be an integer from 0 through 3")
    if save_artifacts is not None and not isinstance(save_artifacts, bool):
        raise TypeError("save_artifacts must be a bool")
    if report_naming not in {"nirs", "ml", "auto"}:
        raise ValueError("report_naming must be 'nirs', 'ml', or 'auto'")
    effective_runner_kwargs = dict(runner_kwargs or {})
    retain_inputs = effective_runner_kwargs.pop("retain_inputs", False)
    if not isinstance(retain_inputs, bool):
        raise TypeError("retain_inputs must be a bool")
    from .resources import (
        bind_execution_resources,
        normalize_execution_resources,
        reset_execution_resources,
    )

    execution_resources = normalize_execution_resources(
        effective_runner_kwargs.pop("cpu_threads", 1),
        effective_runner_kwargs.pop("gpu_devices", ()),
    )
    should_stop = effective_runner_kwargs.get("should_stop")
    if should_stop is not None and not callable(should_stop):
        raise TypeError("should_stop must be a zero-argument cancellation callback")
    if should_stop is not None and should_stop():
        from .cancellation import DagRunCancelled

        raise DagRunCancelled("DAG run cancelled by caller")
    if session is not None and session.workspace_path is not None:
        effective_runner_kwargs.setdefault("workspace_path", session.workspace_path)
    parent_run_id = effective_runner_kwargs.get("store_run_id")
    if parent_run_id is not None and (not isinstance(parent_run_id, str) or not parent_run_id or not effective_runner_kwargs.get("workspace_path")):
        raise ValueError("store_run_id requires an existing run ID and its explicit workspace_path")
    quota = _reject_unsupported_run_options(refit=refit, project=project, session=session, cache=cache, runner_kwargs=effective_runner_kwargs)
    from nirs4all.core.logging import get_logger
    from nirs4all.core.logging.config import configure_run_logging

    configure_run_logging(verbose)
    logger = get_logger(__name__)
    started_at = datetime.now(UTC)
    logger.info("Training pipeline with engine='dag-ml'")

    from .torch_estimator import prepare_torch_runtime

    # Prepare declared optimizer dependencies before global framework seeding
    # initializes TensorFlow's native runtime, as well as before Rust callbacks.
    prepare_torch_runtime(pipeline)

    # Apply the honored options. random_state seeds the global RNG exactly as legacy run() does, so the
    # dag-ml engine's stochastic paths (augmentation / randomized splitters) and any unseeded stochastic
    # operator (e.g. RandomForestRegressor()) are reproducible too. This seeds the PARENT process, which
    # covers the IN-PROCESS path (Mechanism B fits operators in this process via op_callback). For the
    # SUBPROCESS path (Mechanism A) the adapter re-execs a FRESH python whose global RNG is unseeded, so
    # `random_state` is THREADED down to cli_runner, which puts it in the PER-CALL child env dict only
    # (no os.environ mutation → no leak / concurrency hazard) so the adapter seeds the same way at startup.
    # Without random_state the default seed applies, but random_state stays None: some routes have their own fixed seed.
    if not _random_numbers_continue:
        from nirs4all.pipeline.random_state import seed_run

        seed_run(random_state)

    # Fail before execution if neither DAG mechanism is installed. Ordinary
    # operator errors later propagate untouched; no execution is retried.
    cli = str(dagml_cli or _default_dagml_cli())
    preflight_dagml_backend(cli, generated_views=getattr(dataset, "_generated_view_store", None) is not None)

    from nirs4all.pipeline.config.component_serialization import deserialize_component

    # Public PipelineConfigs/Studio declarations use the library's existing
    # canonical serialization. Resolve operators before splitter/shape checks;
    # a serialized KFold must not accidentally enter the no-splitter route.
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    configurations = pipeline if isinstance(pipeline, PipelineConfigs) else None
    if configurations is not None:
        pipeline = configurations.original_template
    pipeline = deserialize_component(pipeline)
    if isinstance(pipeline, list) and not pipeline:
        raise ValueError("The pipeline is empty. Add at least a model step, for example {\"model\": Ridge()}.")
    from .methods_multimodal import methods_model_in_pipeline

    methods_model = methods_model_in_pipeline(pipeline)
    if retain_inputs and methods_model is not None:
        raise ValueError("retain_inputs requires a Python host workspace run")
    if (methods_model is not None
            and (results_path is not None or session is not None or venv_python is not None)):
        raise ValueError("Methods multimodal uses public result.export('.n4a') in the current native Python runtime; results_path, session and venv_python are unsupported")

    requested_charts = isinstance(pipeline, list) and any(_is_chart_step(step) for step in pipeline)
    generated_view_store = getattr(dataset, "_generated_view_store", None)
    provider_evidence = getattr(dataset, "_data_provider_evidence", None)
    if (isinstance(provider_evidence, dict)
            and provider_evidence.get("recipe", {}).get("params", {}).get("_io_assembly", {}).get("view_generation")
            and generated_view_store is None):
        raise ValueError("generated data provider lost its live view store before training")
    from .target_capture import with_measured_targets

    materialized = _materialize_dataset(dataset)
    pipeline = configuration_source = resolve_source_names(pipeline, materialized)
    if configurations is not None:
        configurations = copy.copy(configurations)
        configurations.steps = [resolve_source_names(steps, materialized) for steps in configurations.steps]
    check_repetition_columns(materialized)
    from nirs4all.data.bands import align_transfer_data, dataset_bands

    if (aligned := align_transfer_data(materialized)) is not materialized:
        dataset = materialized = aligned
    # The run can add or join sources: describe the bands as the user supplied them.
    training_bands = dataset_bands(materialized)
    spectro = with_measured_targets(materialized, pipeline)
    declared_validation = spectro.index_column("sample", {"partition": "val"})
    if declared_validation:
        conflict = validation_holdout_conflict(pipeline, spectro)
        if conflict is None and (generated_view_store is not None or methods_model is not None):
            conflict = DagMlUnsupported("Declared validation requires a fixed observation cohort and training-only preprocessing")
        if conflict is None and _folds_choose:
            conflict = ValueError("another pipeline of this run has a splitter, and errors on different rows cannot be compared")
        tested = bool(spectro.index_column("sample", {"partition": "test"}))
        # ``val_x`` without ``test_x`` measures the model, unless it has to choose between candidates.
        measures = spectro._validation_measures
        if conflict is not None or measures and not (_several_candidates or PipelineConfigs._has_gen_keys(pipeline)):
            if measures:
                spectro._indexer.update_by_filter({"partition": "val"}, {"partition": "test"})
            elif isinstance(dataset, tuple) and not tested:
                assert conflict is not None
                raise conflict
            else:
                reason = "the splitter of the pipeline makes the validation folds" if any(_is_split_step(step) for step in pipeline) else conflict
                warnings.warn(f"The {len(declared_validation)} rows of the declared validation set are not used: {reason}", UserWarning, stacklevel=2)
            declared_validation = []
    pipeline = use_attached_folds(pipeline, spectro)
    if isinstance(pipeline, list):
        pipeline = [use_declared_groups(step, spectro) for step in pipeline]
    workspace_path = None
    native_inventory = None
    # A CV-only campaign publishes its measurements without a fitted
    # terminal. An unsplit pipeline still trains a final model when the
    # caller disables post-CV refitting.
    cv_only = quota == 0 and (bool(declared_validation) or (isinstance(pipeline, list) and any(_is_split_step(step) for step in pipeline)))
    retain_state = bool(save_artifacts) and not (methods_model is None and cv_only)
    if retain_inputs or save_artifacts or project is not None or "workspace_path" in effective_runner_kwargs or (requested_charts and save_charts):
        from nirs4all.workspace import get_active_workspace

        from .native_workspace_projection import RUN_ATTEMPT, prepare_native_workspace

        workspace_path = Path(effective_runner_kwargs.get("workspace_path") or get_active_workspace())
        if methods_model is not None and (project is not None or parent_run_id is not None):
            raise ValueError("A native workspace Methods training package cannot be attached to a Python run group")
        native_inventory = prepare_native_workspace(
            workspace_path, model=methods_model, save_artifacts=retain_state,
            host_refit=venv_python is None,
        )
        if parent_run_id is not None:
            from nirs4all.workspace.store import WorkspaceStore

            with WorkspaceStore.open_readonly(workspace_path) as parent_store:
                native_inventory["parent_reference"] = parent_store.running_group(parent_run_id, expected=native_inventory)
        elif (attempt := RUN_ATTEMPT.get()) is not None:  # The caller of a group closes it.
            attempt.update(path=workspace_path, dataset=spectro.name)

    # Materialize the host dataset from ANY input legacy `run()` accepts (path / config /
    # DatasetConfigs / live SpectroDataset / (X, y) tuple / array) — DatasetConfigs alone silently
    # skips the in-memory ones, so `_materialize_dataset` wraps them with the legacy normalization.
    inputs = None
    if retain_inputs:
        from .workspace_inputs import capture_inputs

        if generated_view_store is not None or any(
            isinstance(step, dict) and {"rep_to_sources", "rep_to_pp"} & set(step) for step in pipeline
        ):
            raise ValueError("retain_inputs does not support generated or reshaped rows")
        inputs = capture_inputs(spectro)
    augmented_rows = _has_step(pipeline, _is_augmentation_step) or spectro.index_column("sample", {}) != spectro.index_column("origin", {})
    if augmented_rows:
        from .identity import mint_identity

        # The new rows change the fingerprint in the generated IDs. The original rows keep the IDs of the dataset.
        spectro._dagml_observed_ids = {row.sample_int: row.observation_id for row in mint_identity(spectro).identities}
    if native_inventory is not None and methods_model is None and generated_view_store is not None:
        raise ValueError("Generated views require a workspace generation manifest and controller")
    from nirs4all.pipeline.dagml_bridge import named_model_input_spec

    from .named_torch import prepare_named_torch_pipeline

    pipeline = prepare_named_torch_pipeline(pipeline, spectro)
    if named_model_input_spec(pipeline) is not None:
        from .resources import current_execution_resources

        if generated_view_store is not None:
            raise ValueError("named Torch currently requires an explicit complete IO cohort; generated-provider training is not yet qualified")
        resources = current_execution_resources()
        if resources.cpu_threads != 1 or resources.gpu_devices:
            raise ValueError("named Torch currently requires serial CPU resources")
        from .in_process_runner import _dagml_extension_loads, in_process_enabled

        if not in_process_enabled() or not _dagml_extension_loads():
            raise NotImplementedError("named Torch requires the in-process DAG-ML binding with attested fixed-cohort views; ordinary CLI execution is unsupported")
    chart_pre_holdout_spectro = None
    if requested_charts and (save_charts or plots_visible):
        from .steps import FoldFileDagMlSplitStep, _split_pipeline

        split_position = next((index for index, step in enumerate(pipeline) if _is_split_step(step)), None)
        if split_position is not None and any(_is_chart_step(step) for step in pipeline[:split_position]):
            _, chart_splitter = _split_pipeline(pipeline)
            if isinstance(chart_splitter, FoldFileDagMlSplitStep):
                chart_pre_holdout_spectro = copy.deepcopy(spectro)
    execution_pipeline, holdout_train_sample_ids = lower_fold_file_holdout(pipeline, spectro)
    if configurations is not None:
        configurations = _rebase_configurations(configurations, configuration_source, execution_pipeline)
    if holdout_train_sample_ids is None:
        chart_pre_holdout_spectro = None
    if holdout_train_sample_ids is not None and resolved_config_name is None:
        resolved_config_name = _derive_config_name(pipeline, name)
    from nirs4all.data.multimodal import explain_words

    from .target_missing import attach_target_missing_predictions, find_target_missing, isolate_target_missing, warn_about_missing_targets

    # Samples whose selected target is missing never train and are never
    # scored: no DAG-ML training or scoring path accepts a missing target.
    # They are held out of train/test while the run executes and are
    # predicted by the refit model afterwards.
    target_missing = find_target_missing(spectro)
    if target_missing is not None and any(isinstance(step, dict) and {"rep_to_sources", "rep_to_pp"} & set(step) for step in execution_pipeline):
        # Repetition reshaping renumbers samples inside the run, so the held-out
        # identities and their replay inputs would no longer match.
        raise NotImplementedError(
            "rep_to_sources/rep_to_pp do not yet support samples with a missing target; "
            "load the dataset with na_policy='remove_sample' for the target, or without a test partition that has no targets"
        )
    if target_missing is not None:
        warn_about_missing_targets(spectro, target_missing)
    prediction_spectro = copy.deepcopy(spectro) if target_missing is not None else None
    if target_missing is not None and holdout_train_sample_ids is not None:
        held_out = set(target_missing.samples)
        holdout_train_sample_ids = [sample for sample in holdout_train_sample_ids if sample not in held_out]
    chart_original_spectro = None
    if requested_charts and (save_charts or plots_visible):
        from .chart_projection import validate_chart_projection

        validate_chart_projection(pipeline, spectro)
        if any(_is_augmentation_step(step) for step in pipeline):
            chart_original_spectro = copy.deepcopy(spectro)
    base_dir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="n4a_dagml_"))
    from .in_process_runner import _dagml_extension_loads, in_process_enabled

    # Native execution receives this working dataset directly. Only subprocess
    # execution needs a second identity-checked reload or a serialized copy.
    transport_prepared = generated_view_store is not None or not in_process_enabled() or not _dagml_extension_loads()
    if generated_view_store is not None:
        # The wrapper retains this cohort, so remove the live callback while
        # serializing the PLAN dataset for the legacy subprocess channel.
        del dataset._generated_view_store
    try:
        if transport_prepared:
            # A path reload would lose the held-out partitions: serialize them.
            with isolate_target_missing(spectro, target_missing):
                # Retention binds the materialized input. A mutable path
                # must not be re-read independently in a worker process.
                source = dataset if target_missing is None and not retain_inputs and spectro is materialized and not spectro._validation_measures else None
                dataset_arg, host_pickle = _dataset_inputs(source, spectro, base_dir / "host")
        else:
            dataset_arg, host_pickle = _reloadable_path(dataset) or str(base_dir / "host" / "host_dataset.pkl"), None
    finally:
        if generated_view_store is not None:
            dataset._generated_view_store = generated_view_store
    if generated_view_store is not None:
        spectro._generated_view_store = generated_view_store
    if chart_original_spectro is not None:
        # Capture each augmentation stage during the real full-train pass. The
        # snapshots stay on the result, never in the adapter's pickled dataset.
        spectro._dagml_capture_aug_charts = True
    if requested_charts:
        # The exclusion resolver owns the actual filter fit. Reuse its decisions
        # for chart snapshots rather than fitting presentation-only copies.
        spectro._dagml_capture_exclusion_charts = True

    # When WE allocated `base_dir` (no caller `workdir`), it holds only run scratch — the host pickle,
    # the per-path shim/JSON artifacts, and dag-ml's bundle.json (read into memory before we return).
    # Nothing in the returned RunResult points into it (scores are parsed in-memory by
    # `_scores_to_run_result`), so it is safe to delete on every dispatch return/raise path. A
    # caller-provided `workdir` is theirs — never delete it.
    from .cancellation import SHOULD_STOP, check_cancellation

    cancellation_token = SHOULD_STOP.set(should_stop)
    resource_token = bind_execution_resources(execution_resources)
    transport_token = _DATASET_TRANSPORT_PREPARED.set(transport_prepared)
    methods_token = USED_METHODS_STEP.set(False)
    resolved_recipes: dict[str, list[Any]] = {}
    generator_choices: dict[str, list[dict[str, Any]]] = {}
    try:
        with isolate_target_missing(spectro, target_missing), explain_words(spectro):
            validate_repetition_holdout(spectro, holdout_train_sample_ids, declared_validation)
            warn_about_split_options(execution_pipeline, spectro, holdout_train_sample_ids)
            warn_about_inner_folds(execution_pipeline, spectro)
            result = _dispatch_run(
                execution_pipeline,
                spectro,
                base_dir,
                dataset_arg,
                host_pickle,
                cli,
                venv_python,
                name,
                random_state,
                save_charts=save_charts,
                plots_visible=plots_visible,
                resolved_config_name=resolved_config_name,
                refit=quota > 0,
                refit_top_k=quota or 1,
                holdout_train_sample_ids=holdout_train_sample_ids,
                declared_validation=bool(declared_validation),
                resolved_recipes=resolved_recipes,
                generator_choices=generator_choices,
                configurations=configurations,
                native_workspace=(workspace_path, native_inventory) if workspace_path is not None and native_inventory is not None and retain_state else None,
            )
        one_candidate = output is None and not _several_candidates and not PipelineConfigs._has_gen_keys(pipeline, skip_branch=False)
        if one_candidate and not _has_step(pipeline, _reads_test_rows):
            for info in [*result.per_dataset.values(), *(row["result_metadata"] for row in result.predictions.iter_entries())]:
                evaluation = info.get("evaluation") or {}
                # A sequence of models is ``ranked=False``: the user can compare its test scores.
                if evaluation.get("test_used_for_validation") and "ranked" not in evaluation:
                    evaluation["test_only_measures"] = True
        if generated_view_store is not None:
            manifest = getattr(spectro, "_dagml_generated_view_manifest", None)
            if not isinstance(manifest, dict):
                raise ValueError("generated DAG-ML run did not return a data-view manifest")
            result._dagml_generated_view_manifest = manifest
            from .multimodal_contracts import generated_prediction_contract

            artifacts = result._dagml_refit_artifacts
            contract = generated_prediction_contract(artifacts[0]["estimator"]) if len(artifacts) == 1 else None
            result._dagml_generated_prediction_contract = contract
            if contract is None:
                # v4 generated results remain predict-unavailable unless an
                # exact fitted model and explicit input contract are captured.
                result._dagml_refit_artifacts = []
            result._dagml_initial_full_refit_package = None
        if holdout_train_sample_ids is not None:
            for metadata in result.per_dataset.values():
                metadata["fold_file_holdout"] = True
        if declared_validation:
            for metadata in result.per_dataset.values():
                metadata["validation_source"] = "declared"
                metadata["refit_scope"] = "holdout_train"
        if refit is False:
            for metadata in result.per_dataset.values():
                metadata["refit_enabled"] = False
        lane = result_lane_record(result)
        if USED_METHODS_STEP.get():
            lane = merge_lane_records([lane, lane_record(NATIVE_METHODS_LANE)])
        record_execution_lane(result, lane)
        from .envelope import target_names
        from .public_batch import DagMLBatchResult

        result._dagml_target_names = target_names(spectro)
        views = [result, *result.runs] if isinstance(result, DagMLBatchResult) else [result]
        for view in views:
            view._dagml_training_bands = training_bands
        for key in ("relation_replay_manifest", "relation_materialization_manifest", "data_provider_evidence"):
            relation = getattr(spectro, "_" + key, None)
            if isinstance(relation, dict):
                for view in views:
                    for metadata in view.per_dataset.values():
                        metadata[key] = copy.deepcopy(relation)
        check_cancellation()
        from .methods_multimodal import MethodsMultimodalRunResult

        methods_multimodal = isinstance(result, MethodsMultimodalRunResult)
        if not methods_multimodal and getattr(spectro, "aggregate", None) and result.predictions.aggregate_column is None:
            from .run_paths import _add_explicit_aggregate_twins, _attach_repetition_prediction_context

            _attach_repetition_prediction_context(result, spectro)
            # As in SDK 1.10.0, a run without folds has no aggregated rows.
            if any(str(row.get("fold_id")) != "final" for row in result.predictions.iter_entries()):
                _add_explicit_aggregate_twins(result, spectro)
        if output is not None:
            output.describe(result)
            pipeline = resolve_source_names(output.steps, materialized)
        if generated_view_store is None and not methods_multimodal:
            _attach_export_spec(result, pipeline, dataset, name, random_state)
        if target_missing is not None:
            attach_target_missing_predictions(result, prediction_spectro, target_missing)
        if not methods_multimodal:
            from .workspace_record import annotate_recipe

            annotate_recipe(result, pipeline, resolved_recipes, _model_step)
        if requested_charts:
            from .chart_projection import chart_name, render_run_charts

            chart_paths: list[str] = []
            try:
                chart_paths = render_run_charts(
                    result, pipeline, spectro, original_spectro=chart_original_spectro,
                    pre_holdout_spectro=chart_pre_holdout_spectro,
                    file_holdout_lowered=holdout_train_sample_ids is not None,
                    workspace_path=workspace_path, save_charts=save_charts,
                    plots_visible=plots_visible, verbose=verbose,
                )
            except Exception as error:  # noqa: BLE001 - a picture must not cost the models that are already trained.
                names = ", ".join(chart_name(step) for step in pipeline if _is_chart_step(step))
                warnings.warn(f"{names} not drawn: {type(error).__name__}: {error}", UserWarning, stacklevel=2)
            for metadata in result.per_dataset.values():
                metadata["chart_reports"] = chart_paths
        if _multimodal_tuning is not None:
            _multimodal_tuning.attach(result)
        failed_variants = report_failed_variants(result, generator_choices, pipeline)
        # A caller-requested standalone result is independent of the project.
        if native_results_enabled(results_path):
            result._dagml_results_dir = write_native_results(result, result._dagml_score_set, results_path)
        if native_inventory is not None and (methods_model is not None or result.num_predictions):
            from .native_workspace_projection import keep_result, publish_native_workspace_result

            assert workspace_path is not None
            with keep_result(workspace_path, result):
                if methods_model is None:
                    from .host_workspace import HostPublication, publish, publish_report
                    from .workspace_record import describe_run

                    header = describe_run(result, pipeline, spectro, name=name, project=project, report_naming=report_naming,
                                          parent_run_id=parent_run_id, random_state=random_state, started_at=started_at, resolved_recipes=resolved_recipes,
                                          generator_choices=generator_choices, failed_variants=failed_variants,
                                          tuning=_multimodal_tuning.tuning if _multimodal_tuning is not None else None)
                    if _recipe_part is not None:
                        header["recipe_part"] = _recipe_part
                    if inputs is not None:
                        from nirs4all.data.multimodal import MultimodalSpectroDataset

                        if isinstance(spectro, MultimodalSpectroDataset):
                            header["dataset"]["input_format"] = "io_multimodal"
                        if augmented_rows:
                            header["dataset"]["augmented_rows"] = True
                    publication = HostPublication(publish if retain_state else publish_report, workspace_path, native_inventory, result, header,
                                                  inputs, contextvars.copy_context())
                    if _waiting is None:
                        publication.store()
                    else:
                        _waiting.append(publication)
                elif isinstance(result, MethodsMultimodalRunResult):
                    publish_native_workspace_result(workspace_path, native_inventory, result)
                else:
                    raise RuntimeError("Expected a complete Methods multimodal result for native workspace publication")
        if session is not None and output is None:
            session._adopt_dagml_result(result, dataset)
        from nirs4all.visualization.naming import get_metric_names

        full_train = any(metadata.get("execution_profile") == "full_train" for metadata in result.per_dataset.values())
        selected = result.best if full_train else result.cv_best
        metric_names = get_metric_names(cast(Any, report_naming), str(selected.get("task_type", "regression")), str(selected.get("metric", "rmse")))
        if full_train:
            logger.info("DAG-ML completed without cross-validation: training_score=%s, %s=%s", selected.get("train_score"), metric_names["test_score"], selected.get("test_score"))
        else:
            logger.info("DAG-ML completed: %s=%s", metric_names["cv_score"], result.cv_best_score)
        return result
    finally:
        USED_METHODS_STEP.reset(methods_token)
        _DATASET_TRANSPORT_PREPARED.reset(transport_token)
        if generated_view_store is not None:
            if getattr(dataset, "_generated_view_store", None) is generated_view_store:
                del dataset._generated_view_store
            if getattr(spectro, "_generated_view_store", None) is generated_view_store:
                del spectro._generated_view_store
        reset_execution_resources(resource_token)
        SHOULD_STOP.reset(cancellation_token)
        if workdir is None:
            shutil.rmtree(base_dir, ignore_errors=True)


def _attach_export_spec(result: RunResult, pipeline: Any, dataset: Any, name: str, random_state: int | None) -> None:
    """Freeze the authoring steps used in the bundle without retaining a second training cohort."""
    import copy

    from nirs4all.pipeline.random_state import run_seed

    result._dagml_export_spec = {"pipeline": copy.deepcopy(pipeline), "name": name, "random_state": run_seed(random_state)}


def _derive_config_name(pipeline: Any, name: str) -> str:
    """Derive a single display label only for a concrete pipeline."""
    try:
        from nirs4all.pipeline.config._generator.keywords import has_nested_generator_keywords
        from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
        from nirs4all.pipeline.dagml.detect import _generation_kind

        # Normalize ANY accepted pipeline form (list / dict-wrapped / path / PipelineConfigs) to its raw
        # step list with the SAME loader PipelineConfigs uses, so the generator detection sees the real
        # steps (a dict wrapper's keys would otherwise hide a sweep, e.g. {"pipeline": [...sweep...]}).
        if isinstance(pipeline, PipelineConfigs):
            return ""  # A pre-built PipelineConfigs carries its own (possibly multi-variant) names; do not relabel.
        steps = PipelineConfigs._load_steps(pipeline)  # noqa: SLF001 - reuse the exact legacy step-loading.
        if _generation_kind(steps) != "none" or has_nested_generator_keywords(steps):
            return ""  # Any generator / sweep path — winner-only projection is not cleanly mappable (#55).

        if name == "":
            label = ""  # PipelineConfigs maps "" → the literal "config" prefix (the unnamed legacy default).
        else:
            # run() builds the per-pipeline label as f"{name}_p{idx}"; a single dag-ml run is always idx 0.
            label = f"{name}_p0"
        configs = PipelineConfigs(steps, name=label)
        if configs.expansion_count != 1:
            return ""  # Defensive: any residual multi-variant expansion stays unlabeled.
        return configs.names[0]
    except Exception:  # noqa: BLE001 - an underivable pipeline drops the label rather than emit a wrong one.
        return ""


def _derive_variant_config_names(pipeline: Any, name: str) -> list[str]:
    """Return labels in the order of the generated steps; a single configuration uses ``config_name``."""
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    configs = pipeline if isinstance(pipeline, PipelineConfigs) else PipelineConfigs(pipeline, name=f"{name}_p0" if name else "")
    return list(configs.names) if configs.expansion_count > 1 else []


def _rebase_configurations(configurations: PipelineConfigs, source: list[Any], current: list[Any]) -> PipelineConfigs:
    """Carry top-level rewrites of the expanded pipeline into its already drawn configurations.

    Expansion keeps one entry per top-level step, so an untouched step keeps each variant's own
    choice at its position. Lowered steps replace or join it, and consumed steps disappear. Nothing
    is drawn again: order, choices and labels stay those of the original expansion.

    Args:
        configurations: The configurations expanded from ``source``.
        source: The step list that was expanded.
        current: The same list after lowering, with untouched steps kept by identity and in order.

    Returns:
        ``configurations`` when nothing changed, otherwise a copy with the rewritten steps.

    Raises:
        DagMlUnsupported: A rewritten step carries a generator, so its choices would be lost.
    """
    from nirs4all.pipeline.config._generator.keywords import has_nested_generator_keywords
    from nirs4all.pipeline.config.component_serialization import serialize_component

    if len(source) == len(current) and all(before is after for before, after in zip(source, current, strict=True)):
        return configurations

    layout: list[tuple[int | None, Any]] = []
    cursor = 0
    for step in current:
        position = next((index for index in range(cursor, len(source)) if source[index] is step), None)
        if position is None:
            layout.append((None, step))
        else:
            layout.append((position, None))
            cursor = position + 1
    kept = {position for position, _ in layout}
    rewritten = [step for index, step in enumerate(source) if index not in kept] + [step for position, step in layout if position is None]
    if any(has_nested_generator_keywords(step) for step in rewritten):
        raise DagMlUnsupported("a generator inside an exclude, tag or filter-branch step cannot be combined with its fold-local lowering")
    if any(len(steps) != len(source) for steps in configurations.steps):
        raise DagMlUnsupported("a generator that produces whole pipelines cannot be combined with exclude, tag or filter-branch lowering")

    lowered = [(position, serialize_component(step) if position is None else None) for position, step in layout]
    rebased = copy.copy(configurations)
    rebased.steps = [[step if position is None else steps[position] for position, step in lowered] for steps in configurations.steps]
    return rebased


def _lower_feature_merge_choices(pipeline: list[Any], configurations: PipelineConfigs, position: int) -> tuple[list[Any], PipelineConfigs]:
    """Join each choice of branches with the merge after it into one feature step, in the recipe and in its drawn configurations."""
    from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component

    def lower(choice: Any) -> Any:
        branches = _merged_feature_branches(choice, pipeline[position + 1])
        assert branches is not None
        return _branch_merge_transformer_step(branches, "features")

    lowered = copy.copy(configurations)
    lowered.steps = [
        [*steps[:position], serialize_component(lower(deserialize_component(steps[position]))), *steps[position + 2:]]
        for steps in configurations.steps
    ]
    return [*pipeline[:position], {"_or_": [lower(choice) for choice in pipeline[position]["_or_"]]}, *pipeline[position + 2:]], lowered


def _native_param_variant_model_params(pipeline: Any, name: str) -> list[dict[str, Any]]:
    """Match native winners to the parameters of the already labelled variants."""
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    from .steps import _RESERVED_STEP_KEYS

    configs = pipeline if isinstance(pipeline, PipelineConfigs) else PipelineConfigs(pipeline, name=f"{name}_p0" if name else "")
    if configs.expansion_count <= 1:
        return []
    params_per_variant: list[dict[str, Any]] = []
    for steps in configs.steps:
        params: dict[str, Any] = {}
        for step in steps:
            if isinstance(step, dict) and "model" in step:
                model = step["model"]
                if isinstance(model, dict) and isinstance(model.get("params"), dict):
                    params.update(model["params"])
                elif hasattr(model, "get_params"):
                    params.update(model.get_params())
                # Expanded sibling sweeps override the model's serialized defaults.
                params.update({key: value for key, value in step.items() if key not in _RESERVED_STEP_KEYS})
                break
        params_per_variant.append(params)
    return params_per_variant


def _can_unwrap_preprocessing_step(step: Any) -> bool:
    """Whether a ``{"preprocessing": ...}`` wrapper is proven equivalent to a bare transform.

    A modifier-free wrapper uses the same native X-transform for an unambiguous
    transformer. A dual-role operator keeps its explicit X role during lowering.

    Two modifier-bearing wrappers are also equivalent for the CURRENT native concrete path:

    * ``force_layout='2d'`` on a preprocessing step is not consumed by legacy preprocessing controllers
      (only model controllers read ``ParsedStep.force_layout``), and the native sklearn path already
      materializes the model input as 2D.
    * ``fit_on_all=False`` is the default fold-train fit; ``True`` is equivalent only for stateless
      transforms, whose fit does not learn from the additional rows.

    Anything else remains wrapped, then fails loud in :func:`_unsupported_fallback_reason`; this prevents
    silent native runs for stateful fit-scope changes, non-2D layouts, NA modifiers, names, or any unproven
    composition.
    """
    if not isinstance(step, dict) or "preprocessing" not in step:
        return False
    keys = set(step)
    if keys == {"preprocessing"}:
        return True
    modifiers = keys - {"preprocessing"}
    if modifiers == {"force_layout"}:
        return step.get("force_layout") == "2d"
    if modifiers == {"fit_on_all"}:
        return step.get("fit_on_all") is False or (
            step.get("fit_on_all") is True and _operator_is_stateless(step["preprocessing"])
        )
    return False


_CHART_STEP_KEYWORDS = frozenset(
    {
        "chart_2d",
        "chart_3d",
        "2d_chart",
        "3d_chart",
        "y_chart",
        "chart_y",
        "fold_chart",
        "chart_fold",
        "augment_chart",
        "augmentation_chart",
        "augment_details_chart",
        "augmentation_details_chart",
        "exclusion_chart",
        "chart_exclusion",
        "spectra_dist",
        "spectral_distribution",
        "spectra_envelope",
    }
)


def _is_chart_step(step: Any) -> bool:
    """Whether ``step`` is one of the legacy chart-only side-effect commands."""
    if isinstance(step, str):
        return step in _CHART_STEP_KEYWORDS or step.startswith("fold_")
    if isinstance(step, dict):
        return any(str(key) in _CHART_STEP_KEYWORDS or str(key).startswith("fold_") for key in step)
    return False


def _strip_chart_steps(pipeline: list[Any]) -> list[Any]:
    """Separate presentation commands from the numerical DAG; render after scoring."""
    return [step for step in pipeline if not _is_chart_step(step)]


def _unwrap_preprocessing_steps(pipeline: list[Any]) -> list[Any]:
    """Unwrap preprocessing wrappers whose legacy semantics match a bare native transform.

    Concrete pipelines keep their supplied name. Sweep labels and executed variants
    come from one expansion of the normalized pipeline.
    """
    from nirs4all.pipeline.config.component_serialization import deserialize_component

    normalized = []
    for step in pipeline:
        if _can_unwrap_preprocessing_step(step):
            operator = step["preprocessing"]
            # Keep an explicit X role when the bare form can also predict.
            live = deserialize_component(operator) if isinstance(operator, (str, dict)) else operator
            dual = callable(getattr(live, "predict", None)) or callable(getattr(type(live), "predict", None))
            normalized.append({"preprocessing": operator} if dual else operator)
        else:
            normalized.append(step)
    return normalized


def _lower_step_na_replacement(pipeline: list[Any]) -> list[Any]:
    """Place a native X-transform before each supported step-local NaN policy.

    The graph owns this ordering and fits the transform on the correct fold scope.
    Its Python operator performs the same stateless replacement as the legacy
    model and preprocessing controllers, and the fitted chain is replayable.
    """
    from .na_policy import ReplaceMissingValues

    lowered: list[Any] = []
    for step in pipeline:
        if not isinstance(step, dict) or step.get("na_policy") != "replace":
            lowered.append(step)
            continue
        if "preprocessing" in step:
            without_policy = {key: value for key, value in step.items() if key not in {"na_policy", "fill_value"}}
            if not _can_unwrap_preprocessing_step(without_policy):
                lowered.append(step)
                continue
            operator = step["preprocessing"]
        elif "model" in step:
            without_policy = {key: value for key, value in step.items() if key not in {"na_policy", "fill_value"}}
            operator = step["model"]
        else:
            lowered.append(step)
            continue
        # Legacy gives an operator explicitly tagged allow_nan priority over
        # na_policy: it passes NaNs through even when the policy says replace.
        if not getattr(operator, "_tags", {}).get("allow_nan", False):
            lowered.append(ReplaceMissingValues(fill_value=step.get("fill_value", 0)))
        lowered.append(without_policy)
    return lowered


def _unsupported_fallback_reason(pipeline: list[Any]) -> str | None:
    """Why an unhandled raw DSL shape must fall back before the generic concrete path.

    Called only AFTER the native composition detectors have had first refusal. At that point any remaining
    ``branch`` / ``merge`` / modifier-bearing ``preprocessing`` step is not a plain concrete transform/model
    pipeline: letting it fall through to ``_run_concrete_scores`` either drops semantics or fails later as an
    unrelated runtime error. Return a catchable, explicit coverage-boundary reason instead.
    """
    for step in pipeline:
        if isinstance(step, dict) and "preprocessing" in step and set(step) != {"preprocessing"}:
            if set(step) == {"preprocessing", "fit_on_all"} and step["fit_on_all"] is True:
                continue
            if set(step) == {"preprocessing", "fit_inputs"}:
                from .methods_lane import _role

                if _role(step) is not None:
                    continue
            modifiers = sorted(set(step) - {"preprocessing"})
            return (
                "engine='dag-ml' cannot yet honor this modifier-bearing {'preprocessing': ...} step "
                f"(modifier key(s): {modifiers}); only modifier-free wrappers plus proven stateless/2D "
                "modifier wrappers run natively."
            )

    for step in pipeline:
        if isinstance(step, dict) and "branch" in step:
            return BRANCH_FORMS

    for step in pipeline:
        if not (isinstance(step, dict) and "merge" in step):
            continue
        spec = step["merge"]
        if isinstance(spec, dict) and spec.get("sources") == "concat":
            return (
                "engine='dag-ml' does not yet support {'merge': {'sources': 'concat'}}: the native "
                "multi-source path materializes early-fusion blocks directly and cannot reproduce legacy's "
                "source-concat merge boundary."
            )
        return (
            f"engine='dag-ml' does not yet support raw merge step {spec!r} outside a handled native branch "
            "composition."
        )

    return None


def _refuse_unread_fit_inputs(pipeline: list[Any], n_sources: int) -> None:
    """Refuse ``fit_inputs`` unless one chain of steps, which may join features, reaches the model."""
    from nirs4all.operators.models import MetaModel, ResidualModel

    rows = _detect_separation_preproc_concat(pipeline)
    joins_features = rows is not None and "by_metadata" not in rows[0]["branch"] or n_sources == 1 and (
        _detect_feature_merge_choices(pipeline) is not None or any(_merged_feature_branches(*pair) is not None for pair in zip(pipeline, pipeline[1:], strict=False)))
    if any(isinstance(step, dict) and (isinstance(step.get("model"), (MetaModel, ResidualModel)) or "residual" in step
                                       or not joins_features and {"branch", "merge"} & step.keys()) for step in pipeline):
        for step in steps_with_fit_inputs(pipeline):
            name = step.get("name") or type(step.get("model", step.get("preprocessing"))).__name__
            raise DagMlUnsupported(f"{name} declares `fit_inputs`, which this pipeline shape does not read. Remove `fit_inputs`, or fit the model alone or after {{'merge': 'features'}}")


def _dispatch_run(
    pipeline: Any,
    spectro: Any,
    base_dir: Path,
    dataset_arg: str,
    host_pickle: str | None,
    cli: str,
    venv_python: str | None,
    name: str = "",
    random_state: int | None = None,
    save_charts: bool = True,
    plots_visible: bool = False,
    resolved_config_name: str | None = None,
    refit: bool = True,
    refit_top_k: int = 1,
    holdout_train_sample_ids: list[int] | None = None,
    declared_validation: bool = False,
    resolved_recipes: dict[str, list[Any]] | None = None,
    generator_choices: dict[str, list[dict[str, Any]]] | None = None,
    native_workspace: tuple[Path, dict[str, Any]] | None = None,
    configurations: PipelineConfigs | None = None,
) -> RunResult:
    """Route the materialized run to the matching native dag-ml path and map its scores.

    Extracted from :func:`run_via_dagml` so the many ``return _run_*(...)`` dispatch points all run
    under the caller's ``try/finally`` temp-dir cleanup (Python runs ``finally`` on every return
    path). All sub-paths write only under ``base_dir``; the returned RunResult is built in-memory.

    ``name`` (the run() pipeline label) is DERIVED into the canonical legacy ``config_name`` via
    :func:`_derive_config_name` (``PipelineConfigs``: ``config_{hash}`` unnamed / ``{name}_p0_{hash}``
    named for a genuinely-CONCRETE pipeline; ``""`` for ANY generator / sweep path — native
    ``param_model`` sweeps, the ``_expand_operator_generators`` multi-variant path, and ``_or_`` /
    ``_range_`` / ``_grid_`` / param-keyed — whose winner-only projection is not cleanly variant-mappable,
    #55) and forwarded to every ``_run_*`` path, so the native RunResult's predictions carry the SAME
    ``config_name`` legacy would set — including the downstream ``_refit`` suffix on the refit rows.

    ``random_state`` is forwarded to every ``_run_*`` path so the SUBPROCESS adapter's fresh-python global
    RNG is seeded per call via cli_runner's child env (no process-global mutation); the in-process path
    ignores it (the parent is already seeded in :func:`run_via_dagml`).
    """
    from nirs4all.core import detect_task_type

    from .methods_multimodal import methods_model_in_pipeline, run_methods_multimodal

    if methods_model_in_pipeline(pipeline) is not None:
        if configurations is not None:
            raise DagMlUnsupported("Methods multimodal training does not accept pre-expanded PipelineConfigs")
        if refit_top_k != 1 or holdout_train_sample_ids is not None:
            raise ValueError("Methods multimodal profile supports one full REFIT and explicit IO train/test partitions")
        return run_methods_multimodal(pipeline, spectro, name=name, random_state=random_state, refit=refit, native_workspace=native_workspace is not None)

    from .methods_classification import binary_indicator_targets

    if refit_top_k > 1 and binary_indicator_targets(spectro, required=False):
        raise DagMlUnsupported("a run with several class targets keeps one final model. Remove top_k from refit, or run each target separately")

    configuration_source = pipeline
    pipeline, finetune_overrides = _lower_public_finetune_params(pipeline)
    refit_params_noop = _is_supported_native_refit_params_noop(pipeline)
    reject_native_training_param_overrides(
        list(pipeline),
        context="engine='dag-ml'",
        allowed_keys=frozenset({"train_params", "refit_params"}),
    )
    from .training_controls import validate_training_control_declarations

    validation_pipeline = [
        {key: value for key, value in step.items() if key != "refit_params"}
        if refit_params_noop and isinstance(step, dict) and "refit_params" in step
        else step
        for step in pipeline
    ]
    try:
        validate_training_control_declarations(validation_pipeline)
    except (TypeError, ValueError) as exc:
        raise NotImplementedError(
            f"engine='dag-ml' rejected invalid train_params/refit_params declarations: {exc}"
        ) from exc
    config_name = resolved_config_name if resolved_config_name is not None else _derive_config_name(pipeline, name)
    from .host_finetune import attach_host_finetune_splitter

    if not declared_validation:
        pipeline = attach_host_finetune_splitter(pipeline)

    resolved_task_type = getattr(spectro, "task_type", None)
    if resolved_task_type is None:
        resolved_task_type = detect_task_type(np.asarray(spectro.y({"partition": "train"})))
    from .target_capture import pipeline_task_type

    resolved_task_type = pipeline_task_type(list(pipeline), str(resolved_task_type))
    is_classification = "classif" in str(resolved_task_type)
    # CV-selection metric MUST mirror legacy Predictions._resolve_effective_metric: its DEFAULT for a
    # classification candidate is `balanced_accuracy` (NOT plain `accuracy`), so a classification run on
    # dag-ml ranks/reports the SAME metric legacy does (#60). dag-ml-core exposes a native
    # `BalancedAccuracy` kind reachable via `--selection-metric balanced_accuracy` (CLI) and the in-process
    # bridge's `parse_selection_metric`. Regression stays `rmse`.
    metric = "balanced_accuracy" if is_classification else "rmse"
    if "selection_metric" in finetune_overrides:
        metric = finetune_overrides["selection_metric"]
    if "selection_objective" in finetune_overrides:
        expected_objective = _metric_objective(metric)
        if finetune_overrides["selection_objective"] != expected_objective:
            raise NotImplementedError(
                f"engine='dag-ml' does not yet support overriding the native selection direction for metric {metric!r}; use direction={expected_objective!r} or choose a metric with the desired objective."
            )
    task_type = "classification" if is_classification else "regression"
    if is_classification:
        from .target_capture import validate_classification_target_domains

        validate_classification_target_domains(list(pipeline), refit=refit, refit_top_k=refit_top_k)
        from .target_domains import learned_bin_transform

        if learned_bin_transform(list(pipeline)) is not None:
            from .envelope import num_targets
            from .steps import _split_pipeline

            _, bin_splitter = _split_pipeline(list(pipeline))
            if bin_splitter is not None and (num_targets(spectro) != 1 or getattr(spectro, "repetition", None) or finetune_overrides):
                raise DagMlUnsupported("fold-local target domains support one complete target without repetition grouping or host finetuning")

    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    from .progress import execution_progress
    from .public_normalization import normalize_model_steps

    # Names identify the submitted recipe. A bare Ridge and an explicit
    # model step lower identically but have distinct public config hashes.
    preexpanded = configurations is not None
    pipeline = _strip_chart_steps(list(pipeline))
    if configurations is not None:
        configurations = _rebase_configurations(configurations, configuration_source, pipeline)
    elif PipelineConfigs._has_gen_keys(pipeline):
        configurations = PipelineConfigs(pipeline, name=f"{name}_p0" if name else "", random_state=random_state)

    if configurations is not None and resolved_recipes is not None:
        # Snapshot this draw before unwrapping operators or consuming steps.
        # A second expansion can produce different random choices.
        for label, concrete in zip(configurations.names, configurations.steps, strict=True):
            resolved_recipes[label] = concrete
        if generator_choices is not None:
            generator_choices.update(zip(configurations.names, configurations.generator_choices, strict=True))

    # Each resolved branch gets the same model normalization when materialized.
    # Rebasing a normalized template would discard its nested generator choices.
    pipeline = normalize_model_steps(pipeline)
    configuration_source = pipeline
    pipeline = _lower_step_na_replacement(list(pipeline))

    variant_config_names: list[str] = []
    if configurations is not None:
        configurations = copy.copy(_rebase_configurations(configurations, configuration_source, pipeline))
        configurations.steps = [_unwrap_preprocessing_steps(steps) for steps in configurations.steps]
        variant_config_names = _derive_variant_config_names(configurations, name)
        if configurations.expansion_count == 1 and resolved_config_name is None:
            config_name = configurations.names[0]
    pipeline = _unwrap_preprocessing_steps(list(pipeline))
    if native_workspace is not None:
        from .host_workspace import host_providers, measure_host_installation

        # Inspect the concrete components from the same draw the DAG executes.
        # Re-expanding an unseeded template here could admit a different model.
        providers: set[str] = set()
        unmeasured: set[str] = set()
        for resolved_steps in _expand_operator_generators(configurations or list(pipeline)):
            independent = _detect_by_source_auto_models(resolved_steps, spectro.features_sources()) is not None
            if refit_top_k > 1 and not independent:
                providers.add("sdk-ranked-refits")
            # The terminal source merge declares separate named outputs. Each
            # branch model and preprocessing still needs runtime measurement.
            joined = independent and "merge" in resolved_steps[-1]
            known, missing = host_providers(resolved_steps[:-1] if joined else resolved_steps, n_sources=spectro.features_sources(), checked=providers)
            providers.update(known)
            unmeasured.update(missing)
        native_workspace[1]["python_unmeasured_modules"] = sorted(unmeasured)
        measure_host_installation(*native_workspace, providers)
    expanded_pipeline = pipeline
    pipeline = with_prepared_rows(pipeline, spectro)
    spectro = bind_reference_source(pipeline, spectro)
    _refuse_unread_fit_inputs(pipeline, spectro.n_sources)
    observer = execution_progress()
    if observer is not None:
        observer.configure(len(variant_config_names) or 1, spectro.name)
    if getattr(spectro, "_generated_view_store", None) is not None:
        from .generated_views import qualified_generated_by_source_pipeline, qualified_generated_model_pipeline

        # DATA-PROV-01 qualifies one concrete model with an exact CV splitter.
        # Other shapes must not train against the eager PLAN cohort.
        # Fixed training controls were validated above and generate no variants.
        if (not (qualified_generated_model_pipeline(pipeline) or qualified_generated_by_source_pipeline(pipeline))
                or _training_loss_generation_kind(pipeline) != "none" or not refit or refit_top_k != 1
                or holdout_train_sample_ids is not None):
            raise NotImplementedError(
                "generated data views currently require "
                "[KFold, GroupKFold, StratifiedKFold or StratifiedGroupKFold, "
                "optional concrete X transformer, {'model': a concrete estimator}], or distinct "
                "by_source preprocessing + source concat + concrete model, with refit=True"
            )
        if qualified_generated_by_source_pipeline(pipeline):
            shape = _detect_by_source_distinct_preproc_concat(pipeline, spectro.features_sources())
            if shape is None:
                raise ValueError("generated by_source preprocessing requires exactly the declared source layout")
            source_steps, downstream_body = shape
            return _run_source_concat_merge(
                pipeline, source_steps, downstream_body, spectro.features_sources(), spectro,
                dataset_arg, cli, venv_python or sys.executable, base_dir / "generated_by_source",
                metric, task_type, host_pickle, config_name, random_state,
            )
        return _run_concrete(
            pipeline, spectro, dataset_arg, cli, venv_python or sys.executable,
            base_dir / "generated_view", metric, task_type,
            dataset_pickle=host_pickle, config_name=config_name,
            random_state=random_state, refit=True,
        )
    # Feature augmentation draws are already materialized by DAG's ordered
    # template. Each candidate has its own channel graph and concrete bindings.
    channel_sweep = any(
        isinstance(step, dict) and "feature_augmentation" in step
        and PipelineConfigs._has_gen_keys(step["feature_augmentation"])
        for step in configuration_source
    )
    if configurations is not None and (preexpanded or channel_sweep):
        if not declared_validation and not any(_is_split_step(step) for step in pipeline):
            raise DagMlUnsupported("Pre-expanded PipelineConfigs require a cross-validator")
        if (reason := _unsupported_fallback_reason(pipeline)) is not None:
            raise DagMlUnsupported(reason)
        if _is_repetition_dataset(spectro):
            if refit_top_k > 1:
                warnings.warn(f"refit top_k={refit_top_k}: with repetitions, this recipe keeps the best final model only.", UserWarning, stacklevel=2)
            return _run_repetition(
                configurations, spectro, dataset_arg, cli, venv_python or sys.executable, base_dir / "repetition",
                metric, task_type, dataset_pickle=host_pickle, config_name=config_name, random_state=random_state,
                refit=refit, variant_config_names=variant_config_names,
            )
        filtered, cv_pool, excluded = _resolve_exclude(pipeline, spectro)
        lowered, tags = _resolve_tags(filtered, spectro, cv_pool)
        configurations = _rebase_configurations(configurations, pipeline, lowered)
        submitted = _expand_operator_generators(configurations)
        from .methods_lane import _role

        # The Methods lane binds the steps of one recipe, so candidates with an n4m step run one by one, as from a list.
        methods = any(_role(step) is not None for steps in submitted for step in steps if not _is_split_step(step))
        # DAG-ML scores several binary targets together for one model per graph.
        if channel_sweep or methods or binary_indicator_targets(spectro):
            if refit_top_k > 1:
                raise DagMlUnsupported(f"refit={{'top_k': {refit_top_k}}} does not work here: feature augmentation choices, several binary targets, and a choice "
                                       "with an n4m step in PipelineConfigs keep one final model. For such a choice, give the list of steps to run() in place of PipelineConfigs.")
            from nirs4all.pipeline.config.component_serialization import serialize_component

            from .sequential_models import freeze_splitter
            from .steps import _split_pipeline

            _, splitter = _split_pipeline(submitted[0])
            split_spec = serialize_component(splitter)
            if any(
                sum(_is_split_step(step) for step in steps) != (0 if declared_validation else 1)
                or serialize_component(_split_pipeline(steps)[1]) != split_spec
                for steps in submitted
            ):
                raise DagMlUnsupported("Feature augmentation campaigns require a shared cross-validator")
            if splitter is not None:
                # Bind all candidates to one draw, including unseeded splitters.
                frozen = freeze_splitter(splitter, cv_pool, _build_folds(splitter, spectro, cv_pool, set()))
                submitted = [[frozen if _is_split_step(step) else step for step in steps] for steps in submitted]
            return _run_operator_variants(
                submitted, spectro, dataset_arg, cli, venv_python or sys.executable, base_dir, metric, task_type,
                config_name, variant_config_names, is_classification, cv_pool=cv_pool, excluded=excluded,
                tags_by_sample=tags, dataset_pickle=host_pickle, random_state=random_state, refit=refit,
            )
        return _run_native_operator_generation(
            submitted[0], spectro, dataset_arg, cli, venv_python or sys.executable, base_dir, metric, task_type,
            cv_pool=cv_pool, excluded=excluded, tags_by_sample=tags, dataset_pickle=host_pickle, config_name=config_name,
            variant_config_names=variant_config_names, random_state=random_state, refit=refit,
            refit_top_k=refit_top_k, submitted=submitted,
        )
    from .residual_run import residual_operator, run_residual_model

    residual = residual_operator(pipeline)
    if residual is not None:
        return run_residual_model(
            pipeline, residual, spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "residual", metric, task_type,
            dataset_pickle=host_pickle, config_name=config_name,
            random_state=random_state, refit=refit,
        )
    if refit_top_k > 1 and _generation_kind(list(pipeline)) not in {"param_model", "operator"}:
        raise DagMlUnsupported("refit top_k>1 currently requires a native parameter or operator sweep")
    rep_source_branch = _detect_rep_to_sources_by_source(pipeline)
    if rep_source_branch is not None:
        if refit is False:
            raise DagMlUnsupported("refit=False with rep_to_sources and by_source requires CV-only branch lowering")
        rep_step, branch_body = rep_source_branch
        return _run_rep_to_sources_by_source(
            pipeline, rep_step, branch_body, spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "rep_source_branch", metric,
            task_type, config_name=config_name, random_state=random_state,
        )
    checkpoint_branch = _detect_checkpoint_before_duplication_branch(pipeline)
    if checkpoint_branch is not None:
        if _has_repeated_samples(spectro):
            raise DagMlUnsupported("checkpoint duplication branches on repetition datasets require grouped folds")
        branches, first_model, last_model = checkpoint_branch
        return _run_checkpoint_before_duplication_branch(
            pipeline, branches, first_model, last_model, spectro, dataset_arg,
            cli, venv_python or sys.executable, base_dir / "checkpoint_branch",
            metric, task_type, host_pickle, config_name, random_state, refit,
        )
    checkpoint_merge = _detect_checkpoint_inside_duplication_feature_merge(pipeline)
    if checkpoint_merge is not None:
        if _has_repeated_samples(spectro):
            raise DagMlUnsupported("checkpoint duplication feature merges on repetition datasets require grouped folds")
        branches, first_model, last_model = checkpoint_merge
        return _run_checkpoint_inside_duplication_feature_merge(
            pipeline, branches, first_model, last_model, spectro, dataset_arg,
            cli, venv_python or sys.executable, base_dir / "checkpoint_merge",
            metric, task_type, host_pickle, config_name, random_state, refit,
        )
    source_auto = _detect_by_source_auto_models(pipeline, spectro.features_sources())
    if source_auto is not None and not declared_validation and not any(_is_split_step(step) for step in pipeline):
        if _has_repeated_samples(spectro):
            raise DagMlUnsupported("by_source model comparison on repetition datasets requires grouped folds")
        from .full_train import run_by_source_auto_full_train

        source_bodies, y_steps = source_auto
        return run_by_source_auto_full_train(
            source_bodies, y_steps, spectro, metric=metric, task_type=task_type,
            config_name=config_name, cli=cli, venv_python=venv_python or sys.executable,
            dataset_path=dataset_arg, dataset_pickle=host_pickle,
            workdir=base_dir / "by_source_auto_full_train", random_state=random_state,
            train_sample_ids=holdout_train_sample_ids,
        )
    if not declared_validation and not any(_is_split_step(step) for step in pipeline) and pipeline and isinstance(pipeline[-1], dict):
        from sklearn.model_selection import KFold

        from nirs4all.operators.models.meta import MetaModel

        meta = pipeline[-1].get("model")
        if isinstance(meta, MetaModel) and meta.stacking_config.allow_no_cv:
            # The opt-in unsplit legacy path uses the held-out test rows as validation.
            # Give the native stack a deterministic, training-only fold set instead.
            inner_splitter = KFold(2, shuffle=True, random_state=random_state if random_state is not None else 0)
            training_stack = [inner_splitter, *pipeline]
            if _detect_sequential_metamodel(training_stack) is not None:
                pipeline = training_stack

    if not declared_validation and not any(_is_split_step(step) for step in pipeline):
        from .full_train import run_full_train

        if any(_is_augmentation_step(step) for step in pipeline):
            return _run_augmentation_full_train(
                pipeline, spectro, dataset_arg, cli, venv_python or sys.executable,
                base_dir / "augmentation_full_train", metric=metric,
                task_type=task_type, config_name=config_name, random_state=random_state,
                train_sample_ids=holdout_train_sample_ids,
            )
        return run_full_train(
            pipeline, spectro, metric=metric, task_type=task_type, config_name=config_name,
            cli=cli, venv_python=venv_python or sys.executable,
            dataset_path=dataset_arg, dataset_pickle=host_pickle,
            workdir=base_dir / "full_train", random_state=random_state,
            train_sample_ids=holdout_train_sample_ids,
        )

    # Detect the special-composition steps UP FRONT so the repetition guard below can reject an
    # unsupported combination BEFORE any non-group dispatch path (branch/augmentation/exclude) runs.
    detected = _detect_separation_branch(list(pipeline))
    detected_separation_preproc_concat = _detect_separation_preproc_concat(list(pipeline))
    if detected_separation_preproc_concat is not None:
        branch, body, _ = detected_separation_preproc_concat
        if "by_metadata" not in branch["branch"]:
            from .run_paths import _lower_filter_preprocessing

            pipeline = _lower_filter_preprocessing(list(pipeline), branch, body)
            detected_separation_preproc_concat = None
    feature_merge = _detect_feature_merge_step(list(pipeline)) if spectro.features_sources() == 1 else None
    if feature_merge is not None:
        position, bodies = feature_merge
        pipeline = [*pipeline[:position], _branch_merge_transformer_step(bodies, "features"), *pipeline[position + 2:]]
    if configurations is not None:
        configurations = _rebase_configurations(configurations, expanded_pipeline, pipeline)
        if spectro.features_sources() == 1 and (choice := _detect_feature_merge_choices(pipeline)) is not None:
            pipeline, configurations = _lower_feature_merge_choices(pipeline, configurations, choice)
        expanded_pipeline = pipeline
    detected_duplication = _detect_duplication_branch(list(pipeline))
    detected_stacking = _detect_stacking_branch(list(pipeline))
    detected_all_branches_metamodel = _detect_all_branches_metamodel(list(pipeline))
    detected_sequential_metamodel = _detect_sequential_metamodel(list(pipeline))
    detected_multi_level_metamodel = _detect_named_multi_level_metamodel(list(pipeline))
    if detected_sequential_metamodel is None and detected_multi_level_metamodel is None and not any(
        isinstance(step, dict) and ("branch" in step or "merge" in step) for step in pipeline
    ):
        from nirs4all.operators.models.meta import MetaModel

        models = [step["model"] for step in pipeline if isinstance(step, dict) and "model" in step]
        if len(models) >= 2 and isinstance(models[-1], MetaModel):
            if any(isinstance(step, dict) and "exclude" in step for step in pipeline):
                raise DagMlUnsupported("A MetaModel over earlier models does not support an exclude step. Remove these samples from the dataset before the run")
            names = [model_step_name(step) for step in pipeline if isinstance(step, dict) and "model" in step]
            raise DagMlUnsupported(
                "This MetaModel over earlier models does not run. Remove sample_augmentation and choices, "
                "place feature steps, `y_processing` and base models before it, with a base model last, "
                f"and name existing models in `source_models` (here: {', '.join(names[:-1])})"
            )
    detected_proba_stacking = _detect_proba_mean_stacking_branch(list(pipeline), is_classification=is_classification)
    if detected_proba_stacking is not None and any(
        selector.get("aggregate") == "weighted_mean" and "metadata" in selector for selector in detected_proba_stacking[2]
    ):
        warnings.warn(
            "A merge with `aggregate: 'weighted_mean'` and `proba: True` counts the models equally, because class probabilities have no validation score.",
            UserWarning, stacklevel=2,
        )
    detected_named_metamodel_stack = _detect_named_metamodel_feature_stack(list(pipeline))
    detected_by_source = _detect_by_source_branch(list(pipeline), spectro.features_sources())
    detected_by_source_auto = _detect_by_source_auto_models(list(pipeline), spectro.features_sources())
    detected_by_source_stacking = _detect_by_source_stacking_branch(list(pipeline), spectro.features_sources())
    detected_rep_fusion = _detect_rep_fusion(list(pipeline))
    detected_source_concat = _detect_source_concat_merge(list(pipeline), spectro.features_sources())
    augmentation_steps = [step for step in pipeline if _is_augmentation_step(step)]

    # Augmentation materializes host-owned spectra before DAG execution. A generator
    # preceding that materialization needs one independent dataset per choice;
    # otherwise the prefix is mistaken for one sklearn transformer. Every choice
    # still runs and is scored by DAG-ML, with its own content-derived sample IDs.
    if augmentation_steps:
        from nirs4all.pipeline.config._generator.keywords import has_nested_generator_keywords

        last_augmentation = max(index for index, step in enumerate(pipeline) if _is_augmentation_step(step))
        has_early_generator = any(
            isinstance(step, dict) and ("_or_" in step or "_cartesian_" in step)
            for step in pipeline[:last_augmentation]
        )
        if any(isinstance(step, dict) and step.get("finetune_params") for step in pipeline):
            raise DagMlUnsupported("finetune_params does not run together with sample_augmentation. Give the values to try instead, for example {'model': Ridge(), '_grid_': {'alpha': [0.1, 1.0]}}")
        if has_nested_generator_keywords(pipeline) and sum(isinstance(step, dict) and "model" in step for step in pipeline) > 1:
            raise DagMlUnsupported(f"Several models and choices do not run together with sample_augmentation. {ONE_RECIPE_EACH}")
        # The native sweep of the augmented rows reads one list of operators or parameter ranges. Other choices are expanded too.
        has_other_choices = any(isinstance(step, dict) and "_grid_" in step for step in pipeline) or (
            _generation_kind(list(pipeline)) == "operator" and not _is_flat_single_operator_generator(list(pipeline)))
        if has_early_generator or (has_other_choices and not any(isinstance(step, dict) and "branch" in step for step in pipeline)):
            if has_early_generator and _generation_kind(list(pipeline)) != "operator":
                raise DagMlUnsupported("generator before sample augmentation requires finite operator choices")
            if not any(_is_split_step(step) for step in pipeline):
                raise DagMlUnsupported("generator before sample augmentation requires a cross-validator")
            variants = _restore_networks(_expand_operator_generators(configurations or list(pipeline)), pipeline)
            variant_labels = variant_config_names or [config_name]
            captures: list[dict[str, Any]] = []
            draws = FoldDraws()  # Candidates are compared on the same rows: an unseeded splitter is drawn once.
            for index, variant in enumerate(variants):
                capture: dict[str, Any] = {}
                _run_augmentation(
                    variant, copy.deepcopy(spectro), dataset_arg, cli, venv_python or sys.executable,
                    base_dir / f"augmentation_variant_{index}", metric, task_type,
                    config_name=variant_labels[index],
                    random_state=random_state, capture=capture, refit=refit, draws=draws,
                )
                if not capture:
                    raise DagMlUnsupported("generator before augmentation with a separation branch needs variant-scoped data views")
                captures.append(capture)
            import dag_ml

            decision = dag_ml.select_candidate(
                {"id": "select:augmentation_generator", "metric": {"name": metric, "objective": _metric_objective(metric)}},
                [
                    {"candidate_id": str(index), "metrics": {metric: _variant_cv_score(item["scores"], metric)}}
                    for index, item in enumerate(captures)
                ],
            )
            return _project_operator_sweep(
                [(item["scores"], item["model_name"]) for item in captures],
                spectro.name, metric, task_type, is_classification, variant_labels,
                results_by_index=[item["results"] for item in captures],
                identities_by_index=[item["identity"] for item in captures],
                refit_artifacts_by_index=[item["refit_artifacts"] for item in captures],
                selected_index=int(decision["selected_candidate_id"]),
            )

    if refit is False and (
        (detected_duplication is not None and detected_duplication[1] not in ("features", "all"))
        or (detected_stacking is not None and not any(
            isinstance(step, dict) and getattr(step.get("model"), "finetune_space", None) is not None for step in pipeline
        ))
        or detected_proba_stacking is not None
        or detected_by_source is not None
        or detected_by_source_stacking is not None
    ):
        raise DagMlUnsupported("refit=False with branch, source fusion, or stacking requires CV-only lowering for that composition")

    # Remaining finetune declarations were preflighted as scoped host proposals;
    # the native model task owns their outer-training boundary.
    # REP FUSION (`rep_to_sources` / `rep_to_pp`, #31): a one-time HOST RESHAPE that turns each replicate
    # of a physical sample into a feature SOURCE (→ MULTI-SOURCE early fusion S3 / MB-PLS S5) or a
    # PROCESSING layer (→ the feature-axis concat S6). After the reshape the unit of analysis is the
    # physical SAMPLE (folds/OOF sample-grain — distinct from the plain repetition rep-grain path #21,
    # below). Detected BEFORE the repetition guard because the reshape CONSUMES the rep grouping (the
    # reshaped dataset is no longer a repetition dataset); the reshape feeds the already-native
    # multi-source / feature-concat materialization, pickled for the adapter (the on-disk dataset has no
    # such structure). A reshape combined with branch/exclude/augmentation is rejected by `_detect_rep_fusion`
    # (returns None) and falls through to the bridge's fail-loud path naming #31.
    if detected_rep_fusion is not None:
        return _run_rep_fusion(
            configurations or list(pipeline),
            detected_rep_fusion,
            spectro,
            dataset_arg,
            cli,
            venv_python or sys.executable,
            base_dir / "rep_fusion",
            metric,
            task_type,
            config_name=config_name,
            variant_config_names=variant_config_names,
            is_classification=is_classification,
            random_state=random_state, refit=refit,
        )

    # REPETITIONS (sample-grain grouping): when the dataset declares a repetition column, several stored
    # rows share one physical sample. The split must be GROUP-aware — all replicates of a sample land on
    # the SAME fold side — and each rep row is scored individually (the repetition grain), which is what
    # nirs4all's `cv_best_score`/`best_rmse` report (the sample-level `_agg` aggregation is a separate twin
    # entry, NOT those scores). Folds are over the rep ROWS, group-grouped (a clean OOF partition), and the
    # envelope emits `group_id` so dag-ml-data refuses any fold that splits a group. The first slice handles
    # the supported transform+model+splitter shape only.
    #
    # This guard runs BEFORE the branch/augmentation/exclude dispatch below, whose paths do not reduce
    # the scans of a sample. An unhandled composition therefore fails LOUD here (naming #21).
    composed = any(found is not None for found in (
        detected, detected_separation_preproc_concat, detected_duplication, detected_stacking, detected_named_metamodel_stack, detected_by_source,
        detected_by_source_auto, detected_by_source_stacking, detected_source_concat, detected_sequential_metamodel, detected_multi_level_metamodel,
    ))
    # The folds of every path keep a declared group whole: a branch or a merge then runs below, as with ``group_by``.
    joined = composed or any(isinstance(step, dict) and {"branch", "merge"} & step.keys() for step in pipeline)
    if _has_repeated_samples(spectro) or _is_repetition_dataset(spectro) and not joined:
        if composed:
            raise NotImplementedError(
                f"A dataset with repetitions does not run with a branch, a merge or a MetaModel. {ONE_RECIPE_EACH}"
            )
        if augmentation_steps:
            return _run_augmentation(
                list(pipeline), spectro, dataset_arg, cli, venv_python or sys.executable,
                base_dir / "augment", metric, task_type, config_name=config_name, random_state=random_state, refit=refit,
            )
        return _run_repetition(
            configurations or list(pipeline), spectro, dataset_arg, cli, venv_python or sys.executable, base_dir / "repetition", metric, task_type, dataset_pickle=host_pickle, config_name=config_name, random_state=random_state, refit=refit,
            variant_config_names=variant_config_names,
        )

    if any(isinstance(step, dict) and isinstance(step.get("merge"), dict) and "predictions" in step["merge"]
           and ("features" in step["merge"] or step["merge"].get("include_original")) for step in pipeline):
        from .mixed_merge import run_mixed_merge

        return run_mixed_merge(
            list(pipeline), spectro, dataset_arg, cli, venv_python or sys.executable, base_dir / "mixed_merge",
            dataset_pickle=host_pickle, metric=metric, task_type=task_type, config_name=config_name, random_state=random_state, refit=refit,
        )

    if detected_separation_preproc_concat is not None:
        return _run_separation_preproc_concat(
            list(pipeline), *detected_separation_preproc_concat, spectro, dataset_arg, cli, venv_python or sys.executable,
            base_dir / "metadata_merge", metric, task_type, dataset_pickle=host_pickle, config_name=config_name,
            random_state=random_state, refit=refit,
        )

    # Separation branch (by_metadata/by_tag) + concat merge → ONE native fan-out run: dag-ml fans the
    # branch into one model node per partition value (discovered from the envelope metadata/tags),
    # runs per-partition FIT_CV, and the native concat-merge handler reassembles a full-universe OOF.
    # Resolve leading exclusions before native fan-out. The default removes excluded samples from
    # the CV universe; keep_in_oof instead marks them in the envelope and keeps validation coverage.
    if detected is not None:
        branch_step, branch_body = detected
        branch_pipeline, cv_pool, excluded = _resolve_exclude(list(pipeline), spectro)
        return _run_separation_branch(
            branch_pipeline,
            branch_step,
            branch_body,
            spectro,
            dataset_arg,
            cli,
            venv_python or sys.executable,
            base_dir / "branch",
            metric,
            task_type,
            dataset_pickle=host_pickle,
            config_name=config_name,
            random_state=random_state,
            cv_pool=cv_pool,
            excluded_sample_ints=excluded,
            refit=refit,
        )

    # Duplication branch (`{"branch": [[A], [B], …]}`) + avg/mean fusion merge → ONE native run: each
    # branch is a full-data model node (NO fan-out / NO branch_view); dag-ml's native fusion merge handler
    # averages the branches' held-out Validation OOF per sample (leakage-safe) into one full-universe OOF.
    if detected_duplication is not None:
        branches, aggregate = detected_duplication
        return _run_duplication_branch(
            list(pipeline),
            branches,
            aggregate,
            spectro,
            dataset_arg,
            cli,
            venv_python or sys.executable,
            base_dir / "duplication",
            metric,
            task_type,
            dataset_pickle=host_pickle,
            config_name=config_name,
            random_state=random_state,
            refit=refit,
        )

    # by_source separation branch (`{"branch": {"by_source": True, "steps": [...model...]}}`) + avg/mean
    # fusion merge on a MULTI-source dataset → ONE native run: dag-ml fans the shared body into one
    # per-source model node (each bound to its source's block via metadata.source_index — LATE fusion
    # by source), and the native fusion merge handler averages the per-source held-out Validation OOF
    # per sample into one full-universe OOF. Each branch sees ALL samples but only ITS source's columns
    # (a feature-axis selection, not a sample partition like by_metadata).
    if detected_by_source is not None:
        by_source_body, by_source_aggregate = detected_by_source
        return _run_by_source_branch(
            list(pipeline),
            by_source_body,
            by_source_aggregate,
            spectro.features_sources(),
            spectro,
            dataset_arg,
            cli,
            venv_python or sys.executable,
            base_dir / "by_source",
            metric,
            task_type,
            dataset_pickle=host_pickle,
            config_name=config_name,
            random_state=random_state,
        )

    if detected_by_source_auto is not None:
        source_bodies, y_steps = detected_by_source_auto
        return _run_by_source_auto_models(
            list(pipeline), source_bodies, y_steps, spectro.features_sources(), spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "by_source_auto", metric,
            task_type, dataset_pickle=host_pickle, config_name=config_name,
            random_state=random_state, refit_top_k=refit_top_k, refit=refit,
        )

    if detected_source_concat is not None:
        source_preprocessing, downstream_body = detected_source_concat
        return _run_source_concat_merge(
            list(pipeline), source_preprocessing, downstream_body, spectro.features_sources(), spectro,
            dataset_arg, cli, venv_python or sys.executable, base_dir / "source_concat", metric,
            task_type, dataset_pickle=host_pickle, config_name=config_name, random_state=random_state, refit=refit,
        )

    # by_source per-source models + merge='predictions' + downstream Ridge is a legacy source-layout
    # replay, not ordinary 3-column OOF stacking: each source branch mutates its source in sequence, the
    # merge writes the cumulative source concat back to source 0, and the downstream model emits CV-only
    # rows because legacy skips the by_source stacking refit pass.
    if detected_by_source_stacking is not None:
        source_stack_body, meta_learner = detected_by_source_stacking
        return _run_by_source_stacking_branch(
            list(pipeline),
            source_stack_body,
            meta_learner,
            spectro.features_sources(),
            spectro,
            dataset_arg,
            cli,
            venv_python or sys.executable,
            base_dir / "by_source_stacking",
            metric,
            task_type,
            dataset_pickle=host_pickle,
            config_name=config_name,
            random_state=random_state,
        )

    # STACKING (backlog #10): a duplication branch (`{"branch": [[A], [B], …]}`) + `{"merge": "predictions"}`
    # + a downstream meta-model (`{"model": MetaModel(Ridge())}` or a plain `{"model": Ridge()}`) → ONE
    # native dag-ml run: each base branch model is FIT_CV on the full fold-train and predicts the full
    # fold-validation (held-out Validation OOF); the meta-node consumes those branches' Validation OOF
    # (via requires_oof+requires_fold_alignment edges, leakage-safe — train predictions are refused), fits
    # the meta-learner on the per-fold OOF meta-feature matrix and emits its own scored OOF.
    if detected_multi_level_metamodel is not None:
        branches, meta_learner, selectors, downstream_steps = detected_multi_level_metamodel
        return _run_stacking_branch(
            list(pipeline), branches, meta_learner, spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "sequential_multi_level_metamodel",
            metric, task_type, dataset_pickle=host_pickle, config_name=config_name,
            random_state=random_state, refit=refit, prediction_aggregations=selectors,
            downstream_meta_steps=downstream_steps,
        )
    if detected_sequential_metamodel is not None:
        branches, meta_learner, selectors = detected_sequential_metamodel
        return _run_stacking_branch(
            list(pipeline), branches, meta_learner, spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "sequential_metamodel",
            metric, task_type, dataset_pickle=host_pickle, config_name=config_name,
            random_state=random_state, refit=refit,
            prediction_aggregations=selectors,
        )
    if detected_proba_stacking is not None:
        branches, meta_learner, selectors = detected_proba_stacking
        return _run_stacking_branch(
            list(pipeline), branches, meta_learner, spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "stacking_proba_mean", metric, task_type,
            dataset_pickle=host_pickle, config_name=config_name, random_state=random_state,
            prediction_aggregations=selectors, refit=refit,
        )
    if detected_stacking is not None:
        branches, meta_learner = detected_stacking
        return _run_stacking_branch(
            list(pipeline),
            branches,
            meta_learner,
            spectro,
            dataset_arg,
            cli,
            venv_python or sys.executable,
            base_dir / "stacking",
            metric,
            task_type,
            dataset_pickle=host_pickle,
            config_name=config_name,
            random_state=random_state, refit=refit,
        )
    if detected_all_branches_metamodel is not None:
        branches, meta_learner = detected_all_branches_metamodel
        return _run_stacking_branch(
            list(pipeline), branches, meta_learner, spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "all_branches_metamodel", metric, task_type,
            dataset_pickle=host_pickle, config_name=config_name, random_state=random_state, refit=refit,
            meta_per_branch=True,
        )

    if detected_named_metamodel_stack is not None:
        _, branches, meta_step, prediction_configs, downstream_step = detected_named_metamodel_stack
        if task_type != "regression":
            raise DagMlUnsupported("named MetaModel prediction-feature stack currently supports regression only")
        selectors = [{**item, "branch": f"branch_{item['branch']}"} for item in prediction_configs]
        return _run_stacking_branch(
            list(pipeline), branches, downstream_step["model"], spectro, dataset_arg, cli,
            venv_python or sys.executable, base_dir / "named_feature_stack", metric, task_type,
            dataset_pickle=host_pickle, config_name=config_name, random_state=random_state, refit=refit,
            branch_meta_step=meta_step, prediction_aggregations=selectors,
        )

    # A STACKING merge that is NOT the handled shape above (a per-branch predictions config, a missing /
    # mis-ordered meta-model, a MetaModel carrying unhandled options) must fail LOUD here, naming #10,
    # rather than reach the bridge's generic raw-merge error — so the deferral stays explicit.
    if any(_is_stacking_merge_step(step) for step in pipeline) and any(_is_duplication_branch_step(step) for step in pipeline):
        raise NotImplementedError(f"{BRANCH_FORMS}. The model after {{'merge': 'predictions'}} comes directly after it, without choices and with the default options of a MetaModel")

    # `sample_augmentation` → run nirs4all's REAL augmentation machinery to create the synthetic TRAIN
    # rows in the dataset, then run ONE native dag-ml CV+refit: base-grain folds (the synthetic children
    # never reach a holdout) + a CV-universe envelope carrying the children's origin/augmentation grain.
    # The model trains on base + its augmented children (host-side expansion); OOF is over base val only.
    # Detected on the ORIGINAL pipeline; the augmentation path validates its remaining operators.
    #
    # Both leakage regimes run natively (`_run_augmentation` picks the path): a STATELESS augmenter is
    # augmented ONCE globally (#8, children shared across folds); a STATEFUL/SUPERVISED/BALANCED augmenter
    # is augmented FOLD-LOCALLY (#32, fit inside each fold's train only + a full-train refit pass), so it
    # never sees a fold's validation rows.
    if augmentation_steps:
        return _run_augmentation(list(pipeline), spectro, dataset_arg, cli, venv_python or sys.executable, base_dir / "augment", metric, task_type, config_name=config_name, random_state=random_state, refit=refit)

    if (reason := _unsupported_fallback_reason(list(pipeline))) is not None:
        raise DagMlUnsupported(reason)

    # Consume the `exclude` step (if any) BEFORE generator handling: run the SampleFilter operator(s)
    # in Python on the full CV train pool to get the excluded sample ints, then choose the CV universe
    # per the `keep_in_oof` mode. `cv_pool` is the sample-int universe the splitter runs over;
    # `excluded` is non-empty only in the opt-in (keep_in_oof=True) leakage-pure mode.
    pipeline, cv_pool, excluded = _resolve_exclude(list(pipeline), spectro)
    # Consume handled `tag` steps AFTER the CV universe is known: tags fit on that train pool and are
    # emitted onto relations, but do not remove samples from the splitter/model pool.
    pipeline, tags_by_sample = _resolve_tags(list(pipeline), spectro, cv_pool)
    # Every variant trains with the filters lifted into the graph. Steps consumed above are not evaluated again.
    if configurations is not None:
        configurations = _rebase_configurations(configurations, expanded_pipeline, pipeline)

    # Param-level model sweeps (`_range_`/`_log_range_`/`_grid_` on a model step) run as ONE native
    # dag-ml run: the bridge lowers them to native `generators`, the compiler expands variants, and
    # dag-ml generates + scores + SELECTs + refits the best (no Python expand). Operator-level
    # generators (`_or_`/`_cartesian_`, multi-model) stay on the Python `expand_spec` path below.
    if _generation_kind(list(pipeline)) == "param_model":
        with contextlib.suppress(_OperatorLoweringUnsupported):  # One fold: the variants are evaluated separately below.
            return _run_native_generation(
                list(pipeline),
                spectro,
                dataset_arg,
                cli,
                venv_python or sys.executable,
                base_dir / "native",
                metric,
                task_type,
                cv_pool,
                excluded,
                tags_by_sample,
                dataset_pickle=host_pickle,
                config_name=config_name,
                variant_config_names=variant_config_names,
                variant_model_params=_native_param_variant_model_params(configurations, name) if configurations is not None else [],
                random_state=random_state,
                refit=refit,
                refit_top_k=refit_top_k,
            )
        if configurations is not None and any(isinstance(step, dict) and "_grid_" in step for step in configurations.steps[0]):
            # A grid beside a model with fixed parameters is still whole here. Expand it, with the labels of the submitted recipe.
            from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

            labelled, configurations = (
                PipelineConfigs(steps, name=configurations.names[0].rpartition("_")[0], random_state=random_state, expand_native_grids=True)
                for steps in (configurations.original_template, list(pipeline))
            )
            variant_config_names = _derive_variant_config_names(labelled, name)
            config_name = config_name if variant_config_names else labelled.names[0]
            if resolved_recipes is not None:
                resolved_recipes.clear()
                resolved_recipes.update(zip(labelled.names, labelled.steps, strict=True))

    # FLAT-SINGLE operator `_or_` (a bare-operator preprocessing sweep) → ONE native dag-ml operator-SELECT
    # run (#23 Phase 7): the bridge lowers the `_or_` to a compat Generator step, dag-ml compiles the
    # operator-variant models, and the in-process binding scores each choice by CV-OOF, refits the winner
    # only, and surfaces every variant's validation reports (each carrying a `variant_label` content
    # fingerprint). A richer `_or_` the lowering cannot handle (a non-flat-bare / non-finite / non-JSON
    # choice that slips the predicate) raises the DISTINCT `_OperatorLoweringUnsupported` sentinel from
    # `_run_native_operator_generation`'s narrow LOWERING guard, and we fall through to the Python
    # `expand_spec` path below (the INNER fallback, which STAYS on the dag-ml engine — it never bubbles to
    # legacy). Gated on `_generation_kind == "operator"` AND the conservative flat-single predicate so only
    # the canonical bare-`_or_` shape attempts native. ONLY the lowering sentinel is caught — a RUNTIME error
    # (incl. a runtime `DagMlUnsupported` from `_raise_run_failure` for a non-zero run classified unsupported,
    # OR a runtime NotImplementedError from compile / run / result-mapping) PROPAGATES, never silently
    # reclassified as a lowering gap and masked.
    # A CONSTRAINED operator generator (`_or_`-pick / `_cartesian_` with `_mutex_`/`_requires_`/`_exclude_`)
    # routes the SAME native operator-SELECT run (#1a + 1b-cartesian): the host expands the pruned survivor
    # set (`expand_spec`, the constraint source of truth both engines use) and lowers each survivor into ONE
    # model-terminated canonical Generator branch (`assemble_constrained_cv_refit_dsl`), so dag-ml scores the
    # SAME pruned set by CV-OOF, refits the winner, and stamps each per-variant report with the multi-op
    # `variant_label` the host recomputes byte-identically. dag-ml's own native constraint engine
    # (`prune_sequences_by_constraints`) produces the identical survivor set + labels, so the content-keyed
    # config map aligns. Both the flat-single and constrained shapes go through the SAME inner LOWERING guard:
    # a lowering refusal raises the DISTINCT `_OperatorLoweringUnsupported` sentinel and falls through to the
    # Python `expand_spec` path below (still dag-ml-native), while a RUNTIME error PROPAGATES.
    # An UNCONSTRAINED operator generator (`_or_`-pick/-arrange or a multi-stage `_cartesian_` with NO
    # `_mutex_`/`_requires_`/`_exclude_`) routes the SAME native operator-SELECT run (ADR-17 item 5 slice C):
    # its survivor set is simply ALL pick/arrange/cartesian combinations (no constraint prune), which dag-ml's
    # `expand_or_generator_sequences` / `expand_cartesian_generator_sequences` produce in legacy
    # `itertools.combinations`/`permutations` order, so the SAME `assemble_constrained_cv_refit_dsl` lowering
    # (with an EMPTY constraints set) + content-keyed config map align. arrange (ordered permutations) reaches
    # parity because dag-ml's permutation order matches legacy AND the config map is content-keyed; `then_*` /
    # `count` / `_seed_` / `_weights_` / oversize-pick / non-routable shapes are demoted by the predicate.
    if _generation_kind(list(pipeline)) == "operator" and (
        _is_flat_single_operator_generator(list(pipeline)) or _is_constrained_operator_generator(list(pipeline)) or _is_unconstrained_operator_generator(list(pipeline))
    ):
        try:
            return _run_native_operator_generation(
                list(pipeline),
                spectro,
                dataset_arg,
                cli,
                venv_python or sys.executable,
                base_dir / "native_op",
                metric,
                task_type,
                cv_pool,
                excluded,
                tags_by_sample,
                dataset_pickle=host_pickle,
                config_name=config_name,
                variant_config_names=variant_config_names,
                random_state=random_state,
                refit=refit,
                refit_top_k=refit_top_k,
            )
        except _OperatorLoweringUnsupported as exc:
            if refit_top_k > 1:
                raise DagMlUnsupported("refit top_k>1 requires a natively lowered operator sweep") from None
            from nirs4all.core.logging import get_logger

            get_logger(__name__).info("DAG-ML will evaluate expanded configurations separately: %s", exc)

    if refit_top_k > 1:
        raise DagMlUnsupported("refit top_k>1 requires a natively lowered operator sweep")

    variants = _restore_networks(_expand_operator_generators(configurations or list(pipeline)), pipeline)
    return _run_operator_variants(
        variants, spectro, dataset_arg, cli, venv_python or sys.executable,
        base_dir, metric, task_type, config_name, variant_config_names or [], is_classification,
        cv_pool=cv_pool, excluded=excluded, tags_by_sample=tags_by_sample,
        dataset_pickle=host_pickle, random_state=random_state, refit=refit,
    )
