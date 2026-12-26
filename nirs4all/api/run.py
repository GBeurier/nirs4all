"""
Module-level run() function for nirs4all.

This module provides the primary entry point for training ML pipelines on NIRS data.
Select a Core or general DAG campaign at the public boundary.

Example:
    >>> import nirs4all
    >>> result = nirs4all.run(
    ...     pipeline=[MinMaxScaler(), PLSRegression(10)],
    ...     dataset="sample_data/regression",
    ...     verbose=1
    ... )
    >>> print(f"Best RMSE: {result.best_rmse:.4f}")
"""

import functools
import inspect
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ParamSpec, TypeAlias, TypeVar, Union, cast

import numpy as np

from nirs4all.core.logging import get_logger
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline import PipelineConfigs
from nirs4all.pipeline.engine import (
    resolve_engine,
)
from nirs4all.pipeline.random_state import default_run_generators, init_global_random_state
from nirs4all.workspace import get_active_workspace

from .result import RunResult
from .session import Session

logger = get_logger(__name__)

if TYPE_CHECKING:
    from nirs4all_io import DataProvider, MultimodalDataset

    from .tuning import TunedSingleEstimatorConformalResult

P = ParamSpec("P")
R = TypeVar("R")


class _RunOptionDefault:
    """Distinguish omitted options from explicit False/None in shared Sessions."""

    def __init__(self, displayed_default: Any) -> None:
        self.displayed_default = displayed_default

    def __repr__(self) -> str:
        return repr(self.displayed_default)


_RUN_DEFAULT_VERBOSE: Any = _RunOptionDefault(1)
_RUN_DEFAULT_TRUE: Any = _RunOptionDefault(True)
_RUN_DEFAULT_FALSE: Any = _RunOptionDefault(False)
_RUN_DEFAULT_NONE: Any = _RunOptionDefault(None)
_RUN_DEFAULT_NAMING: Any = _RunOptionDefault("nirs")
_RUN_DEFAULT_SAVE_CHARTS: Any = _RunOptionDefault(True)


def _session_run_option(session: Session | None, key: str, value: Any, default: Any) -> Any:
    if not isinstance(value, _RunOptionDefault):
        return value
    return session._runner_kwargs.get(key, default) if isinstance(session, Session) else default

# Type aliases for a single pipeline or dataset (not lists)
SinglePipelineSpec: TypeAlias = (
    list[Any]  # List of steps (most common)
    | dict[str, Any]  # Dict configuration
    | str  # Path to YAML/JSON config
    | Path  # Path to config file
    | PipelineConfigs  # Backward compat: existing PipelineConfigs
)

SingleDatasetSpec: TypeAlias = Union[
    str  # Path to data folder
    | Path  # Path to data folder
    | np.ndarray  # X array (y inferred or None)
    | tuple[np.ndarray, ...]  # (X,) or (X, y) or (X, y, metadata)
    | tuple[np.ndarray, np.ndarray, dict[str, Any]]  # explicit row partitions
    | dict[str, Any]  # Dict with X, y, metadata keys
    | SpectroDataset  # Direct SpectroDataset instance
    | DatasetConfigs,  # Backward compat: existing DatasetConfigs
    "MultimodalDataset",  # Named raw modalities owned by IO
    "DataProvider",  # Finite run-scoped data generation
]

# Type aliases that also support lists for batch execution
PipelineSpec: TypeAlias = (
    SinglePipelineSpec | list[SinglePipelineSpec]  # List of pipelines for batch execution
)

DatasetSpec: TypeAlias = (
    SingleDatasetSpec | list[SingleDatasetSpec]  # List of datasets for batch execution
)

def _is_pipeline_wrapper_dict(obj: Any) -> bool:
    """Return True for dicts that wrap a full pipeline definition."""
    return isinstance(obj, dict) and any(key in obj for key in ("pipeline", "steps"))


def _is_component_path(text: str) -> bool:
    """Return True for the dotted import path of a component, False for a file or a YAML text."""
    parts = text.split(".")
    return len(parts) > 1 and all(part.isidentifier() for part in parts) and parts[-1].lower() not in {"json", "yaml", "yml"}


def _is_batch_pipeline_list(pipeline: list[Any]) -> bool:
    """Return True only when every outer item is clearly a full pipeline spec.

    This prevents nested canonical steps such as ``[[...], {...}]`` from being
    misread as a batch of pipelines when they are actually one pipeline with a
    nested list step followed by ordinary steps.
    """
    if not pipeline:
        return False

    saw_pipeline_spec = False
    for item in pipeline:
        if isinstance(item, str) and _is_component_path(item):
            return False  # "sklearn.linear_model.Ridge" is a step, not a pipeline file
        if isinstance(item, (PipelineConfigs, str, Path)):
            saw_pipeline_spec = True
            continue
        if isinstance(item, list):
            saw_pipeline_spec = True
            continue
        if _is_pipeline_wrapper_dict(item):
            saw_pipeline_spec = True
            continue
        if isinstance(item, dict) or _looks_like_step(item):
            return False
        return False

    return saw_pipeline_spec


def _is_single_pipeline(pipeline: Any) -> bool:
    """Check if pipeline is a single pipeline definition (not a list of pipelines).

    A single pipeline can be:
    - A PipelineConfigs object
    - A dict (configuration)
    - A str/Path (config file path)
    - A list of steps where steps are NOT themselves lists of steps

    A list of pipelines would be:
    - A list where elements are themselves lists of steps (each inner list is a pipeline)
    """
    if isinstance(pipeline, (PipelineConfigs, dict, str, Path)):
        return True

    if isinstance(pipeline, list):
        if len(pipeline) == 0:
            return True  # Empty list treated as single empty pipeline
        return not _is_batch_pipeline_list(pipeline)

    return True


def _looks_like_step(obj: Any) -> bool:
    """Check if an object looks like a pipeline step.

    Steps can be:
    - sklearn-like objects (have fit/transform/predict methods)
    - Class objects (types)
    - Dicts with step configuration keys
    - None (no-op step)
    """
    if obj is None:
        return True
    if isinstance(obj, type):
        return True  # It's a class
    if isinstance(obj, dict):
        return True
    # Check if it's an instance with sklearn-like interface
    if hasattr(obj, "fit") or hasattr(obj, "transform") or hasattr(obj, "predict"):
        return True
    # Check for nirs4all transforms
    return bool(hasattr(obj, "__class__") and obj.__class__.__module__.startswith("nirs4all"))


def _is_single_dataset(dataset: Any) -> bool:
    """Check if dataset is a single dataset definition (not a list of datasets).

    A single dataset can be:
    - A DatasetConfigs object
    - A SpectroDataset instance
    - A str/Path (data folder path)
    - A numpy array
    - A tuple of arrays (X, y, ...)
    - A dict with X, y keys

    A list of datasets would be:
    - A list where each element is a dataset spec (str, SpectroDataset, dict, array, tuple)
    """
    if isinstance(dataset, (DatasetConfigs, SpectroDataset, str, Path, np.ndarray, tuple)):
        return True

    if isinstance(dataset, dict):
        # A dict could be a dataset config or data dict
        # If it has 'X' or 'features' key, it's a data dict (single dataset)
        # Otherwise it could be a DatasetConfigs-like dict
        return True

    if isinstance(dataset, list):
        if len(dataset) == 0:
            return True  # Empty list treated as single empty dataset

        first = dataset[0]

        # List of SpectroDataset is treated as multi-dataset (handled specially by orchestrator)
        if isinstance(first, SpectroDataset):
            return False

        # List of paths/strings -> multi-dataset
        if isinstance(first, (str, Path)):
            return False

        # List of dicts where each dict is a dataset config -> multi-dataset
        if isinstance(first, dict):
            return False

        # List of arrays or tuples -> multi-dataset
        return not isinstance(first, (np.ndarray, tuple))

    return True


def _normalize_to_list(spec: Any, is_single_fn) -> list[Any]:
    """Normalize a spec (pipeline or dataset) to a list of specs.

    If it's a single spec, wrap it in a list.
    If it's already a list of specs, return as-is.
    """
    if is_single_fn(spec):
        return [spec]
    else:
        return list(spec)


def _run_strict_product(
    pipeline: PipelineSpec,
    dataset: DatasetSpec,
    *,
    engine: str | None,
    allow_fallback: bool,
    **run_kwargs: Any,
) -> "RunResult | TunedSingleEstimatorConformalResult":
    """Run a product-owned request after a fail-closed engine preflight.

    This private boundary deliberately does not extend the frozen public
    :func:`run` signature.  Studio passes its closed request here so direct,
    ambient, dual-oracle, and fallback legacy paths are rejected before
    :func:`run` can prepare a session, inspect inputs or write results.

    Raises:
        ExecutionProfileError: If the request could execute legacy code.
    """
    selected_engine = resolve_engine(engine, execution_profile="strict", allow_fallback=allow_fallback)
    return run(
        pipeline,
        dataset,
        engine=selected_engine,
        allow_fallback=allow_fallback,
        **run_kwargs,
    )


def _with_default_seed(function: Callable[P, R]) -> Callable[P, R]:
    """Run without random_state on the default seed, and leave the global generators of the caller unchanged."""

    @functools.wraps(function)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        session = cast("Session | None", kwargs.get("session"))
        seed = _session_run_option(session, "random_state", kwargs.get("random_state", _RUN_DEFAULT_NONE), None)
        with default_run_generators(seed is None):
            return function(*args, **kwargs)

    return wrapper


@_with_default_seed
def run(
    pipeline: PipelineSpec,
    dataset: DatasetSpec,
    *,
    name: str = "",
    session: Session | None = None,
    # Common runner options (shortcuts for most-used parameters)
    verbose: int = _RUN_DEFAULT_VERBOSE,
    save_artifacts: bool = _RUN_DEFAULT_TRUE,
    save_charts: bool | None = _RUN_DEFAULT_SAVE_CHARTS,
    plots_visible: bool = _RUN_DEFAULT_FALSE,
    random_state: int | None = _RUN_DEFAULT_NONE,
    refit: bool | dict[str, Any] | list[dict[str, Any]] | None = _RUN_DEFAULT_TRUE,
    cache: Any | None = _RUN_DEFAULT_NONE,
    project: str | None = _RUN_DEFAULT_NONE,
    report_naming: str = _RUN_DEFAULT_NAMING,
    engine: str | None = None,
    native_profile: str | None = None,
    tuning: Any | None = None,
    calibration: Any | None = None,
    terminal_predict: Mapping[str, Any] | None = None,
    results_path: str | Path | None = None,
    allow_fallback: bool = False,
    **runner_kwargs: Any,
) -> "RunResult | TunedSingleEstimatorConformalResult":
    """Execute a training pipeline on a dataset.

    This is the primary entry point for training ML pipelines on NIRS data.

    Args:
        pipeline: Pipeline definition. Can be:
            - List of steps (most common): ``[MinMaxScaler(), PLSRegression(10)]``
            - Dict with steps: ``{"steps": [...], "name": "my_pipeline"}``
              or the public wrapper alias ``{"pipeline": [...], "name": "my_pipeline"}``
            - Path to YAML/JSON config file: ``"configs/my_pipeline.yaml"``
            - PipelineConfigs object (backward compatibility)
            - **List of pipelines**: ``[pipeline1, pipeline2, ...]`` - each
              pipeline is executed independently (cartesian product with datasets)

        dataset: Dataset definition. Can be:
            - Path to data folder: ``"sample_data/regression"``
            - Numpy arrays: ``(X, y)`` or ``X`` alone
            - Dict with arrays: ``{"X": X, "y": y, "metadata": meta}``
            - SpectroDataset instance
            - IO DataProvider: PLAN executes once before cross-validation.
              A ``generate_view`` callback can then provide attested raw
              train/validation/refit views for supported splitters and concrete
              model or per-source branch shapes. This bounded DAG-ML profile
              requires ``refit=True`` and ``save_artifacts=False``; it also
              supports N4M random-search tuning and an isolated Python worker.
              See the multimodal data guide for the exact supported shapes.
            - List of SpectroDataset instances (multi-dataset)
            - DatasetConfigs object (backward compatibility)
            - **List of datasets**: ``[dataset1, dataset2, ...]`` - each
              dataset is used with each pipeline (cartesian product)

        name: Optional pipeline name for identification and logging.
            If not provided, a name will be generated.

        session: Optional Session object for resource reuse across multiple
            runs. When provided, shares workspace and configuration.
            Omitted runner shortcuts inherit the Session's configuration;
            explicit values (including False or None) override it.

        verbose: Verbosity level (0=quiet, 1=info, 2=debug, 3=trace).
            Default: 1

        save_artifacts: Whether to save binary artifacts (models, transformers).
            Default: True

        save_charts: Whether to save charts and visual outputs. When omitted,
            defaults to False for portable native execution and True for the
            general DAG-ML execution path.

        plots_visible: Whether to display plots interactively.
            Default: False

        random_state: Random seed of the run. Pass it to choose the seed:
            ``np.random.seed(...)`` called before ``run`` has no effect on the run.
            Default: None. The run uses the ``random_state`` of the pipeline definition, or else
            seed 0, so it gives the same results each time. With seed 0 by default, it leaves the
            global Python, NumPy and PyTorch generators of the caller unchanged.
            The archive records the seed, and ``retrain`` uses it.
            Runs in several threads of one process share these generators and are not
            reproducible: start them in separate processes.

        refit: Refit configuration. After cross-validation selects the
            winning pipeline variant(s), retrain on the full training set.
            - ``True`` refits the winner selected using the validation score.
            - ``False`` or ``None`` disables refit.
            - A dictionary or a one-element list can request an explicit
              quota, e.g. ``{"top_k": 2, "ranking": "rmsecv"}`` on supported
              sweeps. This uses the pooled out-of-fold score. Custom metrics,
              multiple criteria and mean-fold ranking are unsupported.

        cache: Leave unset. DAG-ML refuses historical StepCache configurations.

        project: Optional string label stored with the run. Use
            ``workspace_path`` to select the workspace directory.

        report_naming: Naming convention for metrics in reports and summaries.
            - ``"nirs"`` (default): Chemometrics terminology (RMSECV, RMSEP, etc.)
            - ``"ml"``: Machine learning terminology (CV_Score, Test_Score, etc.)
            - ``"auto"``: Auto-detect based on context (defaults to "nirs")
            Affects the name of the score in the last line that a run prints.

        engine: Execution backend selector. Without an explicit argument or ``N4A_ENGINE``,
            capabilities are checked before execution: portable Methods Archive V2 requests use
            ``"native"``; general Python requests use ``"dag-ml"``. An explicit ``"native"`` is
            strict and never retries through another engine. ``result.execution_engine`` reports
            the actual backend. Retired selectors and fallback requests are refused
            before training. Core catalog recipes use ``steps`` and ``candidates`` with a
            ``nirs4all.dataset.v1`` package. Their result exposes the Core record and
            identified prediction replay through ``predict(X, sample_ids=...)``.

        native_profile: Explicit closed native profile. ``"n4m.pls_role_pipeline.v1"``
            supports PLS ``scale`` and ``n_components`` controls for train/REFIT,
            and the model step's native ``finetune_params``. Requires an explicit
            standalone ``engine="native"`` run. Omitting it preserves the
            historical portable PLS and general DAG profiles.
            ``"nirs4all.n4a.container.v1"`` produces a canonical Core ``.n4a``
            container through Core's single fit (native recipe plus ``dataset=<IO record
            path or bytes>`` and ``source_id=<id>``); ``random_state``,
            tuning, calibration, sessions and ``workspace_path`` are refused, and
            ``result.export`` only writes the already sealed bytes.

        tuning: Typed native tuning specification for the currently supported
            DAG-ML subset. With ``engine="dag-ml"``, this supports explicit
            array datasets, a single estimator or linear sklearn-like
            transformer→estimator chain, Optuna/n4m-compatible ``space``,
            required ``score_data`` for objective scoring, optional
            ``winner`` projection, workspace persistence/resume, and optional
            conformal ``calibration``. Broader DAG branch/merge graphs,
            dataset loaders, arbitrary structural model selection and legacy
            execution remain fail-closed. Deterministic model-local
            ``finetune_params`` grids are still the native path for the older
            graph-generation subset.

        calibration: Optional top-level conformal calibration payload for the
            currently supported native tuning subset. This is equivalent to
            ``tuning["calibration"]`` and requires ``run(tuning=..., engine="dag-ml")``.
            Calibration evidence is derived from ``tuning["winner"]``; arbitrary
            payloads that supply their own ``calibration_data`` remain
            fail-closed.

        results_path: Native results output root (dag-ml engine only, P3 Slice 2b-i; OFF by default).
            When given, the dag-ml run ADDITIONALLY writes a native results directory
            ``<results_path>/<run_id>/`` (``manifest.json`` + the verbatim ``score_set.json`` +
            ``predictions.parquet``); ``$N4A_NATIVE_RESULTS`` enables it env-only, defaulting to
            ``./nirs4all_results/<run_id>/``. ``None`` + unset env → nothing is written and the run is
            behaviorally identical to today. The legacy SQLite+Parquet+joblib workspace is untouched;
            an explicit ``results_path`` is threaded as a named ``run()`` parameter (not a runner_kwarg),
            so it bypasses the dag-ml runner_kwarg allowlist.

        allow_fallback: Frozen compatibility parameter. ``False`` is required for native engines;
            ``True`` is rejected before input inspection.

        **runner_kwargs: Additional options accepted by the selected controller:
            - workspace_path: Workspace root directory as a string or Path
            - retain_inputs: Set to ``True`` to keep the physical input rows of a
              supported Python host run in the workspace. Defaults to ``False``.
              The retained data travel with workspace snapshots. This setting
              is independent of retaining fitted state with ``save_artifacts``.
            - continue_on_error: The general DAG-ML run accepts ``False`` as its default
              fail-fast behavior. ``True`` is rejected. Specialized profiles have separate options.
            - show_spinner, show_progress_bar: Only ``False`` is accepted. A run shows neither.
              For a log file or another log format, call
              ``nirs4all.core.logging.configure_logging`` before the run.
            - n_jobs: Number of workers of the cross-validation, and -1 for one per processor. Each
              worker is a thread for the methods of ``n4m``, with a Python process for the operators
              of Python. The scores do not depend on it.
            - checkpoint: Path of a file that keeps each finished fold. The same call with the same
              file goes on after a stop, and gives the result of a run without a stop. Another
              recipe, seed, dataset or library version is refused. A change inside your own
              classes is not seen: use a new file then.
            - progress: A function that receives each finished task as a dictionary, with ``node_id``,
              ``phase``, ``variant_id``, ``fold_id``, ``folds_done`` and ``folds_total``. An error
              that it raises stops the run.
            - max_generation_count: Max pipeline combinations (for generators)

    Returns:
        RunResult containing:
            - predictions: Predictions object with all pipeline results
            - per_dataset: Dictionary with per-dataset execution details
            - best: Best prediction entry (convenience accessor)
            - best_score: Best model's primary test score
            - best_rmse, best_r2, best_accuracy: Score shortcuts

        Use ``result.top(n=5)`` to get top N predictions, or
        ``result.export("path.n4a")`` to export the best model. Results
        trained from generated views cannot yet export a replayable model.
        When ``run(tuning=..., calibration=...)`` or nested
        ``tuning["calibration"]`` is supplied, returns a
        ``TunedSingleEstimatorConformalResult`` containing both the tuned
        ``run`` result and the calibrated conformal ``calibrated`` result.

    Raises:
        ValueError: If pipeline or dataset format is invalid.
        FileNotFoundError: If pipeline config or dataset path doesn't exist.

    Examples:
        Simple usage with list of steps:

        >>> import nirs4all
        >>> from sklearn.preprocessing import MinMaxScaler
        >>> from sklearn.cross_decomposition import PLSRegression
        >>>
        >>> result = nirs4all.run(
        ...     pipeline=[MinMaxScaler(), PLSRegression(10)],
        ...     dataset="sample_data/regression",
        ...     verbose=1
        ... )
        >>> print(f"Best RMSE: {result.best_rmse:.4f}")

        With cross-validation and multiple models:

        >>> from sklearn.model_selection import ShuffleSplit
        >>>
        >>> result = nirs4all.run(
        ...     pipeline=[
        ...         MinMaxScaler(),
        ...         ShuffleSplit(n_splits=3),
        ...         {"model": PLSRegression(10)}
        ...     ],
        ...     dataset="sample_data/regression",
        ...     name="PLS_experiment",
        ...     verbose=2,
        ...     save_artifacts=True
        ... )

        Multiple pipelines executed independently:

        >>> pipeline_pls = [MinMaxScaler(), PLSRegression(10)]
        >>> pipeline_rf = [StandardScaler(), RandomForestRegressor()]
        >>>
        >>> result = nirs4all.run(
        ...     pipeline=[pipeline_pls, pipeline_rf],  # Two independent pipelines
        ...     dataset="sample_data/regression",
        ...     verbose=1
        ... )
        >>> print(f"Total prediction rows: {result.num_predictions}")

        Cartesian product of pipelines × datasets:

        >>> pipelines = [pipeline1, pipeline2, pipeline3]
        >>> datasets = [dataset_a, dataset_b]
        >>>
        >>> # Runs 6 combinations: p1×da, p1×db, p2×da, p2×db, p3×da, p3×db
        >>> result = nirs4all.run(
        ...     pipeline=pipelines,
        ...     dataset=datasets,
        ...     verbose=1
        ... )

        Using a session for multiple runs:

        >>> with nirs4all.session(verbose=1) as s:
        ...     r1 = nirs4all.run(pipeline1, data, session=s)
        ...     r2 = nirs4all.run(pipeline2, data, session=s)
        ...     print(f"Pipeline 1: {r1.best_score:.4f}")
        ...     print(f"Pipeline 2: {r2.best_score:.4f}")

        Export the best model:

        >>> result = nirs4all.run(pipeline, dataset)
        >>> result.export("exports/best_model.n4a")

    See Also:
        - :func:`nirs4all.predict`: Make predictions with a trained model
        - :func:`nirs4all.explain`: Generate SHAP explanations
        - :func:`nirs4all.session`: Create execution session for resource reuse
    """

    from nirs4all.operators._removed_names import use_n4m

    from .catalog import is_catalog_recipe
    from .run_selection import select_run_engine

    pipeline = use_n4m(pipeline)
    project = _session_run_option(session, "project", project, None)
    if project is not None and not isinstance(project, str):
        raise TypeError("project must be a string run label or None; use workspace_path for a workspace directory")

    catalog_request = native_profile is None and is_catalog_recipe(pipeline)
    if catalog_request or native_profile is not None:
        resolve_engine(engine, allow_fallback=allow_fallback)

    # A serialized native recipe is loaded strictly: root parameters and generators are refused, never dropped.
    # The canonical .n4a profile hands its recipe to Core unchanged, and a native session owns its exact pipeline.
    if (
        not catalog_request
        and engine == "native"
        and native_profile != "nirs4all.n4a.container.v1"
        and (isinstance(pipeline, (str, Path)) or (isinstance(pipeline, Mapping) and not {"pipeline", "steps"}.isdisjoint(pipeline)) or PipelineConfigs.is_serialized_steps(pipeline))
    ):
        from .native_session import NativeMethodsSession

        if not isinstance(session, NativeMethodsSession):
            pipeline = PipelineConfigs.load_native_steps(pipeline)

    # Resolve the shared Session defaults before capability selection. Explicit
    # False and None retain their public meaning and override configuration.
    verbose = _session_run_option(session, "verbose", verbose, 1)
    save_artifacts = _session_run_option(session, "save_artifacts", save_artifacts, True)
    save_charts = _session_run_option(session, "save_charts", save_charts, None)
    plots_visible = _session_run_option(session, "plots_visible", plots_visible, False)
    random_state = _session_run_option(session, "random_state", random_state, None)
    if random_state is None:
        random_state = pipeline.random_state if isinstance(pipeline, PipelineConfigs) else PipelineConfigs._extract_random_state(pipeline)
    refit = _session_run_option(session, "refit", refit, True)
    cache = _session_run_option(session, "cache", cache, None)
    report_naming = _session_run_option(session, "report_naming", report_naming, "nirs")
    if isinstance(session, Session):
        public_keys = {"verbose", "save_artifacts", "save_charts", "plots_visible", "random_state", "refit", "cache", "project", "report_naming", "engine", "tuning", "calibration", "results_path"}
        runner_kwargs = {**{key: value for key, value in session._runner_kwargs.items() if key not in public_keys}, **runner_kwargs}

    if catalog_request:
        from .catalog import CatalogSession

        if resolve_engine(engine) != "native":
            raise ValueError("Core catalog recipes require the native engine")
        if not isinstance(dataset, Mapping):
            raise TypeError("Core catalog recipes require an IO dataset package")
        if (
            any(value is not None for value in (tuning, calibration, terminal_predict, results_path, session, cache, project, random_state))
            or refit is not True
            or save_charts
            or plots_visible
            or report_naming != "nirs"
            or save_artifacts is not True
        ):
            raise ValueError("Declare the training, split and output policy in the Core catalog recipe")
        catalog = CatalogSession(cast(Mapping[str, Any], pipeline), name=name, source_id=runner_kwargs.pop("source_id", "spectra"), methods_library_path=runner_kwargs.pop("methods_library_path", None))
        return cast(RunResult, catalog.run(dataset, **runner_kwargs))

    if native_profile is not None:
        from .native_n4a import CANONICAL_N4A_NATIVE_PROFILE

        if native_profile == CANONICAL_N4A_NATIVE_PROFILE:
            if engine != "native":
                raise ValueError("native_profile requires explicit engine='native'")
            if allow_fallback:
                raise ValueError("native_profile requires a standalone native run without fallback")
            if save_charts is not None and type(save_charts) is not bool:
                raise TypeError("save_charts must be a bool or None")
            from .native_n4a import run_native_n4a

            return run_native_n4a(
                pipeline, dataset, name=name, verbose=verbose, save_artifacts=save_artifacts,
                save_charts=bool(save_charts), plots_visible=plots_visible, random_state=random_state,
                refit=refit, cache=cache, project=project, report_naming=report_naming,
                results_path=results_path, session=session, tuning=tuning, calibration=calibration,
                terminal_predict=terminal_predict, runner_kwargs=runner_kwargs,
            )

        from nirs4all.pipeline.dagml.native_pls_phase_controls import NATIVE_PLS_PHASE_PROFILE

        if native_profile != NATIVE_PLS_PHASE_PROFILE:
            raise ValueError(f"unsupported native_profile: {native_profile!r}")
        if engine != "native":
            raise ValueError("native_profile requires explicit engine='native'")
        if allow_fallback or session is not None:
            raise ValueError("native_profile requires a standalone native run without fallback")
        if save_charts is not None and type(save_charts) is not bool:
            raise TypeError("save_charts must be a bool or None")
        if tuning is not None or calibration is not None or terminal_predict is not None:
            raise NotImplementedError("native PLS phase controls use the model's finetune_params; run-level tuning/calibration/terminal_predict are unsupported")
        from .native_archive_training import run_native_methods_archive

        return run_native_methods_archive(
            pipeline, dataset, name=name, verbose=verbose,
            save_artifacts=save_artifacts, save_charts=False if save_charts is None else save_charts,
            plots_visible=plots_visible, random_state=random_state, refit=refit,
            cache=cache, project=project, report_naming=report_naming,
            results_path=results_path, runner_kwargs=runner_kwargs, native_profile=native_profile,
        )

    selected_engine = select_run_engine(
        engine, pipeline, dataset, allow_fallback=allow_fallback, session=session,
        save_artifacts=save_artifacts, save_charts=save_charts, plots_visible=plots_visible,
        random_state=random_state, refit=refit, cache=cache, project=project,
        report_naming=report_naming, tuning=tuning, calibration=calibration,
        results_path=results_path, runner_kwargs=runner_kwargs,
    )
    if save_charts is None:
        save_charts = selected_engine != "native"
    elif not isinstance(save_charts, bool):
        raise TypeError("save_charts must be a bool or None")
    if selected_engine == "native" and isinstance(session, Session):
        session._prepare_native_run()
    if terminal_predict is not None and selected_engine != "native":
        raise ValueError("terminal_predict is available only with engine='native'")

    if selected_engine == "dag-ml":
        from .core_run import UnsupportedRecipe, run_on_core

        options = {"tuning": tuning, "calibration": calibration, "terminal_predict": terminal_predict, "results_path": results_path, "project": project, "session": session, **runner_kwargs}
        workspace = options.pop("workspace_path", None) or get_active_workspace()
        try:
            return cast(RunResult, run_on_core(
                [pipeline] if tuning is not None else _normalize_to_list(pipeline, _is_single_pipeline),
                [dataset] if tuning is not None else _normalize_to_list(dataset, _is_single_dataset), options,
                name=name, random_state=random_state, refit=refit, charts=save_charts is not False or plots_visible, visible=plots_visible,
                workspace=Path(workspace) if save_artifacts else None,
            ))
        except UnsupportedRecipe as refusal:
            logger.debug(f"The Python engine runs this request, because Core does not yet: {refusal}")

    from nirs4all.pipeline.dagml.data_provider import prepare_data_provider

    dataset = prepare_data_provider(
        dataset, engine=selected_engine, should_stop=runner_kwargs.get("should_stop"),
        pipeline=pipeline, refit=refit, tuning=tuning, calibration=calibration,
        terminal_predict=terminal_predict, save_artifacts=save_artifacts,
        project=project, runner_kwargs=runner_kwargs, session=session,
        random_state=random_state,
    )

    # Keep main's published extended Methods lane alongside the V1 Core-archive minimum. The latter
    # remains the default for plain portable PLS requests; only capabilities it does not represent
    # (nested PLS→Ridge, controller-owned tuning/calibration, terminal predict, native sessions) enter
    # the richer lane. Both paths are strict and callback-free.
    from .native_session import NativeMethodsSession

    native_methods_session = isinstance(session, NativeMethodsSession)
    native_stacking = False
    if selected_engine == "native" and isinstance(pipeline, list):
        from nirs4all.pipeline.dagml.detect import _detect_stacking_branch

        native_stacking = _detect_stacking_branch(pipeline) is not None
    if selected_engine == "native" and (
        native_methods_session
        or native_stacking
        or terminal_predict is not None
        or tuning is not None
        or calibration is not None
    ):
        if not isinstance(pipeline, list):
            raise TypeError("engine='native' requires a list pipeline")
        if not isinstance(dataset, Mapping):
            raise TypeError("engine='native' requires an explicit mapping dataset")
        if native_methods_session:
            assert isinstance(session, NativeMethodsSession)
            if terminal_predict is not None or tuning is not None or calibration is not None:
                raise NotImplementedError(
                    "native sessions cannot combine run-local terminal prediction, tuning, or calibration"
                )
            if pipeline is not session.pipeline:
                raise ValueError("engine='native' run() requires the session's exact pipeline object")
            if random_state is not None and random_state != session.random_state:
                raise ValueError("engine='native' run() random_state must match the NativeMethodsSession")
            return session.run(dataset)

        from .native_training import run_native_methods

        return run_native_methods(
            pipeline,
            dataset,
            name=name,
            save_artifacts=save_artifacts,
            save_charts=save_charts,
            plots_visible=plots_visible,
            random_state=random_state,
            refit=refit if isinstance(refit, bool) or refit is None else None,
            cache=cache,
            project=project,
            report_naming=report_naming,
            results_path=results_path,
            runner_kwargs=runner_kwargs,
            tuning=tuning,
            calibration=calibration,
            terminal_predict=terminal_predict,
        )
    if native_methods_session:
        raise ValueError("NativeMethodsSession requires engine='native'; it never falls back to another engine")

    if calibration is not None:
        if tuning is None:
            raise NotImplementedError("run(calibration=...) currently requires run(tuning=..., engine='dag-ml') with an explicit tuning.winner")
        tuning = _coerce_public_tuning_payload(tuning)
        if not isinstance(tuning, Mapping):
            raise TypeError("run(tuning=...) must be a mapping when run(calibration=...) is supplied")
        if tuning.get("calibration") is not None:
            raise ValueError("provide conformal calibration either as run(calibration=...) or tuning.calibration, not both")
        tuning = dict(tuning)
        tuning["calibration"] = _coerce_public_runtime_payload(calibration)

    if tuning is not None:
        tuning = _coerce_public_tuning_payload(tuning)
        from nirs4all.pipeline.dagml.structural_tuning import is_structural_tuning_pipeline, run_structural_tuning

        if is_structural_tuning_pipeline(pipeline):
            if calibration is not None:
                raise ValueError("structural tuning does not support calibration")
            return cast(RunResult, run_structural_tuning(pipeline, dataset, tuning, run_options={
                **runner_kwargs, "name": name, "verbose": verbose, "save_artifacts": save_artifacts,
                "save_charts": save_charts, "plots_visible": plots_visible, "random_state": random_state,
                "refit": refit, "cache": cache, "project": project, "report_naming": report_naming,
                "results_path": results_path, "session": session,
            }))
        import nirs4all_io

        if isinstance(dataset, getattr(nirs4all_io, "MultimodalDataset", ())):
            from nirs4all.pipeline.dagml.multimodal_tuning import run_multimodal_tuning

            if session is not None or calibration is not None:
                raise ValueError("multimodal tuning currently requires a standalone run without calibration")
            tuning_run_options = {
                **runner_kwargs, "name": name, "verbose": verbose, "save_artifacts": save_artifacts,
                "save_charts": save_charts, "plots_visible": plots_visible, "random_state": random_state,
                "refit": refit, "cache": cache, "project": project, "report_naming": report_naming,
                "results_path": results_path,
            }
            if getattr(dataset, "_generated_view_store", None) is not None:
                from nirs4all.pipeline.dagml.in_process_runner import in_process_enabled

                if not in_process_enabled():
                    from nirs4all.pipeline.dagml.generated_hpo_subprocess import run_generated_hpo_subprocess

                    return cast(RunResult, run_generated_hpo_subprocess(
                        pipeline, dataset, tuning, run_options=tuning_run_options,
                    ))
            return cast(RunResult, run_multimodal_tuning(
                pipeline, dataset, tuning, run_options=tuning_run_options,
            ))
        if random_state is not None:
            init_global_random_state(random_state)
        return _run_single_estimator_tuning_subset(
            pipeline,
            dataset,
            tuning,
            name=name,
            runner_kwargs=runner_kwargs,
        )

    if selected_engine == "native":
        from .native_archive_training import run_native_methods_archive

        return cast(
            RunResult,
            run_native_methods_archive(
                pipeline,
                dataset,
                name=name,
                verbose=verbose,
                save_artifacts=save_artifacts,
                save_charts=save_charts,
                plots_visible=plots_visible,
                random_state=random_state,
                refit=refit,
                cache=cache,
                project=project,
                report_naming=report_naming,
                results_path=results_path,
                session=session,
                runner_kwargs=runner_kwargs,
            ),
        )

    # The general DAG profile was selected before execution. Capability and
    # availability errors become typed errors; ordinary operator failures
    # propagate untouched. Neither case reruns work on the legacy engine.
    if selected_engine == "dag-ml":
        import dag_ml

        from nirs4all.pipeline.dagml.errors import DagMlUnavailable, DagMlUnsupported
        from nirs4all.pipeline.dagml.methods_classification import NO_PROBABILITIES_OF_SEVERAL_TARGETS, PROBABILITIES_NOT_STORED
        from nirs4all.pipeline.dagml.public_batch import run_dagml_public
        from nirs4all.pipeline.dagml.rt import RtError

        def _native_error(exc: Exception) -> RunResult:
            """Map a native capability/backend refusal to the public typed error envelope."""
            rt_error = RtError.from_dagml_error(exc, verb="run")
            raise rt_error from exc

        PROBABILITIES_NOT_STORED.set(False)
        try:
            # Forward public options explicitly. The DAG boundary validates
            # unsupported capabilities before execution; failures never retry
            # on legacy. Persistence projects the scored result and captured
            # fitted artifacts, not a second training run during export.
            result = run_dagml_public(
                pipeline,
                dataset,
                name=name,
                random_state=random_state,
                refit=refit,
                project=project,
                session=session,
                cache=cache,
                runner_kwargs=runner_kwargs,
                save_charts=save_charts,
                plots_visible=plots_visible,
                results_path=results_path,
                verbose=verbose,
                save_artifacts=save_artifacts,
                report_naming=report_naming,
            )
            if PROBABILITIES_NOT_STORED.get():
                warnings.warn(NO_PROBABILITIES_OF_SEVERAL_TARGETS, UserWarning, stacklevel=3)
            return result
        except DagMlUnavailable as e:
            return _native_error(e)
        except (DagMlUnsupported, NotImplementedError, dag_ml.DagMlValidationError) as e:
            return _native_error(e)

    raise AssertionError(f"unhandled execution engine {selected_engine!r}")


# Keep the frozen introspection contract while using omission sentinels inside
# the call implementation. Outside a configured Session these are exactly the
# effective defaults; explicit arguments always override Session configuration.
run.__signature__ = inspect.signature(run).replace(parameters=[  # type: ignore[attr-defined]
    parameter.replace(
        default=parameter.default.displayed_default,
        annotation=bool if parameter.name == "save_charts" else parameter.annotation,
    )
    if isinstance(parameter.default, _RunOptionDefault) else parameter
    for parameter in inspect.signature(run).parameters.values()
])


def _run_single_estimator_tuning_subset(
    pipeline: Any,
    dataset: Any,
    tuning: Any,
    *,
    name: str,
    runner_kwargs: dict[str, Any],
) -> RunResult:
    """Run the currently supported public ``run(tuning=...)`` subset.

    The supported subset is intentionally narrow: single-estimator pipeline,
    explicit array dataset, and explicit ``tuning.score_data``. Broader pipeline
    syntax remains fail-closed through ``DagMLTuningNotImplementedError``.
    """

    from nirs4all.api.tuning import tune_single_estimator
    from nirs4all.pipeline.dagml.tuning_contracts import DagMLTuningNotImplementedError, parse_tuning_spec

    tuning_spec_payload = _tuning_spec_payload(tuning)
    tuning_spec = parse_tuning_spec(tuning_spec_payload)
    execution_tuning_spec = tuning_spec
    dataset, tuning = _load_tuning_sources(dataset, tuning)
    (
        X_score,
        y_score,
        score_metric,
        score_sample_ids,
        score_groups,
        score_metadata,
        score_extractor,
    ) = _score_data_for_run(tuning, pipeline)

    X, y, sample_ids, groups, metadata = _raw_array_tuning_dataset(dataset, pipeline)
    from nirs4all.pipeline.dagml.target_missing import missing_target_rows

    if missing_target_rows(y).any():
        raise ValueError(
            "run(tuning=...) requires complete targets; run() without tuning= (including finetune_params) "
            "excludes samples with a missing target from training and scoring and predicts them"
        )
    winner_payload = _optional_mapping_value(tuning, "winner")
    (
        winner_x,
        winner_y_true,
        winner_score,
        winner_metric,
        winner_sample_ids,
        winner_dataset_name,
        winner_model_name,
        winner_task_type,
        winner_metadata,
    ) = _winner_payload_for_run(winner_payload, pipeline)
    workspace_path = runner_kwargs.get("workspace_path")
    workspace_tuning_id = _optional_mapping_single_alias(
        tuning,
        "run(tuning=...).workspace_tuning_id",
        "workspace_tuning_id",
        "tuning_id",
    )
    resume_tuning_result = None
    if tuning_spec.resume:
        if workspace_path is None or not workspace_tuning_id:
            raise ValueError("run(tuning.resume=True) requires workspace_path and tuning.workspace_tuning_id")
        from nirs4all.api.tuning import load_workspace_tuning_result

        try:
            resume_tuning_result = load_workspace_tuning_result(workspace_path, workspace_tuning_id)
        except KeyError as exc:
            raise ValueError(f"run(tuning.resume=True) found no finished search {workspace_tuning_id!r} in {str(workspace_path)!r}. It reuses a finished search and cannot continue "
                             "an interrupted one: run it again without resume and with a new tuning.study_name. finetune_params with storage can continue an interrupted search.") from exc
        execution_tuning_spec = parse_tuning_spec({**tuning_spec_payload, "resume": False})
        if resume_tuning_result.tuning.fingerprint != execution_tuning_spec.fingerprint:
            raise ValueError("workspace tuning result does not match the requested run(tuning=...) contract: resume needs the same settings, n_trials included")
    try:
        result = tune_single_estimator(
            pipeline,
            X,
            y,
            execution_tuning_spec,
            X_score=None if score_extractor is not None else X_score,
            y_score=None if score_extractor is not None else y_score,
            score_extractor=score_extractor,
            score_metric=None if score_extractor is not None else score_metric,
            score_sample_ids=None if score_extractor is not None else score_sample_ids,
            score_groups=None if score_extractor is not None else score_groups,
            score_metadata=None if score_extractor is not None else score_metadata,
            sample_ids=sample_ids,
            groups=groups,
            metadata=metadata,
            workspace_path=workspace_path,
            workspace_name=name,
            workspace_tuning_id=workspace_tuning_id,
            workspace_metadata=_optional_mapping_value(tuning, "workspace_metadata"),
            resume_tuning_result=resume_tuning_result,
            resume_tuning_id=workspace_tuning_id,
            winner_x=winner_x,
            winner_y_true=winner_y_true,
            winner_score=winner_score,
            winner_metric=winner_metric,
            winner_sample_ids=winner_sample_ids,
            winner_dataset_name=winner_dataset_name,
            winner_model_name=winner_model_name,
            winner_task_type=winner_task_type,
            winner_metadata=winner_metadata,
            calibration=_calibration_payload_for_run(tuning, workspace_path=workspace_path, workspace_name=name),
        )
    except (NotImplementedError, TypeError) as exc:
        raise DagMLTuningNotImplementedError(tuning_spec) from exc
    return cast(RunResult, result)


def _tuning_spec_payload(tuning: Any) -> dict[str, Any]:
    from nirs4all.pipeline.dagml.tuning_contracts import SUPPORTED_TUNING_KEYS

    if not isinstance(tuning, dict):
        if not isinstance(tuning, Mapping):
            raise TypeError("run(tuning=...) must be a mapping")
        tuning = dict(tuning)
    allowed_runtime_keys = {
        "calibration",
        "score_data",
        "tuning_id",
        "winner",
        "workspace_metadata",
        "workspace_tuning_id",
    }
    unknown = sorted(set(tuning) - set(SUPPORTED_TUNING_KEYS) - allowed_runtime_keys)
    if unknown:
        raise ValueError(f"run(tuning=...) does not support keys {unknown}")
    return {key: value for key, value in tuning.items() if key in SUPPORTED_TUNING_KEYS}


def _coerce_public_tuning_payload(tuning: Any) -> Any:
    to_dict = getattr(tuning, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return tuning


def _coerce_public_runtime_payload(payload: Any) -> Any:
    to_dict = getattr(payload, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return payload


def _mapping_value(payload: Any, key: str, label: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("run(tuning=...) must be a mapping")
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _load_tuning_sources(dataset: Any, tuning: Any) -> tuple[Any, Any]:
    """Load the datasets of the training, score and winner data once. Score and winner data must hold the training bands."""
    from nirs4all.data.bands import align_new_data, dataset_bands

    def loaded(holder: Any, label: str) -> tuple[Any, SpectroDataset | None]:
        key = next((key for key in ("dataset", "spectro_dataset") if key in holder), None) if isinstance(holder, Mapping) else None
        if key is None:
            return holder, None
        spectro = _coerce_tuning_dataset_source(holder[key], label=label)
        return {**holder, key: spectro}, spectro

    dataset, training = loaded(dataset, "run(tuning=...) SpectroDataset")
    training_bands = None if training is None else dataset_bands(training)
    if isinstance(tuning, Mapping):
        tuning = dict(tuning)
        for key in ("score_data", "winner"):
            holder, spectro = loaded(tuning.get(key), f"run(tuning=...).{key}")
            if spectro is not None:
                tuning[key] = {name: align_new_data(training_bands, spectro) if value is spectro else value for name, value in holder.items()}
    return dataset, tuning


def _score_data_for_run(tuning: Any, pipeline: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    if not isinstance(tuning, Mapping):
        raise TypeError("run(tuning=...) must be a mapping")
    if "score_data" not in tuning:
        raise ValueError("run(tuning=...).score_data must be supplied")
    value = tuning.get("score_data")
    if isinstance(value, tuple | list):
        if len(value) < 2:
            raise ValueError("run(tuning=...).score_data tuple/list must contain (X_score, y_score)")
        if len(value) > 5:
            raise ValueError("run(tuning=...).score_data tuple/list supports at most (X_score, y_score, sample_ids, groups, metadata)")
        return (
            value[0],
            _numbers_for_regressor(value[1], pipeline),
            None,
            value[2] if len(value) > 2 else None,
            value[3] if len(value) > 3 else None,
            value[4] if len(value) > 4 else None,
            None,
        )
    if not isinstance(value, Mapping):
        raise ValueError("run(tuning=...).score_data must be a mapping or tuple/list")
    _validate_score_data_aliases(value)
    if "dataset" in value or "spectro_dataset" in value:
        X_score, y_score, sample_ids, groups, metadata = _spectro_dataset_arrays(
            value,
            pipeline=pipeline,
            label="run(tuning=...).score_data",
            forbid_xy=True,
            identity_label="score",
        )
        score_metric = _optional_mapping_single_alias(value, "run(tuning=...).score_data metric", "metric", "score_metric")
        score_extractor = _score_extractor_for_run(
            value,
            X_score,
            y_score,
            score_metric,
            _optional_mapping_first(tuning, "metric"),
            sample_ids,
            groups,
            metadata,
        )
        return (
            X_score,
            y_score,
            score_metric,
            sample_ids,
            groups,
            metadata,
            score_extractor,
        )
    X_score = _optional_mapping_single_alias(value, "run(tuning=...).score_data features", "X", "X_score")
    y_score = _optional_mapping_single_alias(value, "run(tuning=...).score_data target", "y", "y_score")
    if X_score is None or y_score is None:
        raise ValueError("run(tuning=...).score_data requires X/y or X_score/y_score")
    y_score = _numbers_for_regressor(y_score, pipeline)
    score_metric = _optional_mapping_single_alias(value, "run(tuning=...).score_data metric", "metric", "score_metric")
    score_sample_ids = _optional_mapping_single_alias(
        value,
        "run(tuning=...).score_data sample_ids",
        "sample_ids",
        "score_sample_ids",
        "prediction_sample_ids",
        "physical_sample_ids",
    )
    score_groups = _optional_mapping_single_alias(value, "run(tuning=...).score_data groups", "groups", "score_groups")
    score_metadata = _optional_mapping_single_alias(value, "run(tuning=...).score_data metadata", "metadata", "score_metadata")
    score_extractor = _score_extractor_for_run(
        value,
        X_score,
        y_score,
        score_metric,
        _optional_mapping_first(tuning, "metric"),
        score_sample_ids,
        score_groups,
        score_metadata,
    )
    return (
        X_score,
        y_score,
        score_metric,
        score_sample_ids,
        score_groups,
        score_metadata,
        score_extractor,
    )


def _score_extractor_for_run(
    score_data: Mapping[str, Any],
    X_score: Any,
    y_score: Any,
    score_metric: Any,
    tuning_metric: Any,
    score_sample_ids: Any,
    score_groups: Any,
    score_metadata: Any,
) -> Any:
    conformal_calibration = _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_calibration",
        "conformal_calibration",
        "conformal_score_calibration",
    )
    if conformal_calibration is None:
        return None
    _validate_conformal_score_calibration_aliases(conformal_calibration)
    from nirs4all.pipeline.dagml.pipeline_objective import make_conformal_prediction_score_extractor

    coverage = _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_coverage",
        "conformal_coverage",
        "coverage",
    )
    return make_conformal_prediction_score_extractor(
        score_metric or tuning_metric or "rmse",
        X_score,
        y_score,
        conformal_calibration,
        coverage=0.9 if coverage is None else coverage,
        sample_ids=score_sample_ids,
        groups=score_groups,
        metadata=score_metadata,
    )


def _validate_score_data_aliases(score_data: Mapping[str, Any]) -> None:
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data dataset", "dataset", "spectro_dataset")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data features", "X", "X_score")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data target", "y", "y_score")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data metric", "metric", "score_metric")
    _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data sample_ids",
        "sample_ids",
        "score_sample_ids",
        "prediction_sample_ids",
        "physical_sample_ids",
    )
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data groups", "groups", "score_groups")
    _optional_mapping_single_alias(score_data, "run(tuning=...).score_data metadata", "metadata", "score_metadata")
    _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_calibration",
        "conformal_calibration",
        "conformal_score_calibration",
    )
    _optional_mapping_single_alias(
        score_data,
        "run(tuning=...).score_data conformal_coverage",
        "conformal_coverage",
        "coverage",
    )
    if ("dataset" in score_data or "spectro_dataset" in score_data) and any(key in score_data for key in ("X", "X_score", "y", "y_score")):
        raise ValueError("run(tuning=...).score_data dataset-backed mappings must not also provide X/y arrays")


def _validate_conformal_score_calibration_aliases(calibration_data: Any) -> None:
    if not isinstance(calibration_data, Mapping):
        raise TypeError("run(tuning=...).score_data.conformal_calibration must be a mapping")
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration features",
        "X",
        "X_calibration",
        "features",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration target",
        "y",
        "y_true",
        "y_calibration",
        "target",
        "targets",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration sample_ids",
        "sample_ids",
        "calibration_sample_ids",
        "physical_sample_ids",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration groups",
        "groups",
        "calibration_groups",
    )
    _optional_mapping_single_alias(
        calibration_data,
        "run(tuning=...).score_data.conformal_calibration metadata",
        "metadata",
        "calibration_metadata",
    )


def _winner_payload_for_run(
    winner_payload: Mapping[str, Any] | None,
    pipeline: Any,
) -> tuple[Any, Any, Any, Any, Any, str, Any, str, Mapping[str, Any] | None]:
    if winner_payload is None:
        return None, None, None, None, None, "tuning_winner", None, "regression", None
    _validate_winner_payload_aliases(winner_payload)
    if "dataset" in winner_payload or "spectro_dataset" in winner_payload:
        winner_x, winner_y_true, winner_sample_ids, winner_groups, winner_metadata = _spectro_dataset_arrays(
            winner_payload,
            pipeline=pipeline,
            label="run(tuning=...).winner",
            forbid_xy=True,
            identity_label="winner",
        )
        return (
            winner_x,
            winner_y_true,
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner score", "score", "winner_score"),
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metric", "metric", "winner_metric"),
            winner_sample_ids,
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset_name", "dataset_name", "winner_dataset_name") or "tuning_winner",
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner model_name", "model_name", "winner_model_name"),
            _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner task_type", "task_type", "winner_task_type") or "regression",
            _winner_metadata_mapping(winner_metadata, winner_groups),
        )
    return (
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner features", "X", "x", "winner_x"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner target", "y_true", "winner_y_true"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner score", "score", "winner_score"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metric", "metric", "winner_metric"),
        _optional_mapping_single_alias(
            winner_payload,
            "run(tuning=...).winner sample_ids",
            "sample_ids",
            "winner_sample_ids",
            "prediction_sample_ids",
            "physical_sample_ids",
        ),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset_name", "dataset_name", "winner_dataset_name") or "tuning_winner",
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner model_name", "model_name", "winner_model_name"),
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner task_type", "task_type", "winner_task_type") or "regression",
        _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metadata", "metadata", "winner_metadata"),
    )


def _validate_winner_payload_aliases(winner_payload: Mapping[str, Any]) -> None:
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset", "dataset", "spectro_dataset")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner features", "X", "x", "winner_x")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner target", "y_true", "winner_y_true")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner score", "score", "winner_score")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metric", "metric", "winner_metric")
    _optional_mapping_single_alias(
        winner_payload,
        "run(tuning=...).winner sample_ids",
        "sample_ids",
        "winner_sample_ids",
        "prediction_sample_ids",
        "physical_sample_ids",
    )
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner dataset_name", "dataset_name", "winner_dataset_name")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner model_name", "model_name", "winner_model_name")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner task_type", "task_type", "winner_task_type")
    _optional_mapping_single_alias(winner_payload, "run(tuning=...).winner metadata", "metadata", "winner_metadata")
    if ("dataset" in winner_payload or "spectro_dataset" in winner_payload) and any(key in winner_payload for key in ("X", "x", "winner_x", "y_true", "winner_y_true")):
        raise ValueError("run(tuning=...).winner dataset-backed mappings must not also provide X/y_true arrays")


def _winner_metadata_mapping(metadata: Any, groups: Any) -> Mapping[str, Any] | None:
    result: dict[str, Any] = {}
    if metadata is not None:
        if isinstance(metadata, Mapping):
            result.update(dict(metadata))
        else:
            rows = list(metadata)
            if rows and all(isinstance(row, Mapping) for row in rows):
                keys = sorted({str(key) for row in rows for key in row})
                for key in keys:
                    result[key] = [row.get(key) for row in rows]
            elif rows:
                raise ValueError("run(tuning=...).winner metadata must be a mapping or row mappings")
    if groups is not None and "group" not in result:
        result["group"] = list(groups)
    return result or None


def _optional_mapping_value(payload: Any, key: str) -> Mapping[str, Any] | None:
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise TypeError("expected a mapping")
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be a mapping")
    return value


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _optional_mapping_first(mapping: Mapping[str, Any] | None, *keys: str) -> Any:
    if mapping is None:
        return None
    return _first_present(mapping, *keys)


def _optional_mapping_single_alias(mapping: Mapping[str, Any] | None, label: str, *keys: str) -> Any:
    if mapping is None:
        return None
    provided = [(key, mapping[key]) for key in keys if key in mapping and mapping[key] is not None]
    if not provided:
        return None
    if len(provided) > 1:
        names = ", ".join(key for key, _value in provided)
        raise ValueError(f"{label} received multiple aliases ({names}); provide exactly one")
    return provided[0][1]


def _calibration_payload_for_run(
    tuning: Any,
    *,
    workspace_path: Any,
    workspace_name: str,
) -> dict[str, Any] | None:
    payload = _optional_mapping_value(tuning, "calibration")
    if payload is None:
        return None
    if "calibration_data" in payload:
        raise ValueError("run(tuning=...).calibration must not include calibration_data; calibration evidence is derived from tuning.winner")
    result = dict(payload)
    if workspace_path is not None:
        result.setdefault("workspace_path", workspace_path)
        result.setdefault("workspace_name", workspace_name)
    return result


def _numbers_for_regressor(y: Any, pipeline: Any) -> Any:
    """Read target values written as text as numbers when the tuned model is a regressor."""
    values = np.asarray(y)
    if values.dtype.kind not in "OUS":
        return y
    from nirs4all.pipeline.dagml.pipeline_objective_compiler import final_model_steps
    from nirs4all.pipeline.dagml.target_capture import pipeline_task_type

    if pipeline_task_type(final_model_steps(pipeline), "classification") != "regression":
        return y
    try:
        return values.astype(np.float64)
    except (TypeError, ValueError):
        return y  # The trials report the cell that is no number.


def _raw_array_tuning_dataset(dataset: Any, pipeline: Any) -> tuple[Any, Any, Any, Any, Any]:
    if isinstance(dataset, SpectroDataset):
        raise ValueError("run(tuning=...) SpectroDataset input must use an explicit mapping {'dataset': spectro_dataset, 'selector': {...}}")
    if isinstance(dataset, tuple | list):
        if len(dataset) < 2:
            raise ValueError("run(tuning=...) array dataset tuple/list must contain (X, y)")
        if len(dataset) > 5:
            raise ValueError("run(tuning=...) array dataset tuple/list supports at most (X, y, sample_ids, groups, metadata)")
        X, y = dataset[0], dataset[1]
        sample_ids = dataset[2] if len(dataset) > 2 else None
        groups = dataset[3] if len(dataset) > 3 else None
        metadata = dataset[4] if len(dataset) > 4 else None
        _validate_tuning_dataset_identity(sample_ids, y=y, name="dataset sample_ids")
        _validate_tuning_dataset_identity(groups, y=y, name="dataset groups")
        _validate_tuning_dataset_identity(metadata, y=y, name="dataset metadata")
        return X, _numbers_for_regressor(y, pipeline), sample_ids, groups, metadata
    if isinstance(dataset, Mapping):
        if "dataset" in dataset or "spectro_dataset" in dataset:
            return _spectro_dataset_tuning_dataset(dataset, pipeline)
        X = _first_present(dataset, "X", "features")
        y = _first_present(dataset, "y", "target", "targets")
        if X is None or y is None:
            raise ValueError("run(tuning=...) dataset mapping requires X/y")
        sample_ids = _first_present(dataset, "sample_ids", "physical_sample_ids")
        groups = dataset.get("groups")
        metadata = dataset.get("metadata")
        _validate_tuning_dataset_identity(sample_ids, y=y, name="dataset sample_ids")
        _validate_tuning_dataset_identity(groups, y=y, name="dataset groups")
        _validate_tuning_dataset_identity(metadata, y=y, name="dataset metadata")
        return (
            X,
            _numbers_for_regressor(y, pipeline),
            sample_ids,
            groups,
            metadata,
        )
    raise ValueError("run(tuning=...) currently supports only explicit array datasets: (X, y), [X, y], or {'X': ..., 'y': ...}")


def _spectro_dataset_tuning_dataset(dataset: Mapping[str, Any], pipeline: Any) -> tuple[Any, Any, Any, Any, Any]:
    return _spectro_dataset_arrays(
        dataset,
        pipeline=pipeline,
        label="run(tuning=...) SpectroDataset",
        forbid_xy=True,
        identity_label="dataset",
    )


def _spectro_dataset_arrays(
    dataset: Mapping[str, Any],
    *,
    pipeline: Any,
    label: str,
    forbid_xy: bool,
    identity_label: str,
) -> tuple[Any, Any, Any, Any, Any]:
    spectro = _coerce_tuning_dataset_source(
        _first_present(dataset, "dataset", "spectro_dataset"),
        label=label,
    )
    if forbid_xy and any(key in dataset for key in ("X", "features", "X_score", "y", "target", "targets", "y_score")):
        raise ValueError(f"{label} mappings must not also provide X/y arrays")

    selector = dataset.get("selector")
    if selector is None:
        raise ValueError(f"{label} mapping requires an explicit selector")
    if not isinstance(selector, Mapping):
        raise ValueError(f"{label} selector must be a mapping")
    selector_dict = dict(selector)
    include_augmented = bool(dataset.get("include_augmented", False))

    X = spectro.x(
        selector_dict,
        layout="2d",
        concat_source=True,
        include_augmented=include_augmented,
    )
    if isinstance(X, list):
        raise ValueError(f"{label} extraction requires a single 2D feature matrix")
    from nirs4all.pipeline.dagml.pipeline_objective_compiler import final_model_steps
    from nirs4all.pipeline.dagml.target_capture import with_measured_targets

    y = with_measured_targets(spectro, final_model_steps(pipeline)).y(selector_dict, include_augmented=include_augmented)
    y_array = np.asarray(y)
    if y_array.ndim == 2 and y_array.shape[1] == 1:
        y = y_array[:, 0]

    sample_ids = _dataset_identity_alias(dataset, identity_label)
    if sample_ids is None:
        sample_id_column = _first_present(dataset, "sample_id_column", "physical_sample_id_column")
        if sample_id_column is not None:
            sample_ids = spectro.metadata_column(
                str(sample_id_column),
                selector_dict,
                include_augmented=include_augmented,
            )

    groups = dataset.get("groups")
    if groups is None:
        group_column = dataset.get("group_column")
        if group_column is not None:
            groups = spectro.metadata_column(
                str(group_column),
                selector_dict,
                include_augmented=include_augmented,
            )

    metadata = dataset.get("metadata")
    if metadata is None:
        metadata_columns = dataset.get("metadata_columns")
        if metadata_columns is not None:
            if isinstance(metadata_columns, str):
                metadata_columns = [metadata_columns]
            metadata_frame = spectro.metadata(
                selector_dict,
                columns=list(metadata_columns),
                include_augmented=include_augmented,
            )
            if hasattr(metadata_frame, "to_dicts"):
                metadata = metadata_frame.to_dicts()
            else:
                metadata = metadata_frame

    _validate_tuning_dataset_identity(sample_ids, y=y, name=f"{identity_label} sample_ids")
    _validate_tuning_dataset_identity(groups, y=y, name=f"{identity_label} groups")
    _validate_tuning_dataset_identity(metadata, y=y, name=f"{identity_label} metadata")
    return X, y, sample_ids, groups, metadata


def _dataset_identity_alias(dataset: Mapping[str, Any], identity_label: str) -> Any:
    if identity_label == "score":
        return _optional_mapping_single_alias(dataset, "run(tuning=...).score_data sample_ids", "sample_ids", "score_sample_ids", "prediction_sample_ids", "physical_sample_ids")
    if identity_label == "winner":
        return _optional_mapping_single_alias(dataset, "run(tuning=...).winner sample_ids", "sample_ids", "winner_sample_ids", "prediction_sample_ids", "physical_sample_ids")
    return _optional_mapping_single_alias(dataset, f"{identity_label} sample_ids", "sample_ids", "physical_sample_ids")


def _coerce_tuning_dataset_source(source: Any, *, label: str) -> SpectroDataset:
    """Resolve an explicit tuning dataset source through existing nirs4all loaders."""

    if isinstance(source, SpectroDataset):
        return source
    if isinstance(source, DatasetConfigs):
        configs = source
    elif isinstance(source, (str, Path, Mapping)):
        configs = DatasetConfigs(cast(dict[str, Any] | list[dict[str, Any]] | str | list[str], source))
    else:
        raise ValueError(f"{label} mapping key 'dataset' must contain a SpectroDataset, DatasetConfigs, dataset config mapping, or config/path string")
    if len(configs.configs) != 1:
        raise ValueError(f"{label} mapping key 'dataset' must resolve to exactly one dataset")
    return configs.get_dataset_at(0)


def _validate_tuning_dataset_identity(value: Any, *, y: Any, name: str) -> None:
    if value is None:
        return
    expected = _n_tuning_rows(y)
    actual = _n_tuning_rows(value)
    if actual and expected and actual != expected:
        raise ValueError(f"{name} contains {actual} rows but y contains {expected} values")


def _n_tuning_rows(value: Any) -> int:
    if isinstance(value, Mapping):
        lengths = [_n_tuning_rows(column) for column in value.values()]
        non_zero_lengths = [length for length in lengths if length]
        if not non_zero_lengths:
            return 0
        if len(set(non_zero_lengths)) != 1:
            raise ValueError("dataset metadata contains inconsistent row lengths")
        return non_zero_lengths[0]
    if isinstance(value, (str, bytes, bytearray)):
        return 0
    shape = getattr(value, "shape", None)
    if shape:
        try:
            return int(shape[0])
        except (TypeError, ValueError, IndexError):
            pass
    try:
        return len(value)
    except TypeError:
        return 0
