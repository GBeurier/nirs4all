"""Python surface for the nirs4all-core aggregate distribution."""

__version__ = "0.11.0"

from . import methods
from ._archive import (
    NativeArchiveUnavailableError,
    inspect_methods_archive_v2_predictors,
    open_native_package,
    predict_methods_archive_v2_matrix,
    read_archive_v2_payloads,
    read_archive_v3_view,
    read_native_package_view,
    read_portable_predictor_package_v2,
    read_portable_refit_package_v3,
    replay_methods_archive_v2,
    replay_methods_archive_v2_conformal_presentation_v1,
    replay_methods_archive_v2_conformal_presentation_v2,
    replay_methods_archive_v3,
    write_native_predictor_package,
    write_native_refit_package,
)
from ._browser_tuning import BrowserTuningResult, load_browser_tuning
from ._capabilities import (
    capability_manifest,
    execution_profiles,
    runtime_surfaces,
)
from ._charts import chart, compare_preprocessings, draw_chart
from ._conformal import (
    CalibratedWorkflow,
    apply_calibration,
    calibrate,
    calibrate_pipeline,
    calibrate_predictions,
    conformal_metrics,
    export_calibrated,
    load_calibrated,
    predict_calibrated,
    predict_intervals,
)
from ._dataset import Dataset, dataset
from ._fitted_model import FittedModel, load_model, transfer
from ._execution import PortableDataset, parse_execution_plan, run_portable_pipeline
from ._host_worker import HostWorker
from ._metrics import classification_diagnostics, regression_diagnostics, validation_diagnostics
from ._multimodal import MultimodalPredictor
from ._multimodal_archive import predict_multimodal_archive
from ._n4a import (
    N4aContainer,
    N4aFile,
    N4aMemberStream,
    inspect_n4a_bytes,
    open_n4a_container,
    open_n4a_file,
    predict_n4a_native,
    produce_n4a_native,
    retrain_n4a_native,
    write_n4a_container,
    write_n4a_file,
)
from ._n4m_roles import (
    N4M_ROLE_PREFIX,
    N4M_TRAINED_PIPELINE_SCHEMA,
    N4mRolePipeline,
    n4m_role_capabilities,
)
from ._native_multimodal import NativeMultimodal, run_multimodal
from ._native_pipeline import NativePipeline, run_pipeline, run_pipelines
from ._native_workspace import native_workspace, native_workspace_capabilities
from ._pipeline import (
    PipelineDefinition,
    load_pipeline_definition,
    portable_class_names,
)
from ._pipeline_columns import pipeline_columns
from ._recipe import write_recipe
from ._results import Experiment, open_experiment, open_workspace_experiment, save_experiment
from ._robustness import change_spectra, pipeline_robustness, robustness, robustness_report, robustness_rows
from ._run_result import Predictions, RunResult
from ._step_rows import StepRows
from ._runtime_provider import (
    bind_training_runtimes,
    prepare_python_runtime,
    prepare_r_runtime,
    resolve_python_runtime,
    resolve_r_runtime,
    restore_runtimes,
)
from ._sklearn_host import SklearnHost
from ._topology import (
    CORE_FACADE_EXPORTS,
    EXECUTION_ENGINE_EXPORTS,
    TOPOLOGY_EXPORTS,
    core_facade_exports,
    execution_engine_exports,
    release_topology_manifest,
    validate_core_facade,
)
from ._training_columns import training_columns
from ._tuning import TuningResult, generate, load_tuning, resume_tuning, tune
from ._upstreams import (
    LazyUpstream,
    Upstream,
    available_upstreams,
    import_upstream,
    local_implementation_registry,
    require_upstream,
    upstream_status,
    upstreams,
)
from ._workflow import Workflow, export, load, predict, retrain, run, run_command
from ._workspace import Workspace, create_workspace, import_workspace, open_workspace, save_workspace
from .host import HostProgram
from .onnx_linear import inspect_onnx_linear, predict_onnx_linear, write_onnx_linear

dag_ml = LazyUpstream("dag_ml")
dag_ml_data = LazyUpstream("dag_ml_data")
datasets = LazyUpstream("datasets")
formats = LazyUpstream("formats")
io = LazyUpstream("io")


__aggregate_import__ = __name__

__all__ = [
    "CORE_FACADE_EXPORTS",
    "EXECUTION_ENGINE_EXPORTS",
    "N4M_ROLE_PREFIX",
    "N4M_TRAINED_PIPELINE_SCHEMA",
    "TOPOLOGY_EXPORTS",
    "BrowserTuningResult",
    "CalibratedWorkflow",
    "Dataset",
    "Experiment",
    "FittedModel",
    "HostProgram",
    "HostWorker",
    "LazyUpstream",
    "MultimodalPredictor",
    "N4aContainer",
    "N4aFile",
    "N4aMemberStream",
    "N4mRolePipeline",
    "NativeArchiveUnavailableError",
    "NativeMultimodal",
    "NativePipeline",
    "PipelineDefinition",
    "PortableDataset",
    "Predictions",
    "RunResult",
    "StepRows",
    "SklearnHost",
    "TuningResult",
    "Upstream",
    "Workflow",
    "Workspace",
    "apply_calibration",
    "calibrate_pipeline",
    "predict_intervals",
    "available_upstreams",
    "bind_training_runtimes",
    "calibrate",
    "calibrate_predictions",
    "capability_manifest",
    "chart",
    "conformal_metrics",
    "core_facade_exports",
    "create_workspace",
    "dag_ml",
    "dag_ml_data",
    "dataset",
    "datasets",
    "compare_preprocessings",
    "draw_chart",
    "execution_engine_exports",
    "execution_profiles",
    "export",
    "export_calibrated",
    "formats",
    "generate",
    "pipeline_columns",
    "training_columns",
    "transfer",
    "import_upstream",
    "import_workspace",
    "inspect_methods_archive_v2_predictors",
    "inspect_n4a_bytes",
    "inspect_onnx_linear",
    "io",
    "load",
    "load_browser_tuning",
    "load_calibrated",
    "load_model",
    "load_pipeline_definition",
    "load_tuning",
    "local_implementation_registry",
    "methods",
    "n4m_role_capabilities",
    "native_workspace",
    "native_workspace_capabilities",
    "open_experiment",
    "open_n4a_container",
    "open_n4a_file",
    "open_native_package",
    "open_workspace",
    "open_workspace_experiment",
    "parse_execution_plan",
    "portable_class_names",
    "predict",
    "predict_calibrated",
    "predict_methods_archive_v2_matrix",
    "predict_multimodal_archive",
    "predict_n4a_native",
    "predict_onnx_linear",
    "prepare_python_runtime",
    "prepare_r_runtime",
    "produce_n4a_native",
    "read_archive_v2_payloads",
    "read_archive_v3_view",
    "read_native_package_view",
    "read_portable_predictor_package_v2",
    "read_portable_refit_package_v3",
    "release_topology_manifest",
    "replay_methods_archive_v2",
    "replay_methods_archive_v2_conformal_presentation_v1",
    "replay_methods_archive_v2_conformal_presentation_v2",
    "replay_methods_archive_v3",
    "require_upstream",
    "resolve_python_runtime",
    "resolve_r_runtime",
    "restore_runtimes",
    "resume_tuning",
    "retrain",
    "retrain_n4a_native",
    "classification_diagnostics",
    "regression_diagnostics",
    "validation_diagnostics",
    "robustness",
    "change_spectra",
    "pipeline_robustness",
    "robustness_report",
    "robustness_rows",
    "run",
    "run_command",
    "run_multimodal",
    "run_pipeline",
    "run_pipelines",
    "run_portable_pipeline",
    "runtime_surfaces",
    "save_experiment",
    "save_workspace",
    "tune",
    "upstream_status",
    "upstreams",
    "validate_core_facade",
    "write_n4a_container",
    "write_n4a_file",
    "write_native_predictor_package",
    "write_native_refit_package",
    "write_onnx_linear",
    "write_recipe",
]
