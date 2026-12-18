"""
NIRS4All - A comprehensive package for Near-Infrared Spectroscopy data processing and analysis.

This package provides tools for spectroscopy data handling, preprocessing, model building,
and pipeline management with support for multiple ML backends.

Public API (recommended)::

    nirs4all.run(pipeline, dataset, ...)         - Train a pipeline
    nirs4all.run_multimodal(data, pipeline, source_policies) - Train independent native target models
    nirs4all.calibrate(...)                      - Calibrate replayed predictions
    nirs4all.conformal_metrics(...)              - Evaluate interval diagnostics
    nirs4all.attach_calibrated_result_to_bundle  - Attach a calibrator to a model bundle
    nirs4all.export_calibrated_result(result)    - Export a calibrated result bundle
    nirs4all.load_calibrated_result(path)        - Load a saved calibrated result
    nirs4all.load_workspace_calibrated_result    - Load a workspace conformal result
    nirs4all.load_workspace_calibrated_predict_result - Load workspace conformal as PredictResult
    nirs4all.load_workspace_predict_result       - Load workspace prediction as PredictResult
    nirs4all.load_workspace_predict_results      - Load workspace predictions as PredictResult list
    nirs4all.save_workspace_predict_result       - Save PredictResult plus replay evidence
    nirs4all.robustness_from_workspace_prediction - Robustness report from workspace prediction
    nirs4all.load_workspace_tuning_result        - Load a workspace tuning result
    nirs4all.tune_single_estimator(...)          - Native single-estimator tuning lane
    nirs4all.predict_calibrated(...)             - Apply a loaded calibrator to predictions
    nirs4all.predict(model, data, ...)           - Make predictions
    nirs4all.explain(model, data, ...)           - Generate SHAP explanations
    nirs4all.retrain(source, data, ...)          - Retrain a pipeline
    nirs4all.session(...)                        - Create execution session
    nirs4all.load_session(path)                  - Load saved session
    nirs4all.generate(n_samples, ...)            - Generate synthetic NIRS data

Classes (for advanced usage):
    nirs4all.PipelineRunner    - Direct runner access
    nirs4all.PipelineConfigs   - Pipeline configuration
    nirs4all.DatasetConfigs    - Dataset configuration (from nirs4all.data)

Example:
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
    >>> result.export("exports/best_model.n4a")

Synthetic Data Generation:
    >>> # Generate synthetic data for testing
    >>> dataset = nirs4all.generate(n_samples=1000, random_state=42)
    >>>
    >>> # Use convenience functions
    >>> dataset = nirs4all.generate.regression(n_samples=500)
    >>> dataset = nirs4all.generate.classification(n_samples=300, n_classes=3)

See examples/ for more usage examples.
"""
__version__ = "1.8.0"

# Module-level API (primary interface) - Phase 2
# Resolve public exports only when requested. Eagerly importing the entire API
# while holding the package import lock can deadlock concurrent data/store
# imports and expose partially initialized modules during application startup.
from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nirs4all_core import NativeMultimodal as NativeMultimodal
    from nirs4all_core import run_multimodal as run_multimodal

    from .api import (
        CONFORMAL_CALIBRATION_METHODS,
        CONFORMAL_CALIBRATION_UNITS,
        CONFORMAL_EXECUTABLE_MULTI_TARGET_POLICIES,
        CONFORMAL_MULTI_TARGET_POLICIES,
        CONFORMAL_TUNING_SCORE_METRICS,
        FINETUNE_APPROACHES,
        FINETUNE_DAGML_APPROACHES,
        FINETUNE_DAGML_DETERMINISTIC_ENGINES,
        FINETUNE_DAGML_EVAL_MODES,
        FINETUNE_DAGML_META_KEYS,
        FINETUNE_DAGML_SELECTION_METRICS,
        FINETUNE_ENGINE_ALIASES,
        FINETUNE_ENGINES,
        FINETUNE_EVAL_MODE_ALIASES,
        FINETUNE_EVAL_MODES,
        FINETUNE_N4M_PRUNERS,
        FINETUNE_N4M_SAMPLERS,
        FINETUNE_OPTUNA_PRUNERS,
        FINETUNE_OPTUNA_SAMPLERS,
        FINETUNE_SAMPLER_KEY_ALIASES,
        MAX_STUDIO_SCIENTIFIC_REQUEST_BYTES,
        MAX_STUDIO_SCIENTIFIC_RESPONSE_BYTES,
        ROBUSTNESS_EXECUTABLE_MODES,
        ROBUSTNESS_MODES,
        ROBUSTNESS_SCENARIO_DISTRIBUTIONS,
        ROBUSTNESS_SCENARIO_KINDS,
        ROBUSTNESS_STOCHASTIC_SCENARIO_KINDS,
        STUDIO_SCIENTIFIC_JOB_SCHEMA,
        STUDIO_SCIENTIFIC_RESULT_SCHEMA,
        TUNING_CONTRACT_KEYS,
        TUNING_DIRECTIONS,
        TUNING_ENGINES,
        TUNING_OPTIMIZER_PERSISTENCE_KEYS,
        TUNING_RUNTIME_KEYS,
        TUNING_SPACE_SCHEMA_ID,
        TUNING_SUMMARY_SCHEMA_ID,
        CalibratedRunResult,
        ConformalCalibrationData,
        ConformalMethod,
        ConformalMetricSet,
        ConformalMultiTarget,
        ConformalUnit,
        DualRunMismatchError,
        DualRunUnsupported,
        ExplainResult,
        FinetuneApproach,
        FinetuneEngine,
        FinetuneEvalMode,
        FinetunePruner,
        FinetuneSampler,
        NativeMethodsRefitResult,
        NativeMethodsRunResult,
        NativeMethodsSession,
        NativeTuning,
        Nirs4AllCalibrationNotImplementedError,
        OrderedSearchSpaceSpec,
        ParameterPatch,
        PredictResult,
        RobustnessMetricSet,
        RobustnessMode,
        RobustnessReport,
        RobustnessScenarioDistribution,
        RobustnessScenarioKind,
        RobustnessScenarioResult,
        RobustnessScenarioSpec,
        RobustnessSliceResult,
        RunResult,
        SearchSpaceParameter,
        Session,
        SessionClosedError,
        StudioScientificJobError,
        TrialResult,
        TunedSingleEstimatorConformalResult,
        TuningCalibration,
        TuningConformalScoreCalibration,
        TuningDirection,
        TuningEngine,
        TuningPassthrough,
        TuningResult,
        TuningScoreData,
        TuningWinner,
        attach_calibrated_result_to_bundle,
        conformal_metrics,
        execute_training,
        export_calibrated_result,
        fit_native_pipeline,
        get_keyword_registry,
        get_keyword_registry_schema,
        get_robustness_summary_schema,
        get_tuning_space_schema,
        get_tuning_summary_schema,
        inspect_n4a,
        inspect_portable_predictor_archive_v2,
        inspect_tuning_space,
        keyword_registry_json,
        keyword_registry_schema_json,
        load_calibrated_result,
        load_session,
        load_workspace_calibrated_predict_result,
        load_workspace_calibrated_result,
        load_workspace_predict_result,
        load_workspace_predict_results,
        load_workspace_robustness_report,
        load_workspace_tuning_result,
        predict_calibrated,
        read_portable_predictor_archive_v2,
        replay_portable_predictor_archive_v2,
        robustness_from_workspace_prediction,
        robustness_summary_schema_json,
        run_host_hpo_search,
        save_workspace_calibrated_result,
        save_workspace_predict_result,
        save_workspace_robustness_report,
        save_workspace_tuning_result,
        studio_scientific_job_v1,
        studio_scientific_job_v2,
        tune_single_estimator,
        tuning_space_schema_json,
        tuning_summary_schema_json,
        write_portable_predictor_archive_v2,
    )
    from .api.calibrate import calibrate as calibrate
    from .api.explain import explain as explain
    from .api.generate import generate_namespace as generate
    from .api.predict import predict as predict
    from .api.retrain import retrain as retrain
    from .api.robustness import robustness as robustness
    from .api.run import run as run
    from .api.session import session as session
    from .controllers import CONTROLLER_REGISTRY, register_controller

    # Core pipeline components - for advanced usage
    from .pipeline import (
        PipelineConfigs,
        PipelineRunner,
        Run,
        RunConfig,
        RunStatus,
        generate_run_id,
    )

    # Utility functions for backend detection
    from .utils import (
        framework,
        # is_torch_available,
        is_gpu_available,
        is_tensorflow_available,
    )

_LAZY_EXPORTS = {
    'NativeMultimodal': ('nirs4all_core', 'NativeMultimodal'),
    'run_multimodal': ('nirs4all_core', 'run_multimodal'),
    'push_results': ('.api.server', 'push_results'),
    'push_archive': ('.api.server', 'push_archive'),
    'fetch_archive': ('.api.server', 'fetch_archive'),
    'pull_scores': ('.api.server', 'pull_scores'),
    'pull_public_scores': ('.api.server', 'pull_public_scores'),
    'load_native_tuning': ('.api.public_tuning', 'load_native_tuning'),
    'generate_variants': ('.api.public_tuning', 'generate_variants'),
    'resume_native_tuning': ('.api.public_tuning', 'resume_native_tuning'),
    'tune_native': ('.api.public_tuning', 'tune_native'),
    'open_experiment': ('.api.public_results', 'open_experiment'),
    'save_experiment': ('.api.public_results', 'save_experiment'),
    'CONFORMAL_CALIBRATION_METHODS': ('.api', 'CONFORMAL_CALIBRATION_METHODS'),
    'CONFORMAL_CALIBRATION_UNITS': ('.api', 'CONFORMAL_CALIBRATION_UNITS'),
    'CONFORMAL_EXECUTABLE_MULTI_TARGET_POLICIES': ('.api', 'CONFORMAL_EXECUTABLE_MULTI_TARGET_POLICIES'),
    'CONFORMAL_MULTI_TARGET_POLICIES': ('.api', 'CONFORMAL_MULTI_TARGET_POLICIES'),
    'CONFORMAL_TUNING_SCORE_METRICS': ('.api', 'CONFORMAL_TUNING_SCORE_METRICS'),
    'FINETUNE_APPROACHES': ('.api', 'FINETUNE_APPROACHES'),
    'FINETUNE_DAGML_APPROACHES': ('.api', 'FINETUNE_DAGML_APPROACHES'),
    'FINETUNE_DAGML_DETERMINISTIC_ENGINES': ('.api', 'FINETUNE_DAGML_DETERMINISTIC_ENGINES'),
    'FINETUNE_DAGML_EVAL_MODES': ('.api', 'FINETUNE_DAGML_EVAL_MODES'),
    'FINETUNE_DAGML_META_KEYS': ('.api', 'FINETUNE_DAGML_META_KEYS'),
    'FINETUNE_DAGML_SELECTION_METRICS': ('.api', 'FINETUNE_DAGML_SELECTION_METRICS'),
    'FINETUNE_ENGINE_ALIASES': ('.api', 'FINETUNE_ENGINE_ALIASES'),
    'FINETUNE_ENGINES': ('.api', 'FINETUNE_ENGINES'),
    'FINETUNE_EVAL_MODE_ALIASES': ('.api', 'FINETUNE_EVAL_MODE_ALIASES'),
    'FINETUNE_EVAL_MODES': ('.api', 'FINETUNE_EVAL_MODES'),
    'FINETUNE_N4M_PRUNERS': ('.api', 'FINETUNE_N4M_PRUNERS'),
    'FINETUNE_N4M_SAMPLERS': ('.api', 'FINETUNE_N4M_SAMPLERS'),
    'FINETUNE_OPTUNA_PRUNERS': ('.api', 'FINETUNE_OPTUNA_PRUNERS'),
    'FINETUNE_OPTUNA_SAMPLERS': ('.api', 'FINETUNE_OPTUNA_SAMPLERS'),
    'FINETUNE_SAMPLER_KEY_ALIASES': ('.api', 'FINETUNE_SAMPLER_KEY_ALIASES'),
    'MAX_STUDIO_SCIENTIFIC_REQUEST_BYTES': ('.api', 'MAX_STUDIO_SCIENTIFIC_REQUEST_BYTES'),
    'MAX_STUDIO_SCIENTIFIC_RESPONSE_BYTES': ('.api', 'MAX_STUDIO_SCIENTIFIC_RESPONSE_BYTES'),
    'ROBUSTNESS_EXECUTABLE_MODES': ('.api', 'ROBUSTNESS_EXECUTABLE_MODES'),
    'ROBUSTNESS_MODES': ('.api', 'ROBUSTNESS_MODES'),
    'ROBUSTNESS_SCENARIO_DISTRIBUTIONS': ('.api', 'ROBUSTNESS_SCENARIO_DISTRIBUTIONS'),
    'ROBUSTNESS_SCENARIO_KINDS': ('.api', 'ROBUSTNESS_SCENARIO_KINDS'),
    'ROBUSTNESS_STOCHASTIC_SCENARIO_KINDS': ('.api', 'ROBUSTNESS_STOCHASTIC_SCENARIO_KINDS'),
    'STUDIO_SCIENTIFIC_JOB_SCHEMA': ('.api', 'STUDIO_SCIENTIFIC_JOB_SCHEMA'),
    'STUDIO_SCIENTIFIC_RESULT_SCHEMA': ('.api', 'STUDIO_SCIENTIFIC_RESULT_SCHEMA'),
    'TUNING_CONTRACT_KEYS': ('.api', 'TUNING_CONTRACT_KEYS'),
    'TUNING_DIRECTIONS': ('.api', 'TUNING_DIRECTIONS'),
    'TUNING_ENGINES': ('.api', 'TUNING_ENGINES'),
    'TUNING_OPTIMIZER_PERSISTENCE_KEYS': ('.api', 'TUNING_OPTIMIZER_PERSISTENCE_KEYS'),
    'TUNING_RUNTIME_KEYS': ('.api', 'TUNING_RUNTIME_KEYS'),
    'TUNING_SPACE_SCHEMA_ID': ('.api', 'TUNING_SPACE_SCHEMA_ID'),
    'TUNING_SUMMARY_SCHEMA_ID': ('.api', 'TUNING_SUMMARY_SCHEMA_ID'),
    'CalibratedRunResult': ('.api', 'CalibratedRunResult'),
    'ConformalCalibrationData': ('.api', 'ConformalCalibrationData'),
    'ConformalMethod': ('.api', 'ConformalMethod'),
    'ConformalMetricSet': ('.api', 'ConformalMetricSet'),
    'ConformalMultiTarget': ('.api', 'ConformalMultiTarget'),
    'ConformalUnit': ('.api', 'ConformalUnit'),
    'DualRunMismatchError': ('.api', 'DualRunMismatchError'),
    'DualRunUnsupported': ('.api', 'DualRunUnsupported'),
    'ExplainResult': ('.api', 'ExplainResult'),
    'FinetuneApproach': ('.api', 'FinetuneApproach'),
    'FinetuneEngine': ('.api', 'FinetuneEngine'),
    'FinetuneEvalMode': ('.api', 'FinetuneEvalMode'),
    'FinetunePruner': ('.api', 'FinetunePruner'),
    'FinetuneSampler': ('.api', 'FinetuneSampler'),
    'NativeMethodsRefitResult': ('.api', 'NativeMethodsRefitResult'),
    'NativeMethodsRunResult': ('.api', 'NativeMethodsRunResult'),
    'NativeMethodsSession': ('.api', 'NativeMethodsSession'),
    'NativeTuning': ('.api', 'NativeTuning'),
    'Nirs4AllCalibrationNotImplementedError': ('.api', 'Nirs4AllCalibrationNotImplementedError'),
    'OrderedSearchSpaceSpec': ('.api', 'OrderedSearchSpaceSpec'),
    'ParameterPatch': ('.api', 'ParameterPatch'),
    'PredictResult': ('.api', 'PredictResult'),
    'RobustnessMetricSet': ('.api', 'RobustnessMetricSet'),
    'RobustnessMode': ('.api', 'RobustnessMode'),
    'RobustnessReport': ('.api', 'RobustnessReport'),
    'RobustnessScenarioDistribution': ('.api', 'RobustnessScenarioDistribution'),
    'RobustnessScenarioKind': ('.api', 'RobustnessScenarioKind'),
    'RobustnessScenarioResult': ('.api', 'RobustnessScenarioResult'),
    'RobustnessScenarioSpec': ('.api', 'RobustnessScenarioSpec'),
    'RobustnessSliceResult': ('.api', 'RobustnessSliceResult'),
    'RunResult': ('.api', 'RunResult'),
    'SearchSpaceParameter': ('.api', 'SearchSpaceParameter'),
    'Session': ('.api', 'Session'),
    'SessionClosedError': ('.api', 'SessionClosedError'),
    'StudioScientificJobError': ('.api', 'StudioScientificJobError'),
    'TrialResult': ('.api', 'TrialResult'),
    'TunedSingleEstimatorConformalResult': ('.api', 'TunedSingleEstimatorConformalResult'),
    'TuningCalibration': ('.api', 'TuningCalibration'),
    'TuningConformalScoreCalibration': ('.api', 'TuningConformalScoreCalibration'),
    'TuningDirection': ('.api', 'TuningDirection'),
    'TuningEngine': ('.api', 'TuningEngine'),
    'TuningPassthrough': ('.api', 'TuningPassthrough'),
    'TuningResult': ('.api', 'TuningResult'),
    'TuningScoreData': ('.api', 'TuningScoreData'),
    'TuningWinner': ('.api', 'TuningWinner'),
    'attach_calibrated_result_to_bundle': ('.api', 'attach_calibrated_result_to_bundle'),
    'conformal_metrics': ('.api', 'conformal_metrics'),
    'execute_training': ('.api', 'execute_training'),
    'export_calibrated_result': ('.api', 'export_calibrated_result'),
    'fit_native_pipeline': ('.api', 'fit_native_pipeline'),
    'get_keyword_registry': ('.api', 'get_keyword_registry'),
    'get_keyword_registry_schema': ('.api', 'get_keyword_registry_schema'),
    'get_robustness_summary_schema': ('.api', 'get_robustness_summary_schema'),
    'get_tuning_space_schema': ('.api', 'get_tuning_space_schema'),
    'get_tuning_summary_schema': ('.api', 'get_tuning_summary_schema'),
    'inspect_tuning_space': ('.api', 'inspect_tuning_space'),
    'keyword_registry_json': ('.api', 'keyword_registry_json'),
    'keyword_registry_schema_json': ('.api', 'keyword_registry_schema_json'),
    'load_calibrated_result': ('.api', 'load_calibrated_result'),
    'load_session': ('.api', 'load_session'),
    'load_workspace_calibrated_predict_result': ('.api', 'load_workspace_calibrated_predict_result'),
    'load_workspace_calibrated_result': ('.api', 'load_workspace_calibrated_result'),
    'load_workspace_predict_result': ('.api', 'load_workspace_predict_result'),
    'load_workspace_predict_results': ('.api', 'load_workspace_predict_results'),
    'load_workspace_robustness_report': ('.api', 'load_workspace_robustness_report'),
    'load_workspace_tuning_result': ('.api', 'load_workspace_tuning_result'),
    'predict_calibrated': ('.api', 'predict_calibrated'),
    'inspect_n4a': ('.api', 'inspect_n4a'),
    'inspect_portable_predictor_archive_v2': ('.api', 'inspect_portable_predictor_archive_v2'),
    'read_portable_predictor_archive_v2': ('.api', 'read_portable_predictor_archive_v2'),
    'replay_portable_predictor_archive_v2': ('.api', 'replay_portable_predictor_archive_v2'),
    'robustness_from_workspace_prediction': ('.api', 'robustness_from_workspace_prediction'),
    'robustness_summary_schema_json': ('.api', 'robustness_summary_schema_json'),
    'run_host_hpo_search': ('.api', 'run_host_hpo_search'),
    'save_workspace_calibrated_result': ('.api', 'save_workspace_calibrated_result'),
    'save_workspace_predict_result': ('.api', 'save_workspace_predict_result'),
    'save_workspace_robustness_report': ('.api', 'save_workspace_robustness_report'),
    'save_workspace_tuning_result': ('.api', 'save_workspace_tuning_result'),
    'studio_scientific_job_v1': ('.api', 'studio_scientific_job_v1'),
    'studio_scientific_job_v2': ('.api', 'studio_scientific_job_v2'),
    'tune_single_estimator': ('.api', 'tune_single_estimator'),
    'tuning_space_schema_json': ('.api', 'tuning_space_schema_json'),
    'tuning_summary_schema_json': ('.api', 'tuning_summary_schema_json'),
    'write_portable_predictor_archive_v2': ('.api', 'write_portable_predictor_archive_v2'),
    'calibrate': ('.api', 'calibrate'),
    'explain': ('.api', 'explain'),
    'generate': ('.api', 'generate'),
    'predict': ('.api', 'predict'),
    'retrain': ('.api', 'retrain'),
    'robustness': ('.api', 'robustness'),
    'run': ('.api', 'run'),
    'session': ('.api', 'session'),
    'CONTROLLER_REGISTRY': ('.controllers', 'CONTROLLER_REGISTRY'),
    'register_controller': ('.controllers', 'register_controller'),
    'PipelineConfigs': ('.pipeline', 'PipelineConfigs'),
    'PipelineRunner': ('.pipeline', 'PipelineRunner'),
    'Run': ('.pipeline', 'Run'),
    'RunConfig': ('.pipeline', 'RunConfig'),
    'RunStatus': ('.pipeline', 'RunStatus'),
    'generate_run_id': ('.pipeline', 'generate_run_id'),
    'framework': ('.utils', 'framework'),
    'is_gpu_available': ('.utils', 'is_gpu_available'),
    'is_tensorflow_available': ('.utils', 'is_tensorflow_available'),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))

# Make commonly used classes available at package level
__all__ = [
    "push_results",
    "push_archive",
    "fetch_archive",
    "pull_scores",
    "pull_public_scores",
    "generate_variants",
    "load_native_tuning",
    "resume_native_tuning",
    "tune_native",
    "open_experiment",
    "save_experiment",
    # Module-level API (primary interface)
    "run",
    "execute_training",
    "run_host_hpo_search",
    "fit_native_pipeline",
    "run_multimodal",
    "NativeMultimodal",
    "inspect_n4a",
    "inspect_portable_predictor_archive_v2",
    "read_portable_predictor_archive_v2",
    "replay_portable_predictor_archive_v2",
    "write_portable_predictor_archive_v2",
    "NativeMethodsRunResult",
    "NativeMethodsRefitResult",
    "NativeMethodsSession",
    "studio_scientific_job_v1",
    "studio_scientific_job_v2",
    "StudioScientificJobError",
    "STUDIO_SCIENTIFIC_JOB_SCHEMA",
    "STUDIO_SCIENTIFIC_RESULT_SCHEMA",
    "MAX_STUDIO_SCIENTIFIC_REQUEST_BYTES",
    "MAX_STUDIO_SCIENTIFIC_RESPONSE_BYTES",
    "DualRunUnsupported",
    "DualRunMismatchError",
    "calibrate",
    "conformal_metrics",
    "attach_calibrated_result_to_bundle",
    "export_calibrated_result",
    "load_calibrated_result",
    "load_workspace_calibrated_predict_result",
    "load_workspace_calibrated_result",
    "load_workspace_predict_result",
    "load_workspace_predict_results",
    "load_workspace_robustness_report",
    "load_workspace_tuning_result",
    "predict_calibrated",
    "robustness",
    "robustness_from_workspace_prediction",
    "save_workspace_calibrated_result",
    "save_workspace_predict_result",
    "save_workspace_robustness_report",
    "save_workspace_tuning_result",
    "tune_single_estimator",
    "predict",
    "CONFORMAL_CALIBRATION_METHODS",
    "CONFORMAL_CALIBRATION_UNITS",
    "CONFORMAL_EXECUTABLE_MULTI_TARGET_POLICIES",
    "CONFORMAL_MULTI_TARGET_POLICIES",
    "CONFORMAL_TUNING_SCORE_METRICS",
    "FINETUNE_APPROACHES",
    "FINETUNE_DAGML_APPROACHES",
    "FINETUNE_DAGML_DETERMINISTIC_ENGINES",
    "FINETUNE_DAGML_EVAL_MODES",
    "FINETUNE_DAGML_META_KEYS",
    "FINETUNE_DAGML_SELECTION_METRICS",
    "FINETUNE_ENGINES",
    "FINETUNE_ENGINE_ALIASES",
    "FINETUNE_EVAL_MODE_ALIASES",
    "FINETUNE_EVAL_MODES",
    "FINETUNE_N4M_PRUNERS",
    "FINETUNE_N4M_SAMPLERS",
    "FINETUNE_OPTUNA_PRUNERS",
    "FINETUNE_OPTUNA_SAMPLERS",
    "FINETUNE_SAMPLER_KEY_ALIASES",
    "get_keyword_registry",
    "get_keyword_registry_schema",
    "get_robustness_summary_schema",
    "get_tuning_space_schema",
    "get_tuning_summary_schema",
    "keyword_registry_json",
    "keyword_registry_schema_json",
    "robustness_summary_schema_json",
    "tuning_space_schema_json",
    "tuning_summary_schema_json",
    "ROBUSTNESS_EXECUTABLE_MODES",
    "ROBUSTNESS_MODES",
    "ROBUSTNESS_SCENARIO_DISTRIBUTIONS",
    "ROBUSTNESS_SCENARIO_KINDS",
    "ROBUSTNESS_STOCHASTIC_SCENARIO_KINDS",
    "explain",
    "retrain",
    "session",
    "load_session",
    "Session",
    "SessionClosedError",
    "RunResult",
    "PredictResult",
    "ExplainResult",
    "CalibratedRunResult",
    "ConformalCalibrationData",
    "ConformalMethod",
    "ConformalMetricSet",
    "ConformalMultiTarget",
    "ConformalUnit",
    "FinetuneApproach",
    "FinetuneEngine",
    "FinetuneEvalMode",
    "FinetunePruner",
    "FinetuneSampler",
    "TunedSingleEstimatorConformalResult",
    "inspect_tuning_space",
    "NativeTuning",
    "OrderedSearchSpaceSpec",
    "ParameterPatch",
    "SearchSpaceParameter",
    "TUNING_CONTRACT_KEYS",
    "TUNING_DIRECTIONS",
    "TUNING_ENGINES",
    "TUNING_OPTIMIZER_PERSISTENCE_KEYS",
    "TUNING_RUNTIME_KEYS",
    "TUNING_SPACE_SCHEMA_ID",
    "TUNING_SUMMARY_SCHEMA_ID",
    "TuningScoreData",
    "TuningConformalScoreCalibration",
    "TuningDirection",
    "TuningEngine",
    "TuningResult",
    "TuningWinner",
    "TuningCalibration",
    "TuningPassthrough",
    "TrialResult",
    "Nirs4AllCalibrationNotImplementedError",
    "RobustnessMetricSet",
    "RobustnessMode",
    "RobustnessReport",
    "RobustnessScenarioDistribution",
    "RobustnessScenarioKind",
    "RobustnessScenarioResult",
    "RobustnessScenarioSpec",
    "RobustnessSliceResult",
    # Synthetic data generation
    "generate",
    # Pipeline components (advanced usage)
    "PipelineRunner",
    "PipelineConfigs",
    "Run",
    "RunStatus",
    "RunConfig",
    "generate_run_id",
    # Controller system
    "register_controller",
    "CONTROLLER_REGISTRY",
    # Utilities
    "is_tensorflow_available",
    # "is_torch_available",
    "is_gpu_available",
    "framework",
]
