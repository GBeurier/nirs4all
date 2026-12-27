"""The public names of nirs4all and their arguments. Change this file only when the public functions change on purpose."""

from __future__ import annotations

import inspect

import nirs4all_core
import pytest

import nirs4all
from nirs4all import api
from nirs4all.api.run import RunOptions

NAMES = {
    "ExplainResult", "NativeMultimodal", "PredictResult", "PredictionInterval", "Predictions", "RunResult", "Session", "SessionClosedError", "UnsupportedRecipe",
    "calibrate", "calibrate_predictions", "conformal_metrics", "explain", "export_onnx_linear", "framework", "generate_variants",
    "get_keyword_registry", "inspect_n4a", "is_gpu_available", "is_tensorflow_available", "load_session", "load_workspace_calibrated_result",
    "load_workspace_robustness_report", "open_experiment", "predict", "predict_calibrated", "retrain", "robustness", "robustness_rows", "run",
    "run_multimodal", "save_experiment", "save_workspace_calibrated_result", "save_workspace_robustness_report", "session", "transform",
}
ARGUMENTS = {
    "run": "pipeline dataset * name session **options",
    "session": "pipeline name **options",
    "load_session": "path",
    "predict": "model data * sample_ids **options",
    "retrain": "source data * mode new_model **options",
    "transform": "model data step * sample_ids",
    "explain": "model data * name verbose plots_visible n_samples explainer_type **shap_params",
}
RUN_OPTIONS = {
    "checkpoint", "n_jobs", "plots_visible", "progress", "random_state", "refit", "results_path", "save_artifacts", "save_charts", "selection", "tuning", "verbose",
    "workspace_path",
}


def _arguments(function: object) -> str:
    words, named = [], False
    for parameter in inspect.signature(function).parameters.values():  # type: ignore[arg-type]
        if parameter.kind is parameter.KEYWORD_ONLY and not named:
            words.append("*")
            named = True
        words.append("**" + parameter.name if parameter.kind is parameter.VAR_KEYWORD else parameter.name)
    return " ".join(words)


def test_the_public_names_load() -> None:
    assert set(nirs4all.__all__) == NAMES
    for name in NAMES:
        assert getattr(nirs4all, name) is not None


def test_the_names_of_the_api_are_those_of_the_package_and_of_core() -> None:
    assert set(api.__all__) == NAMES - {"framework", "is_gpu_available", "is_tensorflow_available"}
    for name in api.__all__:
        assert getattr(api, name) is getattr(nirs4all, name), name
    for name in ("run_multimodal", "NativeMultimodal"):
        assert getattr(nirs4all, name) is getattr(nirs4all_core, name), name


@pytest.mark.parametrize("name", ARGUMENTS)
def test_the_arguments_of_a_public_function(name: str) -> None:
    assert _arguments(getattr(nirs4all, name)) == ARGUMENTS[name]


def test_the_options_of_a_run() -> None:
    assert set(RunOptions.__annotations__) == RUN_OPTIONS
