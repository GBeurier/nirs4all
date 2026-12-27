"""The functions of nirs4all: train, predict, explain and calibrate. Core runs all of them."""

from nirs4all_core import (
    NativeMultimodal,
    Predictions,
    RunResult,
    calibrate_predictions,
    open_experiment,
    run_multimodal,
    save_experiment,
)
from nirs4all_core import generate as generate_variants
from nirs4all_core.generator import recipe_keywords as get_keyword_registry
from nirs4all_core.methods import UnsupportedRecipe

from .archive import inspect_n4a
from .calibrate import (
    calibrate,
    conformal_metrics,
    load_workspace_calibrated_result,
    predict_calibrated,
    save_workspace_calibrated_result,
)
from .explain import explain
from .onnx import export_onnx_linear
from .predict import predict
from .results import ExplainResult, PredictionInterval, PredictResult
from .retrain import retrain
from .robustness import (
    load_workspace_robustness_report,
    robustness,
    robustness_rows,
    save_workspace_robustness_report,
)
from .run import run
from .session import Session, SessionClosedError, load_session, session
from .transform import transform

__all__ = [
    "ExplainResult",
    "NativeMultimodal",
    "PredictResult",
    "PredictionInterval",
    "Predictions",
    "RunResult",
    "Session",
    "SessionClosedError",
    "UnsupportedRecipe",
    "calibrate",
    "calibrate_predictions",
    "conformal_metrics",
    "explain",
    "export_onnx_linear",
    "generate_variants",
    "get_keyword_registry",
    "inspect_n4a",
    "load_session",
    "load_workspace_calibrated_result",
    "load_workspace_robustness_report",
    "open_experiment",
    "predict",
    "predict_calibrated",
    "retrain",
    "robustness",
    "robustness_rows",
    "run",
    "run_multimodal",
    "save_experiment",
    "save_workspace_calibrated_result",
    "save_workspace_robustness_report",
    "session",
    "transform",
]
