"""The functions of nirs4all: train, predict, explain and calibrate. Core runs all of them."""

from ._trained import trained
from .archive import inspect_n4a
from .calibrate import (
    calibrate,
    conformal_metrics,
    load_workspace_calibrated_result,
    predict_calibrated,
    save_workspace_calibrated_result,
)
from .explain import explain
from .onnx import export_onnx_linear, export_onnx_neural
from .predict import predict
from .results import ExplainResult, PredictionInterval, PredictResult
from .retrain import retrain
from .robustness import (
    load_workspace_robustness_report,
    robustness,
    robustness_report,
    save_workspace_robustness_report,
)
from .run import run
from .session import Session, SessionClosedError, load_session, session
from .transform import transform

__all__ = [
    "ExplainResult",
    "PredictResult",
    "PredictionInterval",
    "Session",
    "SessionClosedError",
    "calibrate",
    "conformal_metrics",
    "explain",
    "export_onnx_linear",
    "export_onnx_neural",
    "inspect_n4a",
    "load_session",
    "load_workspace_calibrated_result",
    "load_workspace_robustness_report",
    "predict",
    "predict_calibrated",
    "retrain",
    "robustness",
    "robustness_report",
    "run",
    "save_workspace_calibrated_result",
    "save_workspace_robustness_report",
    "session",
    "trained",
    "transform",
]
