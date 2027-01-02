"""The functions of nirs4all: train, predict, explain and calibrate. Core runs all of them."""

from nirs4all._reading import create_workspace, import_workspace, open_results, open_workspace, predictions

from ._trained import trained
from .archive import inspect_n4a
from .calibrate import (
    calibrate,
    conformal_metrics,
    load_workspace_calibrated_result,
    predict_calibrated,
    save_workspace_calibrated_result,
)
from .core_model import export, load_model
from .explain import explain
from .onnx import export_onnx_linear, export_onnx_neural
from .predict import predict
from .results import ExplainResult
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
    "Session",
    "SessionClosedError",
    "calibrate",
    "conformal_metrics",
    "create_workspace",
    "explain",
    "export",
    "export_onnx_linear",
    "export_onnx_neural",
    "import_workspace",
    "inspect_n4a",
    "load_model",
    "load_session",
    "load_workspace_calibrated_result",
    "load_workspace_robustness_report",
    "open_results",
    "open_workspace",
    "predict",
    "predict_calibrated",
    "predictions",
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
