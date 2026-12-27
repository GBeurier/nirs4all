"""Pipelines for near-infrared spectroscopy and other measurements.

Core runs the pipelines: folds, search, selection, scores, workspaces and `.n4a` files. This package is its Python binding.
It reads Python objects, and runs the operators of Python libraries for Core.

Example:
    >>> import nirs4all
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from sklearn.preprocessing import MinMaxScaler
    >>>
    >>> result = nirs4all.run([MinMaxScaler(), PLSRegression(10)], "sample_data/regression.yaml")
    >>> result.best_rmse
    >>> result.export("model.n4a")
    >>> nirs4all.predict("model.n4a", new_spectra)
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "1.11.0"

if TYPE_CHECKING:
    from .api import (
        ExplainResult,
        NativeMultimodal,
        PredictionInterval,
        Predictions,
        PredictResult,
        RunResult,
        Session,
        SessionClosedError,
        UnsupportedRecipe,
        calibrate_predictions,
        conformal_metrics,
        export_onnx_linear,
        generate_variants,
        get_keyword_registry,
        inspect_n4a,
        load_session,
        load_workspace_calibrated_result,
        load_workspace_robustness_report,
        open_experiment,
        predict_calibrated,
        robustness_rows,
        run_multimodal,
        save_experiment,
        save_workspace_calibrated_result,
        save_workspace_robustness_report,
    )
    from .api.calibrate import calibrate as calibrate
    from .api.explain import explain as explain
    from .api.predict import predict as predict
    from .api.retrain import retrain as retrain
    from .api.robustness import robustness as robustness
    from .api.run import run as run
    from .api.session import session as session
    from .api.transform import transform as transform
    from .utils import framework, is_gpu_available, is_tensorflow_available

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
    "framework",
    "generate_variants",
    "get_keyword_registry",
    "inspect_n4a",
    "is_gpu_available",
    "is_tensorflow_available",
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
_FROM_UTILS = {"framework", "is_gpu_available", "is_tensorflow_available"}


def __getattr__(name: str) -> Any:
    """Load a name at its first use: `import nirs4all` alone loads no library."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".utils" if name in _FROM_UTILS else ".api", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
