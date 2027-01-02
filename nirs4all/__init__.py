"""Pipelines for near-infrared spectroscopy and other measurements.

Core runs the pipelines: folds, search, selection, scores, workspaces and `.n4a` files. This package is its Python binding.
It reads Python objects, and runs the operators of Python libraries for Core.

Example:
    >>> import nirs4all
    >>> from sklearn.cross_decomposition import PLSRegression
    >>> from sklearn.preprocessing import MinMaxScaler
    >>>
    >>> result = nirs4all.run([MinMaxScaler(), PLSRegression(10)], "sample_data/regression.yaml")
    >>> result.best.score("rmse", "test")
    >>> result.export("model.n4a")
    >>> nirs4all.predict("model.n4a", new_spectra)
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "1.11.1"

if TYPE_CHECKING:
    from nirs4all_core._charts import compare_preprocessings
    from nirs4all_core._conformal import apply_calibration, calibrate_predictions
    from nirs4all_core._generator import expand_recipe, generate_variants, get_keyword_registry
    from nirs4all_core._models import Model, Models
    from nirs4all_core._native import UnsupportedRecipe
    from nirs4all_core._native_pipeline import (
        command,
        generate,
        native_json,
        operator,
    )
    from nirs4all_core._native_workspace import workspace
    from nirs4all_core._predictions import Predictions
    from nirs4all_core._results import Results
    from nirs4all_core._robustness import robustness_rows
    from nirs4all_core._workspace import Workspace

    from ._workspace import (
        get_active_workspace,
        set_active_workspace,
    )
    from .api import (
        ExplainResult,
        Session,
        SessionClosedError,
        conformal_metrics,
        create_workspace,
        export,
        export_onnx_linear,
        export_onnx_neural,
        import_workspace,
        inspect_n4a,
        load_model,
        load_session,
        load_workspace_calibrated_result,
        load_workspace_robustness_report,
        open_results,
        open_workspace,
        predict_calibrated,
        predictions,
        robustness_report,
        save_workspace_calibrated_result,
        save_workspace_robustness_report,
        trained,
    )
    from .api.calibrate import calibrate as calibrate
    from .api.explain import explain as explain
    from .api.predict import predict as predict
    from .api.retrain import retrain as retrain
    from .api.robustness import robustness as robustness
    from .api.run import run as run
    from .api.session import session as session
    from .api.transform import transform as transform
    from .data.dataset import (
        dataset,
    )
    from .hosts.controllers import controller, register_controller
    from .utils import framework, is_gpu_available, is_tensorflow_available
    from .visualization.core_charts import (
        chart,
    )

__all__ = [
    "ExplainResult",
    "Model",
    "Models",
    "Predictions",
    "Results",
    "Session",
    "SessionClosedError",
    "UnsupportedRecipe",
    "Workspace",
    "apply_calibration",
    "calibrate",
    "calibrate_predictions",
    "change_spectra",
    "chart",
    "command",
    "compare_preprocessings",
    "conformal_metrics",
    "controller",
    "create_workspace",
    "dataset",
    "expand_recipe",
    "explain",
    "export",
    "export_onnx_linear",
    "export_onnx_neural",
    "framework",
    "generate",
    "generate_variants",
    "get_active_workspace",
    "get_keyword_registry",
    "import_workspace",
    "inspect_n4a",
    "is_gpu_available",
    "is_tensorflow_available",
    "load_model",
    "load_session",
    "load_workspace_calibrated_result",
    "load_workspace_robustness_report",
    "native_json",
    "open_results",
    "open_workspace",
    "operator",
    "pipeline_columns",
    "predict",
    "predict_calibrated",
    "predictions",
    "register_controller",
    "retrain",
    "robustness",
    "robustness_report",
    "robustness_rows",
    "run",
    "save_workspace_calibrated_result",
    "save_workspace_robustness_report",
    "session",
    "set_active_workspace",
    "trained",
    "trained_on",
    "training_columns",
    "transform",
    "workspace",
]
_MODULES = {
    "Model": "nirs4all_core._models",
    "Models": "nirs4all_core._models",
    "Predictions": "nirs4all_core._predictions",
    "Results": "nirs4all_core._results",
    "UnsupportedRecipe": "nirs4all_core._native",
    "Workspace": "nirs4all_core._workspace",
    "apply_calibration": "nirs4all_core._conformal",
    "calibrate_predictions": "nirs4all_core._conformal",
    "command": "nirs4all_core._native_pipeline",
    "compare_preprocessings": "nirs4all_core._charts",
    "expand_recipe": "nirs4all_core._generator",
    "generate": "nirs4all_core._native_pipeline",
    "generate_variants": "nirs4all_core._generator",
    "get_keyword_registry": "nirs4all_core._generator",
    "native_json": "nirs4all_core._native_pipeline",
    "operator": "nirs4all_core._native_pipeline",
    "robustness_rows": "nirs4all_core._robustness",
    "workspace": "nirs4all_core._native_workspace",
    "create_workspace": "._reading",
    "import_workspace": "._reading",
    "open_results": "._reading",
    "open_workspace": "._reading",
    "predictions": "._reading",
    "get_active_workspace": "._workspace",
    "set_active_workspace": "._workspace",
    "chart": ".visualization.core_charts",
    "controller": ".hosts.controllers",
    "dataset": ".data.dataset",
    "framework": ".utils",
    "register_controller": ".hosts.controllers",
    "is_gpu_available": ".utils",
    "is_tensorflow_available": ".utils",
}


def __getattr__(name: str) -> Any:
    """Load a name at its first use: `import nirs4all` alone loads no library."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES.get(name, ".api"), __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def change_spectra(datasets: Any, scenario: dict[str, Any], *, sources: Any = None, methods_library_path: Any = None, cli: Any = None) -> list[Any]:
    """Apply one robustness scenario to the spectra of each dataset. The answer has one `nirs4all_io.Dataset` for each one."""
    from nirs4all_core import _robustness

    from .data.dataset import SpectroDataset

    rows = [data.declared() if isinstance(data, SpectroDataset) else data for data in datasets]
    return _robustness.change_spectra(rows, scenario, sources=sources, methods_library_path=methods_library_path, cli=cli)


def pipeline_columns(recipe: Any, data: Any, source_id: str | None = None) -> dict[str, Any]:
    """Describe the columns before and after each step without fitting."""
    from nirs4all_core import _pipeline_columns

    from .data.dataset import SpectroDataset
    from .hosts import PythonHost

    if isinstance(data, SpectroDataset):
        data = data.declared()
    return _pipeline_columns.pipeline_columns(data, recipe, source_id=source_id, host=PythonHost())


def training_columns(object: Any, data: Any) -> Any:
    """Find the columns of the training in new data. `object` is a model, its results, its file, or the dataset of the training."""
    from pathlib import Path

    from nirs4all_core import _training_columns

    from .api.core_model import core_model
    from .api.session import Session
    from .data.dataset import SpectroDataset

    if isinstance(data, SpectroDataset):
        data = data.declared()
    if isinstance(object, SpectroDataset):
        object = object.declared()
    elif isinstance(object, Session) or isinstance(object, (str, Path)) and str(object).lower().endswith(".n4a"):
        object = core_model(object)
    return _training_columns.training_columns(data, object)


def trained_on(object: Any, data: Any) -> bool:
    """Whether a model trained on the same samples and values."""
    from .api.core_model import fitted_model
    from .api.core_run import dataset_of

    lent = dataset_of(data).lent
    return bool(fitted_model(object, "trained_on")._fitted.trained_on((lent.header, lent.arrays)))
