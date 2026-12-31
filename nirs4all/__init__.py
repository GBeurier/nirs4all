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
    from nirs4all_core._charts import compare_preprocessings
    from nirs4all_core._conformal import apply_calibration, calibrate_predictions
    from nirs4all_core._generator import expand_recipe, generate_variants, get_keyword_registry
    from nirs4all_core._metrics import diagnostics
    from nirs4all_core._native import UnsupportedRecipe
    from nirs4all_core._native_multimodal import NativeMultimodal, run_multimodal
    from nirs4all_core._native_pipeline import (
        bind_training_runtimes,
        command,
        generate,
        native_json,
        operator,
        prepare_python_runtime,
        prepare_r_runtime,
        resolve_python_runtime,
        resolve_r_runtime,
        restore_runtimes,
    )
    from nirs4all_core._native_workspace import workspace
    from nirs4all_core._results import open_experiment, save_experiment
    from nirs4all_core._robustness import robustness_rows
    from nirs4all_core._run_result import Predictions, RunResult
    from nirs4all_core._workspace import Workspace, create_workspace, import_workspace, open_workspace

    from ._workspace import (
        get_active_workspace,
        set_active_workspace,
    )
    from .api import (
        ExplainResult,
        PredictionInterval,
        PredictResult,
        Session,
        SessionClosedError,
        conformal_metrics,
        export_onnx_linear,
        export_onnx_neural,
        inspect_n4a,
        load_session,
        load_workspace_calibrated_result,
        load_workspace_robustness_report,
        predict_calibrated,
        robustness_report,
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
    from .data.dataset import (
        dataset,
    )
    from .utils import framework, is_gpu_available, is_tensorflow_available
    from .visualization.core_charts import (
        chart,
    )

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
    "Workspace",
    "apply_calibration",
    "bind_training_runtimes",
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
    "diagnostics",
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
    "model",
    "native_json",
    "open_experiment",
    "open_workspace",
    "operator",
    "pipeline_columns",
    "predict",
    "predict_calibrated",
    "prepare_python_runtime",
    "prepare_r_runtime",
    "resolve_python_runtime",
    "resolve_r_runtime",
    "restore_runtimes",
    "results",
    "retrain",
    "robustness",
    "robustness_report",
    "robustness_rows",
    "run",
    "run_multimodal",
    "save_experiment",
    "save_workspace_calibrated_result",
    "save_workspace_robustness_report",
    "scoring_targets",
    "session",
    "set_active_workspace",
    "trained_on",
    "training_columns",
    "transform",
    "workspace",
]
_MODULES = {
    "NativeMultimodal": "nirs4all_core._native_multimodal",
    "Predictions": "nirs4all_core._run_result",
    "RunResult": "nirs4all_core._run_result",
    "UnsupportedRecipe": "nirs4all_core._native",
    "Workspace": "nirs4all_core._workspace",
    "apply_calibration": "nirs4all_core._conformal",
    "bind_training_runtimes": "nirs4all_core._native_pipeline",
    "calibrate_predictions": "nirs4all_core._conformal",
    "command": "nirs4all_core._native_pipeline",
    "compare_preprocessings": "nirs4all_core._charts",
    "create_workspace": "nirs4all_core._workspace",
    "diagnostics": "nirs4all_core._metrics",
    "expand_recipe": "nirs4all_core._generator",
    "generate": "nirs4all_core._native_pipeline",
    "generate_variants": "nirs4all_core._generator",
    "get_keyword_registry": "nirs4all_core._generator",
    "import_workspace": "nirs4all_core._workspace",
    "native_json": "nirs4all_core._native_pipeline",
    "open_experiment": "nirs4all_core._results",
    "open_workspace": "nirs4all_core._workspace",
    "operator": "nirs4all_core._native_pipeline",
    "prepare_python_runtime": "nirs4all_core._native_pipeline",
    "prepare_r_runtime": "nirs4all_core._native_pipeline",
    "resolve_python_runtime": "nirs4all_core._native_pipeline",
    "resolve_r_runtime": "nirs4all_core._native_pipeline",
    "restore_runtimes": "nirs4all_core._native_pipeline",
    "robustness_rows": "nirs4all_core._robustness",
    "run_multimodal": "nirs4all_core._native_multimodal",
    "save_experiment": "nirs4all_core._results",
    "workspace": "nirs4all_core._native_workspace",
    "get_active_workspace": "._workspace",
    "set_active_workspace": "._workspace",
    "chart": ".visualization.core_charts",
    "dataset": ".data.dataset",
    "framework": ".utils",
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


def controller(functions: Any) -> Any:
    """Make a Python operator host from its members."""
    from .hosts import PythonHost

    return PythonHost(functions)


def load_model(path: Any) -> Any:
    """Load a trusted model with the Python host used by predict."""
    from .api.core_model import core_model

    return core_model(path)


def change_spectra(datasets: Any, scenario: dict[str, Any], *, sources: Any = None, methods_library_path: Any = None, cli: Any = None) -> list[dict[str, Any]]:
    """Apply one robustness scenario to the spectra of each dataset."""
    from nirs4all_core import _robustness

    from .api.core_run import record_of
    from .data.dataset import SpectroDataset

    rows = [record_of(data) if isinstance(data, SpectroDataset) else data for data in datasets]
    return _robustness.change_spectra(rows, scenario, sources=sources, methods_library_path=methods_library_path, cli=cli)


def pipeline_columns(recipe: Any, data: Any, source_id: str | None = None) -> dict[str, Any]:
    """Describe the columns before and after each step without fitting."""
    from nirs4all_core import _pipeline_columns

    from .api.core_run import record_of
    from .data.dataset import SpectroDataset
    from .hosts import PythonHost

    if isinstance(data, SpectroDataset):
        data = record_of(data)
    return _pipeline_columns.pipeline_columns(data, recipe, source_id=source_id, host=PythonHost())


def training_columns(object: Any, data: Any) -> Any:
    """Find the columns of the training in new data."""
    from nirs4all_core import _training_columns
    from nirs4all_core._run_result import RunResult

    from .api.core_run import record_of
    from .api.session import Session
    from .data.dataset import SpectroDataset

    if isinstance(data, SpectroDataset):
        data = record_of(data)
    if isinstance(object, SpectroDataset):
        object = record_of(object)
    elif isinstance(object, (RunResult, Session)):
        object = model(object)
    return _training_columns.training_columns(data, object)


def trained_on(object: Any, data: Any) -> bool:
    """Whether a model trained on the same samples and values."""
    from .api.core_run import record_of

    return model(object).trained_on(record_of(data))


def scoring_targets(prediction: Any, values: Any, validity_mask: Any = None) -> Any:
    """Use the target cuts learned by this model."""
    return prediction.scoring_targets(values, validity_mask)


def results(object: Any, what: str = "top", **options: Any) -> Any:
    """Read or rank the results of a run, session, experiment or workspace."""
    from nirs4all_core._native_pipeline import NativePipeline, command
    from nirs4all_core._results import Experiment
    from nirs4all_core._run_result import Predictions, RunResult
    from nirs4all_core._workspace import Workspace

    from .api.session import Session

    if isinstance(object, Session):
        object = object._trained()
    if isinstance(object, NativePipeline):
        return command("results", record={"model": object._record, "request": {"name": what, **options}})["rows"]
    if what in ("classes", "steps", "notes") and isinstance(object, RunResult):
        model = {"runs": [run._record for run in object.pipelines], "warnings": object._failures, "failed": object.failed_recipes}
        return command("results", record={"model": model, "request": {"name": what, **options}})["rows"]
    if isinstance(object, Workspace):
        rows = object.predictions()
    elif isinstance(object, Experiment):
        rows = Predictions(object.view, runs={object.index["run_id"]: object})
    else:
        rows = object.predictions
    if what in ("top", "query"):
        return rows._ask(what, **options)
    if what == "best":
        return {key: rows._row(value) if isinstance(value, dict) else value for key, value in rows._answers(what, **options).items()}
    return rows._answers(what, **options)


def model(object: Any, row: Any = None) -> Any:
    """Select the final model of a result or of a row."""
    from .api.core_model import core_model

    fitted = core_model(object, row)
    if fitted is None:
        raise ValueError("Give a trained model, its run, or its file")
    return fitted


def export(object: Any, path: Any) -> Any:
    """Write the trained model to a file."""
    return model(object).export(path)
