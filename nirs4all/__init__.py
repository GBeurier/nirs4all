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
    from nirs4all_core import (
        Workspace,
        apply_calibration,
        bind_training_runtimes,
        command,
        create_workspace,
        diagnostics,
        expand_recipe,
        generate,
        native_json,
        open_workspace,
        operator,
        prepare_python_runtime,
        prepare_r_runtime,
        resolve_python_runtime,
        resolve_r_runtime,
        restore_runtimes,
    )
    from ._workspace import (
        get_active_workspace,
        set_active_workspace,
    )
    from .visualization.core_charts import (
        chart,
    )
    from .data.dataset import (
        dataset,
    )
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
        robustness_report,
        robustness_rows,
        run_multimodal,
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
    "Workspace",
    "apply_calibration",
    "bind_training_runtimes",
    "calibrate",
    "calibrate_predictions",
    "change_spectra",
    "chart",
    "command",
    "conformal_metrics",
    "controller",
    "create_workspace",
    "dataset",
    "diagnostics",
    "expand_recipe",
    "explain",
    "export",
    "export_onnx_linear",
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
    "Workspace": "nirs4all_core",
    "apply_calibration": "nirs4all_core",
    "bind_training_runtimes": "nirs4all_core",
    "command": "nirs4all_core",
    "create_workspace": "nirs4all_core",
    "diagnostics": "nirs4all_core",
    "expand_recipe": "nirs4all_core",
    "generate": "nirs4all_core",
    "native_json": "nirs4all_core",
    "open_workspace": "nirs4all_core",
    "operator": "nirs4all_core",
    "prepare_python_runtime": "nirs4all_core",
    "prepare_r_runtime": "nirs4all_core",
    "resolve_python_runtime": "nirs4all_core",
    "resolve_r_runtime": "nirs4all_core",
    "restore_runtimes": "nirs4all_core",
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


def import_workspace(archive: Any, path: Any) -> Any:
    """Restore a workspace snapshot in a new folder."""
    import nirs4all_core

    return nirs4all_core.import_workspace(archive, path)


def workspace(path: Any, operation: str, *, read_only: bool = False, **fields: Any) -> Any:
    """Run one operation on a workspace and return its result."""
    import nirs4all_core

    return nirs4all_core.native_workspace(path, operation, read_only=read_only, **fields)["result"]


def change_spectra(datasets: Any, scenario: dict[str, Any], *, sources: Any = None, methods_library_path: Any = None, cli: Any = None) -> list[dict[str, Any]]:
    """Apply one robustness scenario to the spectra of each dataset."""
    import nirs4all_core

    from .api.core_run import record_of
    from .data.dataset import SpectroDataset

    rows = [record_of(data) if isinstance(data, SpectroDataset) else data for data in datasets]
    return nirs4all_core.change_spectra(rows, scenario, sources=sources, methods_library_path=methods_library_path, cli=cli)


def pipeline_columns(recipe: Any, data: Any, source_id: str | None = None) -> dict[str, Any]:
    """Describe the columns before and after each step without fitting."""
    import nirs4all_core

    from .api.core_run import record_of
    from .data.dataset import SpectroDataset
    from .hosts import PythonHost

    if isinstance(data, SpectroDataset):
        data = record_of(data)
    return nirs4all_core.pipeline_columns(data, recipe, source_id=source_id, host=PythonHost())


def training_columns(object: Any, data: Any) -> Any:
    """Find the columns of the training in new data."""
    import nirs4all_core

    from .api.core_run import record_of
    from .api.session import Session
    from .data.dataset import SpectroDataset

    if isinstance(data, SpectroDataset):
        data = record_of(data)
    if isinstance(object, SpectroDataset):
        object = record_of(object)
    elif isinstance(object, (nirs4all_core.RunResult, Session)):
        object = model(object)
    return nirs4all_core.training_columns(data, object)


def trained_on(object: Any, data: Any) -> bool:
    """Whether a model trained on the same samples and values."""
    from .api.core_run import record_of

    return model(object).trained_on(record_of(data))


def scoring_targets(prediction: Any, values: Any, validity_mask: Any = None) -> Any:
    """Use the target cuts learned by this model."""
    return prediction.scoring_targets(values, validity_mask)


def results(object: Any, what: str = "top", **options: Any) -> Any:
    """Read or rank the results of a run, session, experiment or workspace."""
    from nirs4all_core import Experiment, Predictions, RunResult, Workspace, command

    from .api.session import Session

    if isinstance(object, Session):
        object = object._trained()
    if what in ("classes", "steps", "notes") and isinstance(object, RunResult):
        model = {"runs": [run._record for run in object.pipelines], "warnings": object._failures, "failed": object.failed_recipes}
        return command("results", record={"model": model, "request": {"name": what, **options}})["rows"]
    if isinstance(object, Workspace):
        rows = object.predictions()
    elif isinstance(object, Experiment):
        rows = Predictions(object.view)
    else:
        rows = object.predictions
    if what in ("top", "query"):
        return rows._ask(what, **options)
    return rows._answers(what, **options)


def model(object: Any, row: Any = None) -> Any:
    """Select the final model of a result or of a row."""
    from nirs4all_core import Experiment, RunResult, Workspace

    from .api.core_model import core_model
    from .api.session import Session

    if isinstance(object, Session):
        object = object._trained()
    if isinstance(row, str):
        row = {"run_id": row}
    if isinstance(object, Workspace):
        if not row or not row.get("run_id"):
            raise ValueError("Name the run of the workspace")
        object = object.experiment(row["run_id"])
    if isinstance(object, Experiment):
        object = object.model_archive
    if isinstance(object, RunResult) and row is not None:
        return object.model_of(row)
    fitted = core_model(object)
    if fitted is None:
        raise ValueError("Give a trained model, its run, or its file")
    return fitted


def export(object: Any, path: Any) -> Any:
    """Write the trained model to a file."""
    return model(object).export(path)


def save_experiment(object: Any, destination: Any, model_archive: Any = None, **identity: Any) -> Any:
    """Save a run or an existing native results folder as an experiment."""
    import nirs4all_core

    if isinstance(object, nirs4all_core.RunResult):
        object.save(destination)
        return nirs4all_core.open_experiment(destination)
    if identity:
        return nirs4all_core.save_experiment(object, destination, model_archive=model_archive, **identity)
    nirs4all_core.command("save_experiment", {"input": object, "destination": destination, "archive": model_archive})
    return nirs4all_core.open_experiment(destination)
