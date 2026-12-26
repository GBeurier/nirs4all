"""Methods bindings and host controllers, loaded on first use."""
from types import ModuleType
from typing import Any

from .._upstreams import require_upstream

__all__ = [
    "MethodsTerminalPredictionReceipt",
    "MethodsTerminalPredictionResult",
    "NativeFoldHpoState",
    "UnsupportedRecipe",
    "configure_methods_runtime",
    "execute_loaded_methods_portable_refit_replay_v3_json",
    "execute_loaded_methods_predictor_replay_json",
    "execute_methods_cv_refit_terminal_predict",
    "execute_methods_cv_refit_terminal_predict_json",
    "execute_methods_portable_full_refit",
    "execute_methods_portable_full_refit_json",
    "execute_methods_training",
    "execute_methods_training_json",
    "generated_sample_ids_json",
    "inspect_methods_role_pipeline_params",
    "methods_pls_role_pipeline_contract",
    "n4m_host_controller_specs",
    "n4m_host_controller_specs_json",
    "n4m_terminal_procedure_refs_json",
    "n4m_terminal_procedure_role_refs_json",
    "native_fold_hpo_state_from_package",
    "native_fold_hpo_state_from_package_json",
    "explain_pipeline_json",
    "predict_pipeline_json",
    "replay_loaded_methods_portable_refit_package_v3",
    "replay_loaded_methods_predictor_package",
    "run_cv_refit_methods_in_process",
    "run_numerical_procedure_json",
    "run_pipeline_json",
    "run_procedure_json",
    "validate_native_fold_hpo_state_json",
    "validate_plan",
]


def module() -> ModuleType:
    """Resolve the installed Methods package for upstream numerical APIs."""
    return require_upstream("methods")


def __getattr__(name: str) -> Any:
    if name in __all__:
        from importlib import import_module

        return getattr(import_module("._api", __name__), name)
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(module(), name)
