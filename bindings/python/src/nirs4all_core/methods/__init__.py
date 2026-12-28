"""Methods bindings, loaded on first use."""
from types import ModuleType
from typing import Any

from .._upstreams import require_upstream

__all__ = [
    "UnsupportedRecipe",
    "generated_sample_ids_json",
    "inspect_methods_role_pipeline_params",
    "methods_pls_role_pipeline_contract",
    "n4m_host_controller_specs",
    "n4m_host_controller_specs_json",
    "n4m_terminal_procedure_refs_json",
    "n4m_terminal_procedure_role_refs_json",
    "explain_pipeline_json",
    "predict_pipeline_json",
    "run_numerical_procedure_json",
    "run_pipeline_json",
    "run_procedure_json",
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
