"""Names that left nirs4all in 1.11: what a stored recipe reads instead, and what the error of an import says."""

import sys
import warnings
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from typing import Any

#: The operators that ``AOMPLSRegressor`` and ``POPPLSRegressor`` of 1.10 tried by default.
_AOM_BANK = ["identity", ["detrend_poly", [1]], ["detrend_poly", [2]], ["savgol_smooth", [5, 2]], ["savgol_smooth", [7, 2]], ["savgol_derivative", [7, 2, 1]],
             ["savgol_derivative", [11, 2, 2]], ["norris_williams", [5, 5, 1]], ["finite_difference", [1]]]
#: Read as another class, with the defaults of 1.10 written out.
_OLD_STEPS: dict[str, tuple[str, dict[str, Any]]] = {
    **dict.fromkeys(("StandardNormalVariate", "SNV", "MethodsSNV"), ("n4m:preprocessing.scatter.snv", {})),
    "SavitzkyGolay": ("n4m:preprocessing.derivatives.savitzky_golay", {"window_length": 11, "polyorder": 3, "mode": "interp"}),
    "IdentityTransformer": ("sklearn.preprocessing.FunctionTransformer", {}),
    **{name: (f"n4m.model_selection.aom_search.{name}", {"max_components": 3, "cv": 3, "operators": _AOM_BANK}) for name in ("AOMPLSRegressor", "POPPLSRegressor")},
}
#: Refused, with the name to write in ``n4m``. The AOM-Ridge models were measured on the same operators, folds and penalties.
REPLACEMENTS = {
    "AOMRidgeRegressor": "roles.AOMRidgeSuperblock, or AOMRidgeGlobal, AOMRidgeActiveSuperblock, AOMRidgeMKLSuperblock for another selection",
    "AOMRidgePLS": "roles.AOMRidgePLSSuperblock(ridge_space='scores')",
    "AOMRidgePLSCV": "roles.AOMRidgePLSSuperblock(ridge_space='scores', block_scaling='none')",
    "AOMMultiKernelRidge": "roles.AOMRidgeMKLSuperblock(block_scaling='trace')",
    "AOMKernelizer": "roles.AOMRidgeMKLSuperblock(block_scaling='trace', weight_strategy='uniform', mkl_top_k=9, return_kernels=True)",
    "AOMPLSClassifier": "roles.AOMPLSDA",
    "POPPLSClassifier": "roles.AOMPLSDA(selection='per_component')",
    "AOMRidgeClassifier": "roles.AOMRidgeClassifier",
    **{f"{name}PLSRidge": f"roles.AOMChainRidgePLS(policy='{policy}')" for name, policy in (("SingleChain", "single"), ("HardAOMChain", "hard"), ("SoftAOMChain", "soft"))},
    "AOMRidgeBlender": "roles.AOMRidgeBlender for a fast blend, or for the same errors the stack in the migration guide to 1.11",
    "AOMRidgeAutoSelector": "roles.AOMRidgeGlobal and AOMPLS in a search over the preprocessing, as in the migration guide to 1.11",
    "FastAOMPLSRidge": "roles.AOMPLS after a choice between no SNV and SNV, as in the migration guide to 1.11",
    "AOMPLSAomlibRegressor": "model_selection.aom_search.AOMPLSRegressor(max_components=n_components)",
    "MethodsPLS": "roles.PLSRegression(scale_x=True)",
    "savgol": "roles.SavitzkyGolay(window_length=11, polyorder=3, mode='interp')",
}
_NO_REPLACEMENT = (
    "AOMMultiBranchMKL AOMLocalRidge SparseMultiKernelRidge FastAOMConfig "
    "LinearSpectralOperator IdentityOperator SavitzkyGolayOperator DetrendProjectionOperator ComposedOperator NorrisWilliamsOperator FiniteDifferenceOperator WhittakerOperator "
    "default_operator_bank default_bank compact_bank extended_bank bank_by_name")
_NAMES = {*_OLD_STEPS, *REPLACEMENTS, *_NO_REPLACEMENT.split()}
AOM_MODULES = ("nirs4all.operators.models._aom_nirs", "nirs4all.operators.models.sklearn.aom_", "nirs4all.operators.models.sklearn.pop_")


def _message(path: str) -> str | None:
    module, _, name = path.rpartition(".")
    if not module.startswith("nirs4all.operators") or name not in _NAMES and not module.startswith(AOM_MODULES):
        return None
    now, (method, defaults) = REPLACEMENTS.get(name), _OLD_STEPS.get(name, ("", {}))
    if method:
        method = f"n4m.roles.{import_module('n4m.roles').method_class(method[4:]).__name__}" if method.startswith("n4m:") else method
        return f"{path} left nirs4all in 1.11. Use {method}({', '.join(f'{key}={value!r}' for key, value in defaults.items())})."
    return f"{path} left nirs4all in 1.11. " + (f"Use n4m.{now}." if now else "It has no replacement.")


def current_step(path: str, params: dict[str, Any], archive: bool = False) -> dict[str, Any] | None:
    """The step to read for an old class, None for another name. A recipe gets a warning or a refusal, an ``archive`` neither."""
    if (message := _message(path)) is None:
        return None
    if (old := _OLD_STEPS.get(path.rpartition(".")[2])) is None or params.get("axis", 1) != 1:  # n4m has no SNV of the columns
        if archive:
            return None
        raise ValueError(message if old is None else f"{path}(axis={params['axis']}) left nirs4all in 1.11. It has no replacement.")
    if not archive:
        warnings.warn(f"{message} This recipe is read in this way, with the values that it gives.", UserWarning, stacklevel=2)
    # These four never had an effect, and ``operators=None`` meant the bank of 1.10.
    given = {key: value for key, value in params.items() if key not in ("copy", "axis", "scale_x", "scale_y") and (key != "operators" or value is not None)}
    return {"class": old[0], "params": {**old[1], **given}}


def missing_name(module: str) -> Any:
    """The ``__getattr__`` of a module that lost names. An import shows the text of an ``ImportError``, not of an ``AttributeError``."""
    def refuse(name: str) -> Any:
        message = _message(f"{module}.{name}") if name in _NAMES else None
        raise ImportError(message, name=module) if message else AttributeError(f"module {module!r} has no attribute {name!r}")
    return refuse


#: Modules that left: an import from one of them gives the text above in place of a ``ModuleNotFoundError``.
for _gone in ("transforms.scalers", "methods", "methods.n4m_ops", *(f"models.sklearn.{_name}" for _name in (
        "aom_fast", "aom_pls", "aom_pls_aomlib", "aom_pls_classifier", "aom_ridge", "pop_pls", "pop_pls_classifier"))):
    _module: Any = module_from_spec(ModuleSpec(f"nirs4all.operators.{_gone}", None))
    _module.__getattr__ = missing_name(_module.__name__)
    sys.modules[_module.__name__] = _module
