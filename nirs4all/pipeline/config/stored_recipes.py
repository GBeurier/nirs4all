"""Write the defaults of the ``n4m`` classes in a stored recipe, which then says what was trained even if a default changes later."""

import contextlib
import importlib
import inspect
from typing import Any

from nirs4all.operators._removed_names import _AOM_BANK

from . import component_serialization as components

_AOM = {"max_components": 3, "cv": 3}
_AOM_ROLE = {**_AOM, "op_kinds": [0, 7, 7, 8, 8, 9, 9, 10, 15], "param_offsets": [0, 0, 1, 2, 4, 6, 9, 12, 15, 16],
             "op_params": [1, 2, 5, 2, 7, 2, 7, 2, 1, 11, 2, 2, 5, 5, 1, 1]}
#: A ``class`` replaces a class that has no option for what 1.10.0 did: only the role can still centre in the same way.
_ROBUST = {"class": "n4m:models.regularized.robust_pls", "huber_k": 1.345, "max_irls_iter": 5, "preset": "chemometrics_1_4_4"}
#: The defaults of n4m 1.10.0 that changed later. ``scripts/ci/check_published_defaults.py`` finds the ones that are missing.
DEFAULTS_1_10: dict[str, dict[str, Any]] = {
    **dict.fromkeys(("n4m.roles.AOMPLS", "n4m.roles.POPPLS"), _AOM_ROLE),
    **dict.fromkeys(("n4m._impl.native_sweeps.NativeAOMPLSRegressor", "n4m._impl.native_sweeps.NativePOPPLSRegressor"), {**_AOM, "operators": _AOM_BANK}),
    **dict.fromkeys(("n4m.roles.AOMChainRidgePLS", "n4m.roles.AOMPLSSuperblock", "n4m.roles.AOMRidgePLSSuperblock"), {"pls_components": [2]}),
    **dict.fromkeys(("n4m.roles.RobustPLS", "n4m._impl.native_sweeps.NativeRobustPLSRegressor"), _ROBUST),
    **dict.fromkeys(("n4m.RobustPLS", "pls4all.sklearn._in_sample.RobustPLSRegression"), {**_ROBUST, "max_irls_iter": 20}),
    **dict.fromkeys(("n4m.roles.BiPLS", "n4m.roles.SwpaPLS", "n4m._impl.selection.BiPLS", "pls4all.sklearn._selection.BiPLSSelector"), {"n_components": 2}),
    **dict.fromkeys(("n4m.roles.YOutlierFilter", "n4m._impl.filters.YOutlierFilter"), {"threshold": 1.5}),
    **dict.fromkeys(("n4m.roles.RandomSubspacePLS", "pls4all.sklearn._in_sample.RandomSubspacePLSRegression"), {"features_per_subspace": 10}),
    "n4m.RidgePLS": {"ridge_lambda": 1.0, "scale_x": False}, "n4m.SparseSIMPLS": {"class": "pls4all.sklearn.SparseSimplsRegression"},
    "n4m.roles.LWPLS": {"lambda_in_similarity": 0.0}, "n4m.roles.SparsePLSDA": {"classifier": "indicator"},
    "pls4all.sklearn._classifiers_extras.SparsePLSDAClassifier": {"class": "n4m:models.sparse.sparse_pls_da", "classifier": "indicator"},
    **dict.fromkeys(("n4m.roles.REP", "n4m._impl.selection.REP", "pls4all.sklearn._selection.REPSelector"), {"vip_threshold": 1.0}),
}
#: Options of the AOM classes of 1.10.0 that had no effect and no longer exist.
REMOVED = {"center_x", "scale_x", "center_y", "scale_y"}


def _methods_class(name: str, params: dict[str, Any]) -> Any:
    """The ``n4m`` class that a recipe names, or None."""
    with contextlib.suppress(ImportError, AttributeError, KeyError, ValueError):
        if method := name[4:] if name.startswith("n4m:") else components._portable_role(name, params):
            return components._n4m_role_class(method)
        module, _, attribute = components.build_aliases.get(name, name).rpartition(".")
        if module.split(".")[0] in {"n4m", "pls4all"} and inspect.isclass(found := getattr(importlib.import_module(module), attribute)):
            return found
    return None


def _complete(cls: Any, name: str, given: dict[str, Any], published: bool) -> dict[str, Any]:
    """Every parameter of a class, without those that its preset or another option decides: n4m would refuse them once their default changes."""
    old = DEFAULTS_1_10.get(name) or DEFAULTS_1_10.get(f"{cls.__module__}.{cls.__qualname__}", {}) if published else {}
    cls = _methods_class(old["class"], {}) if "class" in old else cls
    signature = inspect.signature(cls.__init__).parameters
    # ``operators=None`` of 1.10.0 is in the table: it meant the bank of 1.10.0.
    given = {**components.portable_model_defaults.get(name, {}), **{key: value for key, value in given.items() if (key in signature or key not in REMOVED) and (value is not None or key not in old)}}
    defaults = components._serialize({key: item.default for key, item in signature.items() if item.default is not item.empty}, components._Scope.ARGUMENT)
    values = {**defaults, **old, **given}
    method = components._role_descriptors().get(cls, {"presets": [], "params": []})
    decided = {key for preset in method["presets"] if preset["id"] == values.get("preset") for key in (*preset["fixed"], *preset["defaults"])} - old.keys()
    decided |= {item["name"] for item in method["params"] if (when := item.get("active_when")) and values.get(when["parameter"]) not in when["values"]}
    return {key: value for key, value in values.items() if key in given or key not in decided}


def write_defaults(value: Any, published: bool = False) -> Any:
    """Complete each ``n4m`` step of a serialized recipe, with the defaults of 1.10.0 if ``published``, else with the present ones."""
    from nirs4all.pipeline.dagml.host_finetune import is_host_finetune

    if isinstance(value, list):
        return [write_defaults(item, published) for item in value]
    if isinstance(value, dict):
        value = {key: item if key in components._DESCRIPTIVE_KEYS or key in (*components._COMPONENT_KEYS, "enum") else write_defaults(item, published) for key, item in value.items()}
        if published and isinstance(tuning := value.get("finetune_params"), dict) and is_host_finetune(tuning):
            value["finetune_params"] = {"eval_mode": "best", **tuning}  # 1.10.0 ranked a trial by its best fold.
    name, given = (value.get("class"), value.get("params") or {}) if isinstance(value, dict) else (value, {})
    if not isinstance(name, str) or not components.GENERATION_KEYWORDS.isdisjoint(given):
        return value
    if name == "n4m.Selector":  # It passes ``method_params`` to the class of its method.
        own = given.get("method_params") or {}
        params = write_defaults({"class": f"n4m:{given.get('method')}", "params": own}, published)["params"]
        if given.get("n_components") is not None and "n_components" not in own:
            params.pop("n_components", None)
        return {**value, "params": {**given, "method_params": params}}
    if (cls := _methods_class(name, given)) is None:
        return value
    params = _complete(cls, name, given, published)
    return {**(value if isinstance(value, dict) else {}), "class": params.pop("class", name), "params": params}
