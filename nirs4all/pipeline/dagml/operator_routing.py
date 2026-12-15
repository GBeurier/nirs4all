"""Operator-routing registry: dag-ml graph node → real nirs4all/sklearn operator.

Phase 2a lowers a live pipeline to compat DSL; the compiler turns each step into a graph
node carrying an operator ref + params. This module inverts that for execution: given a
node it instantiates the concrete operator a host controller fits/transforms/predicts
with. Mechanism-independent — both the CLI process-adapter and an in-process callback
route the same way.

The operator ref shape differs by node kind (verified against the compiled vertical
slice):

* ``transform``   — ``{"class": "<FQN>"}``; params live on the node.
* ``y_transform`` — ``{"class": "<FQN>", "params": {...}}``; params live on the operator.
* ``model``       — a bare short name string (``"PLSRegression"``); params on the node.

Transforms/y_transforms carry a fully-qualified class resolved by import; models carry a
short name resolved through an explicit allow-table (short names are ambiguous across
modules, so silent fuzzy resolution is refused). The transform-vs-target distinction is
the node *kind*, never the class — a bare scaler is an X transform, a ``y_processing``
scaler is a target transform.
"""

from __future__ import annotations

import importlib
from typing import Any

from nirs4all.pipeline.dagml.operator_parameters import decode_constructor_value

# Short model name → fully-qualified class. Covers the parity baseline models; extend as
# cases land. No fuzzy lookup: an unknown name fails loudly rather than mis-resolving.
_MODEL_TABLE: dict[str, str] = {
    "PLSRegression": "sklearn.cross_decomposition.PLSRegression",
    "Ridge": "sklearn.linear_model.Ridge",
    "RandomForestRegressor": "sklearn.ensemble.RandomForestRegressor",
    "GradientBoostingRegressor": "sklearn.ensemble.GradientBoostingRegressor",
}

def _import_class(fqn: str) -> type:
    """Import a fully-qualified ``module.QualName`` and return the class object."""
    module_name, _, qualname = fqn.rpartition(".")
    if not module_name:
        raise ValueError(f"not a fully-qualified class name: {fqn!r}")
    obj: Any = importlib.import_module(module_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    if not isinstance(obj, type):
        raise TypeError(f"{fqn!r} resolved to a {type(obj).__name__}, not a class")
    return obj


def route_operator(
    operator_kind: str,
    operator_ref: str,
    params: dict[str, Any] | None = None,
    *,
    variant_overrides: dict[str, Any] | None = None,
) -> object:
    """Instantiate the operator for one node.

    Args:
        operator_kind: ``transform`` | ``y_transform`` | ``model``.
        operator_ref: a fully-qualified class (transform/y_transform) or a short model
            name (model).
        params: operator constructor params.
        variant_overrides: per-variant params that win over ``params`` (generator sweeps).
    """
    merged = decode_constructor_value({**(params or {}), **(variant_overrides or {})})
    if operator_kind == "model":
        from nirs4all.pipeline.dagml.host_finetune import TRIAL_TRAIN_PREFIX

        # Trial-fit controls are applied after the step's base training
        # controls by the model node, never passed to a model constructor.
        merged = {key: value for key, value in merged.items() if not key.startswith(TRIAL_TRAIN_PREFIX)}
        # Short aliases stay supported; otherwise the model id IS a fully-qualified class (the bridge
        # now emits FQNs), so any sklearn-style estimator — regressor or classifier — is imported.
        fqn = _MODEL_TABLE.get(operator_ref, operator_ref)
    elif operator_kind in ("transform", "y_transform"):
        fqn = operator_ref
    else:
        raise ValueError(f"unsupported operator_kind {operator_kind!r}")
    if operator_kind == "model" and fqn.startswith("n4m.roles."):
        from .methods_operands import requires_blocks

        declaration = _import_class(fqn)(**merged)
        if requires_blocks(declaration):
            return declaration
    if operator_kind == "transform" and fqn.startswith("n4m.roles."):
        declaration = _import_class(fqn)(**merged)
        from n4m import roles

        if isinstance(declaration, (roles.NativeSelector, roles.NativeTransformer)):
            return declaration
    if operator_kind == "y_transform" and fqn.startswith("n4m.roles."):
        from .target_capture import has_categorical_target_output

        # The model callback binds this declaration to its fit IDs through Core.
        declaration = _import_class(fqn)(**merged)
        if has_categorical_target_output(declaration):
            return declaration
    if fqn.startswith(("n4m.roles.", "n4m.feature_selection.", "nirs4all.operators.methods.")):
        raise ValueError(f"{fqn} requires a Core Methods controller")
    cls = _import_class(fqn)
    if fqn in {
        "nirs4all.pipeline.dagml.torch_estimator.DagMLTorchEstimator",
        "nirs4all.pipeline.dagml.framework_estimator.DagMLFrameworkEstimator",
    }:
        own = cls().get_params(deep=False)
        factory_params = dict(merged.get("factory_params") or {})
        factory_params.update({key: value for key, value in merged.items() if key not in own})
        constructor = {key: value for key, value in merged.items() if key in own}
        constructor["factory_params"] = factory_params
        return cls(**constructor)
    nested = {key: value for key, value in merged.items() if "__" in key} if callable(getattr(cls, "set_params", None)) else {}
    constructor = {key: value for key, value in merged.items() if key not in nested}
    # A named sklearn Pipeline step is a set_params path even without a
    # double underscore. Install it before applying its nested parameters.
    if fqn == "sklearn.pipeline.Pipeline":
        for name, _ in constructor["steps"]:
            if name in constructor:
                nested[name] = constructor.pop(name)
    instance = cls(**_coerce_json_params(cls, constructor))
    if nested:
        defaults = instance.get_params(deep=True)
        instance.set_params(**{key: _coerce_one(value, defaults.get(key)) for key, value in nested.items()})
    return instance


def _coerce_one(value: Any, default: Any) -> Any:
    """Coerce one JSON-decoded param value back to the type its operator default implies.

    JSON loses Python's int-vs-float and tuple-vs-list distinctions, which some sklearn operators
    validate strictly at fit. Two default-driven coercions (only when the default is informative):

    * default is a ``tuple`` and value is a ``list`` → tuple (e.g. ``MinMaxScaler(feature_range``).
    * default is an ``int`` and value is an integral ``float`` → int (e.g. dag-ml's native range
      generator emits ``n_components`` as ``3.0``; ``PLSRegression`` rejects a float). ``bool`` is an
      ``int`` subclass but is left untouched; non-integral floats (e.g. ``alpha=0.001``) pass through.
    """
    if isinstance(value, list) and isinstance(default, tuple):
        return tuple(value)
    if (
        isinstance(value, float)
        and not isinstance(value, bool)
        and isinstance(default, int)
        and not isinstance(default, bool)
        and value.is_integer()
    ):
        return int(value)
    return value


def _coerce_json_params(cls: type, params: dict[str, Any]) -> dict[str, Any]:
    """Restore param types lost to JSON, driven by the operator's own defaults (see ``_coerce_one``)."""
    try:
        defaults = cls().get_params()
    except (TypeError, AttributeError):  # operator needs ctor args / is not an estimator
        return params
    return {key: _coerce_one(value, defaults.get(key)) for key, value in params.items()}


def route_graph_node(node: dict[str, Any], *, variant_overrides: dict[str, Any] | None = None) -> object:
    """Instantiate the operator for a compiled dag-ml graph node.

    Normalizes the per-kind operator-ref shape into ``route_operator`` inputs.
    """
    if "_nirs4all_transfer_binding" in node:
        from nirs4all.api.general_transfer import BoundTransferOperator

        binding = node["_nirs4all_transfer_binding"]
        if not isinstance(binding, BoundTransferOperator):
            raise ValueError("captured transfer binding must be a typed process-local object")
        return binding.instantiate(variant_overrides)
    kind = node["kind"]
    operator = node["operator"]
    if isinstance(operator, str):
        operator_ref, params = operator, node.get("params") or {}
    else:
        operator_ref = operator["class"]
        params = operator.get("params") or node.get("params") or {}
    return route_operator(kind, operator_ref, params, variant_overrides=variant_overrides)
