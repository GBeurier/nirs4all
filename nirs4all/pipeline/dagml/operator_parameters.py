"""Lossless nested sklearn constructor values within the existing JSON DSL.

Plain parameters retain their historical JSON representation. Nested estimators
reuse the library's component serializer rather than becoming repr strings, and
non-finite floats (e.g. XGBoost's ``missing=nan``), which strict JSON cannot
carry, are marked so they round-trip exactly.
This is a trusted library configuration format, not a safe untrusted-code loader.
"""

from __future__ import annotations

import math
from dataclasses import is_dataclass
from enum import Enum
from inspect import isfunction
from typing import Any

import numpy as np

_COMPONENT = "__nirs4all_constructor_component_v1__"
_NUMPY_TYPES = {
    np.dtype(scalar).name: scalar for scalar in (
        np.bool_, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64,
        np.float16, np.float32, np.float64, np.complex64, np.complex128,
    )
}


def _feature_score(name: Any) -> Any:
    """Resolve only public scoring functions exported by sklearn.feature_selection."""
    from sklearn import feature_selection

    if isinstance(name, str) and name in feature_selection.__all__:
        score = getattr(feature_selection, name)
        if isfunction(score):
            return score
    raise ValueError("Unknown scikit-learn feature selection score")


def encode_constructor_value(value: Any) -> Any:
    """Encode nested estimators while preserving ordinary parameter mappings."""
    if isinstance(value, type) and issubclass(value, np.generic):
        # Width-dependent char codes (e.g. C long) vary across platforms.
        name = np.dtype(value).name
        if _NUMPY_TYPES.get(name) is not value:
            raise ValueError(f"Unsupported NumPy constructor type {name}")
        return {_COMPONENT: {"kind": "numpy_scalar_type", "value": name}}
    if (isfunction(value) and (value.__module__ or "").startswith("sklearn.feature_selection.")
            and _feature_score(value.__name__) is value):
        return {_COMPONENT: {"kind": "sklearn_feature_score", "value": value.__name__}}
    if isinstance(value, np.ndarray) and value.dtype.kind not in "biuf":
        return encode_constructor_value(value.tolist())
    if isinstance(value, np.generic):
        return encode_constructor_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {_COMPONENT: {"kind": "float", "value": repr(value)}}
    if not isinstance(value, type) and (
        isinstance(value, np.ndarray) or callable(getattr(value, "get_params", None)) or is_dataclass(value)
    ):
        from nirs4all.pipeline.config.component_serialization import _Scope, _serialize

        return {_COMPONENT: {"kind": "component", "value": encode_constructor_value(_serialize(value, _Scope.ARGUMENT))}}
    if isinstance(value, dict):
        if _COMPONENT in value or any(not isinstance(key, str) for key in value):
            # Escape marker collisions and keys JSON objects would stringify.
            return {_COMPONENT: {"kind": "mapping", "value": [[key, encode_constructor_value(item)] for key, item in value.items()]}}
        return {key: encode_constructor_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_constructor_value(item) for item in value]
    if isinstance(value, Enum) or not isinstance(value, (str, type)) and (callable(value) or hasattr(value, "__dict__")):
        from nirs4all.pipeline.config.component_serialization import rebuildable

        # A member of an Enum, a function, or an object such as KFold(3).
        return value if (blob := rebuildable(value)) is None else {_COMPONENT: {"kind": "component", "value": blob}}
    return value


def decode_constructor_value(value: Any) -> Any:
    """Restore only explicitly marked components, never interpret plain strings."""
    if isinstance(value, dict):
        if set(value) == {_COMPONENT}:
            payload = value[_COMPONENT]
            if not isinstance(payload, dict) or set(payload) != {"kind", "value"}:
                raise ValueError("Malformed nested constructor component")
            if payload["kind"] == "mapping":
                return {key: decode_constructor_value(item) for key, item in payload["value"]}
            if payload["kind"] == "float":
                if payload["value"] not in ("nan", "inf", "-inf"):
                    raise ValueError("Malformed non-finite constructor float")
                return float(payload["value"])
            if payload["kind"] == "numpy_scalar_type":
                name = payload["value"]
                if isinstance(name, str) and name in _NUMPY_TYPES:
                    return _NUMPY_TYPES[name]
                raise ValueError("Unknown NumPy numeric scalar type")
            if payload["kind"] == "sklearn_feature_score":
                return _feature_score(payload["value"])
            if payload["kind"] == "component":
                from nirs4all.pipeline.config.component_serialization import deserialize_component

                return deserialize_component(decode_constructor_value(payload["value"]))
            raise ValueError("Unknown nested constructor component kind")
        return {key: decode_constructor_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_constructor_value(item) for item in value]
    return value
