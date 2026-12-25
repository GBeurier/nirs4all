"""Closed declarative TensorFlow/Keras and Flax model templates for the DAG host.

A declared template names only exact built-in layer classes and the options
they preserve. It never stores or loads Python objects: reconstruction
instantiates the same built-in classes and assigns the recorded initial
weight values. Templates outside this profile keep their historical opaque
representation, which measured workspace admission refuses.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import math
import sys
from typing import Any

import numpy as np

SCHEMA = "nirs4all.framework-template.v1"
# No dots: the reader of a recipe takes a text with a dot for the path of a class.
_KERAS = "keras-sequential"
_FLAX = "flax-dynamic-model"
_NICON = "nirs4all.operators.models.jax.nicon"
_FLOATS = frozenset({"float16", "float32", "float64"})
_ACTIVATIONS = frozenset({"linear", "relu", "sigmoid", "softmax", "tanh", "elu", "selu", "softplus", "gelu", "silu"})
_PATCHABLE = ("call", "__call__", "setup", "get_config", "get_weights")


def template_framework(model: Any) -> str | None:
    """Name the framework of a model template object from its class lineage."""
    bases = type(model).__mro__
    if any(base.__module__.startswith(("keras.", "tensorflow.")) for base in bases):
        return "tensorflow"
    if any(base.__module__.startswith("flax.") for base in bases):
        return "jax"
    return None


def describe_template(framework: str, model: Any) -> dict[str, Any] | None:
    """Return the inert declaration of a supported template, or ``None`` outside the closed profile."""
    if framework == "tensorflow":
        return _describe_keras(model)
    if framework == "jax":
        return _describe_flax(model)
    return None


def build_template(framework: str, template: Any) -> Any:
    """Instantiate a fresh untrained model from a validated declaration."""
    if framework == "tensorflow":
        return _build_keras(template)
    if framework == "jax":
        return _build_flax(template)
    raise ValueError(f"unsupported framework {framework!r}")


def keras_template_modules() -> tuple[str, ...]:
    """Name the Keras modules defining the classes and activations a template instantiates."""
    import keras

    owners: list[Any] = [keras.Sequential, keras.layers.InputLayer, keras.layers.Flatten, keras.layers.Dense]
    owners.extend(function for name in sorted(_ACTIVATIONS) if (function := vars(keras.activations).get(name)) is not None)
    return tuple(sorted({owner.__module__ for owner in owners}))


def _patched(value: Any) -> bool:
    return any(name in getattr(value, "__dict__", {}) for name in _PATCHABLE)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _float_name(value: Any) -> bool:
    return type(value) is str and value in _FLOATS


def _batch_shape(value: Any) -> bool:
    return (type(value) is list and len(value) >= 2
            and all(dim is None or (type(dim) is int and dim > 0) for dim in value))


def _encode(value: Any) -> dict[str, Any] | None:
    array = np.asarray(value)
    if array.dtype.name not in _FLOATS:
        return None
    little = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return {"dtype": array.dtype.name, "shape": list(array.shape), "data": base64.b64encode(little.tobytes()).decode("ascii")}


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid declared framework template")


def _decode(spec: Any) -> np.ndarray:
    _require(type(spec) is dict and set(spec) == {"dtype", "shape", "data"} and _float_name(spec["dtype"])
             and type(spec["shape"]) is list and all(type(dim) is int and dim >= 0 for dim in spec["shape"])
             and type(spec["data"]) is str)
    dtype = np.dtype(spec["dtype"])
    try:
        raw = base64.b64decode(spec["data"], validate=True)
    except binascii.Error as exc:
        raise ValueError("Invalid declared framework template weights") from exc
    _require(len(raw) == dtype.itemsize * math.prod(spec["shape"]))
    return np.frombuffer(raw, dtype=dtype.newbyteorder("<")).astype(dtype).reshape(spec["shape"])


def _describe_keras(model: Any) -> dict[str, Any] | None:
    import keras

    dense, flatten = keras.layers.Dense, keras.layers.Flatten
    if type(model) is not keras.Sequential or _patched(model) or getattr(model, "compiled", True) is not False:
        return None
    layers = list(model.layers)
    # Inspect class identity before any configuration code of a layer runs.
    if not layers or any(type(layer) not in (dense, flatten) or _patched(layer) for layer in layers):
        return None
    config = model.get_config()
    serialized = config.get("layers")
    name = config.get("name")
    if type(name) is not str or type(serialized) is not list or len(serialized) != len(layers) + 1:
        return None
    head = serialized[0]
    if type(head) is not dict or head.get("class_name") != "InputLayer" or type(head.get("config")) is not dict:
        return None
    source = head["config"]
    spec = {"name": source.get("name"), "batch_shape": _plain(source.get("batch_shape")), "dtype": source.get("dtype")}
    if type(spec["name"]) is not str or not _float_name(spec["dtype"]) or not _batch_shape(spec["batch_shape"]):
        return None
    reference = keras.layers.InputLayer(batch_shape=tuple(spec["batch_shape"]), dtype=spec["dtype"], name=spec["name"])
    if _plain(source) != _plain(reference.get_config()):
        return None
    outer = {key: value for key, value in config.items() if key not in ("layers", "build_input_shape")}
    fresh = {key: value for key, value in keras.Sequential(name=name).get_config().items() if key not in ("layers", "build_input_shape")}
    if _plain(outer) != _plain(fresh):
        return None

    described: list[dict[str, Any]] = []
    for layer, entry in zip(layers, serialized[1:], strict=True):
        layer_name = layer.name
        if type(layer_name) is not str or type(entry) is not dict:
            return None
        item: dict[str, Any]
        if type(layer) is flatten:
            candidate = flatten(name=layer_name)
            item = {"class": "Flatten", "name": layer_name}
        else:
            activation = layer.get_config().get("activation")
            units, use_bias = layer.units, layer.use_bias
            if (type(activation) is not str or activation not in _ACTIVATIONS
                    or vars(keras.activations).get(activation) is not layer.activation
                    or type(units) is not int or units <= 0 or type(use_bias) is not bool):
                return None
            weights = [_encode(value) for value in layer.get_weights()]
            if len(weights) != 1 + use_bias or any(value is None for value in weights):
                return None
            # An unbuilt reference allocates no variables and draws no seeds.
            candidate = dense(units, activation=activation, use_bias=use_bias, name=layer_name)
            item = {"class": "Dense", "name": layer_name, "units": units, "activation": activation,
                    "use_bias": use_bias, "weights": weights}
        if entry.get("class_name") != item["class"] or _plain(layer.get_config()) != _plain(candidate.get_config()):
            return None
        described.append(item)
    return {"schema": SCHEMA, "kind": _KERAS, "name": name, "input": spec, "layers": described}


def _build_keras(template: Any) -> Any:
    _require(type(template) is dict and set(template) == {"schema", "kind", "name", "input", "layers"}
             and template["schema"] == SCHEMA and template["kind"] == _KERAS and type(template["name"]) is str)
    spec, items = template["input"], template["layers"]
    _require(type(spec) is dict and set(spec) == {"name", "batch_shape", "dtype"} and type(spec["name"]) is str
             and _float_name(spec["dtype"]) and _batch_shape(spec["batch_shape"]) and type(items) is list and bool(items))
    for item in items:
        _require(type(item) is dict and type(item.get("name")) is str)
        if item.get("class") == "Flatten":
            _require(set(item) == {"class", "name"})
        else:
            _require(item.get("class") == "Dense" and set(item) == {"class", "name", "units", "activation", "use_bias", "weights"}
                     and type(item["units"]) is int and item["units"] > 0
                     and type(item["activation"]) is str and item["activation"] in _ACTIVATIONS
                     and type(item["use_bias"]) is bool
                     and type(item["weights"]) is list and len(item["weights"]) == 1 + item["use_bias"])
    import keras

    layers = [
        keras.layers.Flatten(name=item["name"]) if item["class"] == "Flatten"
        else keras.layers.Dense(item["units"], activation=item["activation"], use_bias=item["use_bias"], name=item["name"])
        for item in items
    ]
    head = keras.layers.InputLayer(batch_shape=tuple(spec["batch_shape"]), dtype=spec["dtype"], name=spec["name"])
    model = keras.Sequential([head, *layers], name=template["name"])
    for layer, item in zip(layers, items, strict=True):
        if item["class"] != "Dense":
            continue
        weights = [_decode(value) for value in item["weights"]]
        current = layer.get_weights()
        if [(value.dtype, value.shape) for value in current] != [(value.dtype, value.shape) for value in weights]:
            raise ValueError("Declared framework template weights differ from the rebuilt layer")
        layer.set_weights(weights)
    return model


def _describe_flax(model: Any) -> dict[str, Any] | None:
    import flax.linen as nn

    nicon = sys.modules.get(_NICON)
    if nicon is None:
        return None
    dynamic, flatten = vars(nicon).get("DynamicModel"), vars(nicon).get("Flatten")
    if type(model) is not dynamic or _patched(model) or model.name is not None or model.scope is not None:
        return None
    if {field.name for field in dataclasses.fields(model)} != {"layers", "parent", "name"}:
        return None
    layers = model.layers
    if type(layers) not in (list, tuple) or not layers:
        return None
    described: list[dict[str, Any]] = []
    for layer in layers:
        if type(layer) is flatten:
            if _patched(layer) or layer.name is not None or layer.scope is not None or {field.name for field in dataclasses.fields(layer)} != {"parent", "name"}:
                return None
            described.append({"class": "Flatten"})
        elif type(layer) is nn.Dense:
            if _patched(layer) or layer.name is not None or layer.scope is not None:
                return None
            features, use_bias = layer.features, layer.use_bias
            if type(features) is not int or features <= 0 or type(use_bias) is not bool:
                return None
            # Initializers, dtypes, precision and contraction must be the
            # defaults of a freshly constructed Dense, by identity.
            fresh = nn.Dense(features=features, use_bias=use_bias)
            if any(getattr(layer, field.name) is not getattr(fresh, field.name)
                   for field in dataclasses.fields(nn.Dense) if field.name not in {"features", "use_bias", "parent", "name"}):
                return None
            described.append({"class": "Dense", "features": features, "use_bias": use_bias})
        else:
            return None
    return {"schema": SCHEMA, "kind": _FLAX, "layers": described}


def _build_flax(template: Any) -> Any:
    _require(type(template) is dict and set(template) == {"schema", "kind", "layers"}
             and template["schema"] == SCHEMA and template["kind"] == _FLAX
             and type(template["layers"]) is list and bool(template["layers"]))
    for item in template["layers"]:
        _require(type(item) is dict)
        if item.get("class") == "Flatten":
            _require(set(item) == {"class"})
        else:
            _require(item.get("class") == "Dense" and set(item) == {"class", "features", "use_bias"}
                     and type(item["features"]) is int and item["features"] > 0 and type(item["use_bias"]) is bool)
    import flax.linen as nn

    from nirs4all.operators.models.jax.nicon import DynamicModel, Flatten

    return DynamicModel(layers=[
        Flatten() if item["class"] == "Flatten" else nn.Dense(features=item["features"], use_bias=item["use_bias"])
        for item in template["layers"]
    ])
