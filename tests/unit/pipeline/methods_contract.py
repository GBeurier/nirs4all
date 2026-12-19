"""Test reference for conditional inputs in the Methods role manifest."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def effective_inputs(descriptor: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, str]:
    """Resolve the manifest's base and parameter-dependent fit requirements."""
    inputs = dict(descriptor["inputs"])
    defaults = {param["name"]: param.get("default") for param in descriptor["params"]}
    for condition in descriptor.get("required_when", ()):
        parameter = condition["parameter"]
        if params.get(parameter, defaults.get(parameter)) in condition["values"]:
            inputs[condition["input"]] = "required"
    return inputs


def missing_inputs(descriptor: Mapping[str, Any], params: Mapping[str, Any], available: set[str]) -> list[str]:
    """List mandatory operands that the current binding cannot provide."""
    return sorted(name for name, usage in effective_inputs(descriptor, params).items() if usage == "required" and name not in available)
