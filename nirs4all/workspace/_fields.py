"""Strict validation of caller-provided workspace fields."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def strict_json_mapping(payload: Mapping[str, Any] | None, label: str) -> dict[str, Any]:
    """Return a strict JSON-native mapping without Python object stringification.

    Args:
        payload: Mapping to validate. ``None`` yields an empty mapping.
        label: Field name used in error messages.

    Returns:
        A new dictionary holding the validated values.

    Raises:
        ValueError: If a key is not a canonical string, or a value is not
            JSON-native and finite.
    """

    if payload is None:
        return {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be a mapping")
    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not key.strip() or key != key.strip() or "\x00" in key:
            raise ValueError(f"{label} keys must be canonical non-empty strings")
        if key in normalized:
            raise ValueError(f"{label} contains duplicate keys")
        normalized[key] = _strict_json_value(value, f"{label}[{key}]")
    return normalized


def canonical_optional_id(value: Any, label: str) -> str | None:
    """Return a caller-provided workspace id without stringification.

    Args:
        value: Identifier to validate, or ``None``.
        label: Field name used in error messages.

    Returns:
        The unchanged identifier, or ``None``.

    Raises:
        ValueError: If the identifier is not a canonical non-empty string.
    """

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a canonical non-empty string")
    return value


def _strict_json_value(value: Any, label: str) -> Any:
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int | float):
        try:
            finite = math.isfinite(float(value))
        except OverflowError as exc:
            raise ValueError(f"{label} must be JSON-native and finite") from exc
        if not finite:
            raise ValueError(f"{label} must be JSON-native and finite")
        return value
    if isinstance(value, bytes | tuple | set | frozenset):
        raise ValueError(f"{label} must be JSON-native")
    if isinstance(value, Mapping):
        return strict_json_mapping(value, label)
    if isinstance(value, list):
        return [_strict_json_value(item, f"{label}[{index}]") for index, item in enumerate(value)]
    raise ValueError(f"{label} must be JSON-native")
