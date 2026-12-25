"""Python object projection for the ordered DAG-ML generator profile.

The owner controls expansion order, cardinality, sampling and constraints.
Opaque Python leaves remain in this process. An ordinal is local to one
projection and is never an estimator identity for storage or replay.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from typing import Any

import dag_ml
import numpy as np

from .constraints import _normalize_item
from .strategies import BUILTINS, get_strategy
from .strategies.base import ExpandedResult

GeneratorNode = dict[str, Any] | list[Any] | str | int | float | bool | None

_PROFILE = "ordered-python-v1"
_SLOT = "\x00nirs4all-slot"
_KEY = "\x00nirs4all-key:"
_COMPARISON = "\x00nirs4all-value"
_HOST_CHOICE = "\x00nirs4all-choice"
_RESERVED = frozenset({_SLOT, _COMPARISON, _HOST_CHOICE})
_SEQUENCES = frozenset({"pick", "arrange", "then_pick", "then_arrange", "_or_", "_weights_"})
_CONSTRAINTS = frozenset({"_mutex_", "_requires_", "_exclude_"})


def _python_numbers(spec: Any) -> Any:
    """Write the bounds of a range as Python numbers."""
    if isinstance(spec, dict):
        return {key: _python_numbers(value) for key, value in spec.items()}
    if isinstance(spec, list):
        return [_python_numbers(value) for value in spec]
    return spec.item() if isinstance(spec, np.generic) else spec


class _Projection:
    """Marshal only JSON-native fields and preserve Python leaf identity."""

    def __init__(self, node: Any, seed: int | None, *, estimate: bool = False) -> None:
        self.objects: list[Any] = []
        self._indices: dict[int, int] = {}
        self._comparison_ids: dict[Any, int] = {}
        self.seed = seed
        self.estimate = estimate
        self.template = self._encode(node)

    def _index(self, value: Any) -> int:
        index = self._indices.setdefault(id(value), len(self.objects))
        if index == len(self.objects):
            self.objects.append(value)
        return index

    def _host_option(self, value: Any) -> Any:
        # Keep a list-valued strategy output visible to the owner's list
        # grouping rule, while its concrete elements stay opaque.
        if isinstance(value, list):
            return [{_HOST_CHOICE: self._index(item)} for item in value]
        return {_HOST_CHOICE: self._index(value)}

    def _encode(self, value: Any, *, compare: bool | None = None) -> Any:
        if isinstance(value, Mapping):
            strategy = get_strategy(value) if isinstance(value, dict) else None
            if strategy is not None and type(strategy) not in BUILTINS:
                # Third-party strategies are Python callbacks. Their concrete
                # occurrences join the enclosing portable search by position.
                if self.estimate:
                    size = strategy.count(dict(value), count_nested=count_combinations)
                    return {"_range_": [0, size - 1]} if size else {"_or_": []}
                options = strategy.expand(dict(value), seed=self.seed, expand_nested=lambda item: expand_spec(item, self.seed))
                return {"_or_": [self._host_option(item) for item in options]}
            choices = value.get("_or_")
            has_constraints = not self.estimate and ("_or_" in value or "_cartesian_" in value) and any(value.get(key) for key in _CONSTRAINTS)
            compares_members = (
                "_cartesian_" in value
                or value.get("pick") is not None
                or value.get("arrange") is not None
                or (isinstance(choices, (list, tuple)) and bool(choices) and isinstance(choices[0], list))
            )
            encoded = {}
            for key, item in value.items():
                name = key if type(key) is str and key not in _RESERVED and not key.startswith(_KEY) else f"{_KEY}{self._index(key)}"
                if key in _SEQUENCES and isinstance(item, tuple):
                    item = list(item)
                elif key in _CONSTRAINTS and isinstance(item, (list, tuple)):
                    item = [list(group) if isinstance(group, tuple) else group for group in item]
                elif key == "_sample_" and isinstance(item, dict) and isinstance(item.get("values"), tuple):
                    item = {**item, "values": list(item["values"])}
                elif key in ("_range_", "_log_range_") and isinstance(item, tuple):
                    kind = "Range" if key == "_range_" else "Log range"
                    raise ValueError(f"{kind} specification must be array or dict")
                if key in ("_range_", "_log_range_"):
                    item = _python_numbers(item)
                child_compare = compare
                if has_constraints and (key in _CONSTRAINTS or key in ("_or_", "_cartesian_")):
                    # A nested OR can produce list variants, but a scalar
                    # result never uses its constraint comparison values.
                    child_compare = compare is True or compares_members
                encoded[name] = self._encode(item, compare=child_compare)
            return encoded
        if isinstance(value, list):
            return [self._encode(item, compare=compare) for item in value]
        if (value is None or type(value) in (str, bool)
                or (type(value) is int and -(2**63) <= value < 2**64)
                or (type(value) is float and math.isfinite(value))):
            return value
        # Equality is on the numeric value, but restoring a sample must return
        # the very same NumPy scalar, including its type and precision.
        slot: dict[str, Any] = {_SLOT: self._index(value)}
        if isinstance(value, (np.integer, np.floating, np.bool_, np.str_)):
            scalar = value.item()
            if ((type(scalar) is int and -(2**63) <= scalar < 2**64)
                    or (type(scalar) is float and math.isfinite(scalar))
                    or type(scalar) in (str, bool)):
                slot[_COMPARISON] = scalar
        elif compare is not None:
            try:
                representative = self._comparison_ids.setdefault(_normalize_item(value), slot[_SLOT])
            except TypeError:
                if compare:
                    raise
                return slot
            # A tuple is still restored from its slot. Only its comparison
            # value has the same recursive shape as a list.
            slot[_COMPARISON] = (
                [self._encode(item, compare=compare) for item in value]
                if isinstance(value, tuple) else {_SLOT: representative}
            )
        return slot

    def _restore(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self._restore(item) for item in value]
        if isinstance(value, dict):
            if _HOST_CHOICE in value or _SLOT in value:
                marker = _HOST_CHOICE if _HOST_CHOICE in value else _SLOT
                if len(value) != 1 + int(_COMPARISON in value):
                    raise ValueError("Top-level '_or_' choices in a mixed dict must be dicts, not opaque Python objects")
                return self.objects[value[marker]]
            return {
                self.objects[int(key[len(_KEY):])] if key.startswith(_KEY) else key: self._restore(item)
                for key, item in value.items()
            }
        return value

    def _choice(self, record: dict[str, Any]) -> dict[str, Any]:
        option = record.get("_or_")
        marker = option[0] if isinstance(option, list) and option else option
        if isinstance(marker, dict) and _HOST_CHOICE in marker:
            return {"_unknown_": self._restore(option)}
        result: dict[str, Any] = self._restore(record)
        return result

    def rows(self, *, sample_size: int | None = None) -> Iterator[tuple[Any, list[dict[str, Any]]]]:
        plan = dag_ml.OrderedTemplate(self.template, profile=_PROFILE, seed=self.seed, constraint_key=_COMPARISON)
        if sample_size is None:
            pages = (plan.page(i, min(i + 256, plan.total_count)) for i in range(0, plan.total_count, 256))
        else:
            pages = (plan.page(i, i + 1) for i in plan.reservoir(sample_size))
        for page in pages:
            for variant in page["variants"]:
                if self.objects:
                    yield self._restore(variant["value"]), [self._choice(record) for record in variant["choices"]]
                else:
                    yield variant["value"], variant["choices"]


def expand_spec(node: GeneratorNode, seed: int | None = None) -> ExpandedResult:
    """Expand a template in encounter order and return every surviving occurrence."""
    return [value for value, _ in _Projection(node, seed).rows()]


def expand_spec_with_choices(node: GeneratorNode, seed: int | None = None) -> list[tuple]:
    """Expand configurations and the ordered generator choices used for display."""
    return list(_Projection(node, seed).rows())


def count_combinations(node: GeneratorNode) -> int:
    """Estimate cardinality before constraint pruning, as in SDK 1.10."""
    return dag_ml.estimate_template(_Projection(node, None, estimate=True).template, profile=_PROFILE)
