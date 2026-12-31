"""Expand the generators of a recipe that may hold Python objects.

DAG-ML owns the order, the number, the draws and the constraints of the variants. A class, an
instance or another object that JSON cannot hold stays in this process: DAG-ML receives a
placeholder, and each variant gets the same object back.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from collections.abc import Iterator, Mapping
from typing import Any

_SLOT = "\x00nirs4all-slot"
_KEY = "\x00nirs4all-key:"
_COMPARISON = "\x00nirs4all-value"
_PAGE = 256


def expand_recipe(recipe: Any, random_state: int | None = None, sample: int | None = None, start: int = 0, stop: int | None = None, changes: bool = False) -> dict[str, Any]:
    """Expand a page of a recipe with the choices of each variant."""
    from ._native import RecipeExpansion

    projection = _Projection()
    request = {"template": projection.encode(recipe), "recipe": True, "changes": changes, "random_state": random_state, "sample": sample}
    expansion = RecipeExpansion(_json(request))
    page = json.loads(expansion.page_json(start, expansion.total_count if stop is None else stop))
    if projection.objects:
        page["variants"] = projection.restore(page["variants"])
    for message in expansion.warnings:
        warnings.warn(message, UserWarning, stacklevel=2)
    return page


def generate_variants(recipe: Any, random_state: int | None = None, sample: int | None = None, start: int = 0, stop: int | None = None) -> list[Any]:
    """Expand generators of a value, preserving Python objects."""
    return list(_Projection().variants(recipe, random_state, sample=sample, start=start, stop=stop))


def get_keyword_registry() -> list[dict[str, str]]:
    """Return the words of the recipe language: ``name``, ``place``, ``status`` and ``text``."""
    from ._native import recipe_keywords_json

    keywords: list[dict[str, str]] = json.loads(recipe_keywords_json())
    return keywords


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _is_json(value: Any) -> bool:
    kind = type(value)
    return (value is None or kind in (str, bool) or (kind is int and -(2**63) <= value < 2**64)
            or (kind is float and math.isfinite(value)))


def _scalar(value: Any) -> Any:
    """Return a NumPy scalar as a Python one."""
    numpy = sys.modules.get("numpy")
    return value.item() if numpy is not None and isinstance(value, numpy.generic) else value


def _python_numbers(spec: Any) -> Any:
    if isinstance(spec, dict):
        return {key: _python_numbers(value) for key, value in spec.items()}
    return [_python_numbers(value) for value in spec] if isinstance(spec, list) else _scalar(spec)


class _Projection:
    """Writes a recipe as JSON with placeholders, and puts the objects back."""

    def __init__(self) -> None:
        self.objects: list[Any] = []
        self._indices: dict[int, int] = {}
        self._comparison_ids: dict[Any, int] = {}

    def _index(self, value: Any) -> int:
        index = self._indices.setdefault(id(value), len(self.objects))
        if index == len(self.objects):
            self.objects.append(value)
        return index

    def encode(self, value: Any, compare: bool | None = None) -> Any:
        """Write ``value``. ``compare`` tells whether constraints compare it: yes, only if possible (False) or never (None)."""
        if isinstance(value, Mapping):
            return self._encode_mapping(value, compare)
        if isinstance(value, list):
            return [self.encode(item, compare) for item in value]
        if _is_json(value):
            return value
        # The comparison uses the number. The variant gets the same NumPy scalar back, with its type.
        slot: dict[str, Any] = {_SLOT: self._index(value), _COMPARISON: None}
        scalar = _scalar(value)
        if scalar is not value and _is_json(scalar):
            slot[_COMPARISON] = scalar
        elif compare is not None:
            try:
                same = self._comparison_ids.setdefault(frozenset(value) if isinstance(value, set) else value, slot[_SLOT])
            except TypeError:
                if compare:
                    raise
                return slot
            # A tuple equals the list of its items.
            slot[_COMPARISON] = [self.encode(item, compare) for item in value] if isinstance(value, tuple) else {_SLOT: same}
        return slot

    def _encode_mapping(self, node: Mapping[Any, Any], compare: bool | None) -> dict[str, Any]:
        from ._native import template_arguments

        def shape(item: Any) -> tuple[bool, bool, bool]:
            sequence = isinstance(item, (list, tuple))
            return (not sequence or bool(item), sequence and bool(item) and isinstance(item[0], list), isinstance(item, tuple))

        arguments = template_arguments({key: shape(item) for key, item in node.items() if type(key) is str and item is not None})
        encoded = {}
        for key, item in node.items():
            plain = type(key) is str and key not in (_SLOT, _COMPARISON) and not key.startswith(_KEY)
            kind, compared = arguments.get(key, (None, None))
            if kind == "list" and isinstance(item, tuple):
                item = list(item)
            elif kind == "groups" and isinstance(item, (list, tuple)):
                item = [list(group) if isinstance(group, tuple) else group for group in item]
            elif kind == "values" and isinstance(item, dict) and isinstance(item.get("values"), tuple):
                item = {**item, "values": list(item["values"])}
            elif kind == "numbers":
                item = _python_numbers(item)
            mode = compare if compare is True or compared is None else compared
            encoded[key if plain else f"{_KEY}{self._index(key)}"] = self.encode(item, mode)
        return encoded

    def restore(self, value: Any) -> Any:
        """Put the objects back in a decoded value."""
        if isinstance(value, list):
            return [self.restore(item) for item in value]
        if not isinstance(value, dict):
            return value
        if _SLOT in value:
            return self.objects[value[_SLOT]]
        return {self.objects[int(key[len(_KEY):])] if key.startswith(_KEY) else key: self.restore(item) for key, item in value.items()}

    def variants(
        self, node: Any, seed: int | None, *, sample: int | None = None, start: int = 0, stop: int | None = None,
    ) -> Iterator[Any]:
        from ._native import RecipeExpansion

        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")
        request = {"template": self.encode(node), "constraint_key": _COMPARISON, "recipe": False,
                   "random_state": seed, "sample": sample}
        expansion = RecipeExpansion(_json(request))
        for text in expansion.warnings:
            warnings.warn(text, UserWarning, stacklevel=2)
        end = expansion.total_count if stop is None else min(stop, expansion.total_count)
        for place in range(start, end, _PAGE):
            page = json.loads(expansion.page_json(place, min(place + _PAGE, end)))
            for variant in page["variants"]:
                yield self.restore(variant["value"]) if self.objects else variant["value"]
