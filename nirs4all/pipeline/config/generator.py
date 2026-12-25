"""The recipe generators: ``_or_``, ``_range_``, ``_grid_`` and the others.

DAG-ML expands them, and Nirs4all Core gives its functions to Python. This module adds the
presets of the process and a few functions that show an expansion.
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from typing import Any

from nirs4all_core.generator import (
    count_combinations,
    expand_spec,
    expand_spec_iter,
    expand_spec_with_choices,
    recipe_keywords,
    recipe_warnings,
)
from nirs4all_core.generator import resolve_presets as _resolve_presets

__all__ = [
    "GENERATION_KEYWORDS",
    "GENERATOR_OPTIONS",
    "batch_iter",
    "clear_presets",
    "count_combinations",
    "diff_configs",
    "expand_spec",
    "expand_spec_iter",
    "expand_spec_with_choices",
    "has_nested_generator_keywords",
    "is_generator_node",
    "list_presets",
    "print_expansion_tree",
    "recipe_warnings",
    "register_preset",
    "resolve_presets_recursive",
    "summarize_configs",
    "to_dataframe",
    "unregister_preset",
]

GENERATION_KEYWORDS = frozenset(word["name"] for word in recipe_keywords() if word["place"] == "generator")
# The words beside a generator that change its variants.
GENERATOR_OPTIONS = frozenset(word["name"] for word in recipe_keywords() if word["place"] == "generator option") - {"param", "_preset_"}
_PRESETS: dict[str, Any] = {}


def is_generator_node(node: Any) -> bool:
    """Whether ``node`` is a mapping with a generator keyword."""
    return isinstance(node, dict) and not GENERATION_KEYWORDS.isdisjoint(node)


def has_nested_generator_keywords(node: Any, _visited: set[int] | None = None) -> bool:
    """Whether ``node`` or a value inside it has a generator keyword."""
    visited = set() if _visited is None else _visited
    if not isinstance(node, (dict, list)) or id(node) in visited:
        return False
    visited.add(id(node))
    values = node.values() if isinstance(node, dict) else node
    return is_generator_node(node) or any(has_nested_generator_keywords(value, visited) for value in values)


def batch_iter(spec: Any, batch_size: int, seed: int | None = None) -> Iterator[list[Any]]:
    """Yield the variants in lists of ``batch_size``."""
    batch: list[Any] = []
    for config in expand_spec_iter(spec, seed):
        batch.append(config)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def register_preset(name: str, spec: Any, overwrite: bool = False) -> None:
    """Keep ``spec`` under ``name`` for ``{"_preset_": name}``, in this process.

    Raises:
        ValueError: If the name exists and ``overwrite`` is false.
    """
    if name in _PRESETS and not overwrite:
        raise ValueError(f"Preset '{name}' already exists. Use overwrite=True to replace.")
    _PRESETS[name] = deepcopy(spec)


def unregister_preset(name: str) -> bool:
    """Remove a preset. Return whether it existed."""
    return _PRESETS.pop(name, _PRESETS) is not _PRESETS


def list_presets() -> list[str]:
    """Return the names of the presets."""
    return list(_PRESETS)


def clear_presets() -> None:
    """Remove every preset."""
    _PRESETS.clear()


def resolve_presets_recursive(node: Any) -> Any:
    """Replace each ``{"_preset_": name}`` by its preset. The keys beside ``_preset_`` win over those of the preset."""
    return deepcopy(_resolve_presets(node, _PRESETS))


def to_dataframe(configs: list[Any]) -> Any:
    """Return a pandas DataFrame with one row for each variant and one column for each value, such as ``model.alpha``."""
    import pandas as pd

    def flat(config: Any, path: str = "") -> dict[str, Any]:
        if not isinstance(config, dict):
            return {path or "value": config}
        return {name: value for key, item in config.items() for name, value in flat(item, f"{path}.{key}" if path else str(key)).items()}

    return pd.DataFrame([{"config_index": index, **flat(config)} for index, config in enumerate(configs)])


def diff_configs(config1: Any, config2: Any, path: str = "") -> dict[str, tuple[Any, Any]]:
    """Return the values that differ between two variants, by path. A missing value is ``None``."""
    if isinstance(config1, dict) and isinstance(config2, dict):
        differences: dict[str, tuple[Any, Any]] = {}
        for key in [*config1, *(key for key in config2 if key not in config1)]:
            differences |= diff_configs(config1.get(key), config2.get(key), f"{path}.{key}" if path else str(key))
        return differences
    return {} if config1 == config2 else {path or "root": (config1, config2)}


def summarize_configs(configs: list[Any], max_unique: int = 10) -> dict[str, Any]:
    """Return the number of variants and, for each key, its number of values and up to ``max_unique`` of them as text."""
    values: dict[str, list[str]] = {}
    for config in configs:
        for key, value in config.items() if isinstance(config, dict) else ():
            values.setdefault(key, []).append(str(value))
    unique = {key: list(dict.fromkeys(texts)) for key, texts in values.items()}
    return {"count": len(configs), "keys": {
        key: {"count": len(texts), "unique_count": len(unique[key]), "unique_values": unique[key][:max_unique], "truncated": len(unique[key]) > max_unique}
        for key, texts in values.items()
    }}


def print_expansion_tree(spec: Any) -> str:
    """Return a text that shows the generators inside ``spec``, each with its number of variants."""
    def lines(key: str, node: Any, indent: str, branch: str) -> Iterator[str]:
        keyword = next((name for name in GENERATION_KEYWORDS if isinstance(node, dict) and name in node), None)
        kind = keyword or ("dict" if isinstance(node, dict) else "list" if isinstance(node, list) else "scalar")
        shown = f" = {str(node)[:50]}" if kind == "scalar" else f" = {node[kind]}" if kind in ("_range_", "_log_range_") else ""
        yield f"{indent}{branch}{key}: {kind} ({count_combinations(node)} variants){shown}"
        inside = node[keyword] if keyword else node
        if kind in ("scalar", "_range_", "_log_range_", "_sample_"):
            return
        children = [(str(name), child) for name, child in inside.items()] if isinstance(inside, dict) else [(f"[{i}]", child) for i, child in enumerate(inside)]
        indent += {"": "", "├── ": "│   ", "└── ": "    "}[branch]
        for index, (name, child) in enumerate(children):
            yield from lines(name, child, indent, "└── " if index == len(children) - 1 else "├── ")

    return "\n".join(lines("root", spec, "", ""))
