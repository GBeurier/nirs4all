"""Grid strategy for grid-search style parameter expansion.

This module handles _grid_ nodes that generate Cartesian products of
parameter spaces - useful for hyperparameter grid search.

Syntax:
    {"_grid_": {"param1": [...], "param2": [...]}}

Examples:
    {"_grid_": {"lr": [0.01, 0.1], "batch_size": [16, 32]}}
    -> [{"lr": 0.01, "batch_size": 16}, {"lr": 0.01, "batch_size": 32},
        {"lr": 0.1, "batch_size": 16}, {"lr": 0.1, "batch_size": 32}]
"""

from collections.abc import Callable
from typing import Any

from ..keywords import COUNT_KEYWORD, GRID_KEYWORD, PURE_GRID_KEYS
from .base import BuiltinStrategy, GeneratorNode
from .registry import register_strategy


@register_strategy
class GridStrategy(BuiltinStrategy):
    """Strategy for handling _grid_ nodes.

    Generates all combinations (Cartesian product) of parameter values.
    Similar to sklearn's ParameterGrid.

    Supported formats:
        - Dict: {"param1": [v1, v2], "param2": [v3, v4]}
        - With count: Limits output to n random samples

    Attributes:
        keywords: {_grid_, count}
        priority: 30 (checked early due to specific structure)
    """

    keyword = GRID_KEYWORD
    spec_type = dict
    keywords: frozenset[str] = PURE_GRID_KEYS
    priority: int = 30  # High priority

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure grid node.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node contains _grid_ and only grid-related keys.
        """
        if not isinstance(node, dict):
            return False
        return GRID_KEYWORD in node and set(node.keys()).issubset(PURE_GRID_KEYS)

    def _project(self, spec: dict[Any, Any], child: Callable[[Any, bool], Any]) -> dict[Any, list[Any]]:
        """Expand only dicts, given as a parameter's values or among them."""
        return {
            name: [child(value, isinstance(value, dict)) for value in (values if isinstance(values, list) else [values])]
            for name, values in spec.items()
        }

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate grid node specification.

        Args:
            node: Grid node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        grid_spec = node.get(GRID_KEYWORD)

        if grid_spec is None:
            errors.append("Missing _grid_ key")
            return errors

        if not isinstance(grid_spec, dict):
            errors.append(
                f"_grid_ must be a dict, got {type(grid_spec).__name__}"
            )
            return errors

        # Validate each parameter
        for key, values in grid_spec.items():
            if not isinstance(key, str):
                errors.append(f"Grid keys must be strings, got {type(key).__name__}")
            if not isinstance(values, (list, dict)):
                # Allow scalar values (treated as single-item list)
                pass

        # Validate count
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        return errors
