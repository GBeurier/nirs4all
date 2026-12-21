"""Zip strategy for parallel iteration.

This module handles _zip_ nodes that iterate over multiple parameter lists
in parallel (like Python's zip function).

Syntax:
    {"_zip_": {"param1": [v1, v2], "param2": [v3, v4]}}

Examples:
    {"_zip_": {"lr": [0.01, 0.1], "batch_size": [16, 32]}}
    -> [{"lr": 0.01, "batch_size": 16}, {"lr": 0.1, "batch_size": 32}]

Unlike _grid_ which generates all combinations, _zip_ pairs values by position.
"""

from collections.abc import Callable
from typing import Any

from ..keywords import COUNT_KEYWORD, PURE_ZIP_KEYS, ZIP_KEYWORD
from .base import BuiltinStrategy, GeneratorNode
from .registry import register_strategy


@register_strategy
class ZipStrategy(BuiltinStrategy):
    """Strategy for handling _zip_ nodes.

    Generates configurations by pairing values at the same index
    from multiple parameter lists (like Python's zip).

    Supported formats:
        - Dict: {"param1": [v1, v2], "param2": [v3, v4]}
        - With count: Limits output to n random samples

    Attributes:
        keywords: {_zip_, count}
        priority: 28 (between grid and log_range)
    """

    keyword = ZIP_KEYWORD
    spec_type = dict
    keywords: frozenset[str] = PURE_ZIP_KEYS
    priority: int = 28

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure zip node.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node contains _zip_ and only zip-related keys.
        """
        if not isinstance(node, dict):
            return False
        return ZIP_KEYWORD in node and set(node.keys()).issubset(PURE_ZIP_KEYS)

    def _project(self, spec: dict[Any, Any], child: Callable[[Any, bool], Any]) -> dict[Any, Any]:
        """Keep list items literal and expand dictionary-valued parameters."""
        return {
            key: [child(item, False) for item in values] if isinstance(values, list) else child(values, isinstance(values, dict))
            for key, values in spec.items()
        }

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate zip node specification.

        Args:
            node: Zip node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        zip_spec = node.get(ZIP_KEYWORD)

        if zip_spec is None:
            errors.append("Missing _zip_ key")
            return errors

        if not isinstance(zip_spec, dict):
            errors.append(f"_zip_ must be a dict, got {type(zip_spec).__name__}")
            return errors

        # Check for consistent lengths (warning, not error)
        lengths = {}
        for key, values in zip_spec.items():
            if isinstance(values, list):
                lengths[key] = len(values)

        if lengths and len(set(lengths.values())) > 1:
            # Different lengths - warn
            pass  # Could add warning here

        # Validate count
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        return errors
