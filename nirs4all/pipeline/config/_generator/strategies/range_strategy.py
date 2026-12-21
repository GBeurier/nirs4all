"""Range strategy for numeric sequence generation.

This module handles _range_ nodes that generate numeric sequences.

Syntax:
    {"_range_": [from, to]}           -> [from, from+1, ..., to]
    {"_range_": [from, to, step]}     -> [from, from+step, ..., <=to]
    {"_range_": {"from": f, "to": t, "step": s}}
    {"_range_": ..., "count": n}      -> Limit to n random samples
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..keywords import COUNT_KEYWORD, PURE_RANGE_KEYS, RANGE_KEYWORD
from .base import BuiltinStrategy, GeneratorNode
from .registry import register_strategy


@register_strategy
class RangeStrategy(BuiltinStrategy):
    """Strategy for handling _range_ nodes.

    Generates numeric sequences based on range specifications.

    Supported formats:
        - Array: [from, to] or [from, to, step]
        - Dict: {"from": start, "to": end, "step": step}
        - With count: Limits output to n random samples

    Attributes:
        keywords: {_range_, count}
        priority: 20 (checked before OrStrategy)
    """

    keyword = RANGE_KEYWORD
    keywords: frozenset[str] = PURE_RANGE_KEYS
    priority: int = 20  # Higher priority - check range before or

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure range node.

        A pure range node contains only _range_ and optionally count.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node contains _range_ and only range-related keys.
        """
        if not isinstance(node, dict):
            return False
        return RANGE_KEYWORD in node and set(node.keys()).issubset(PURE_RANGE_KEYS)

    def _project(self, spec: Any, child: Callable[[Any, bool], Any]) -> Any:
        """Marshal numeric scalars directly without dispatching child strategies."""
        if isinstance(spec, list):
            return [value.item() if isinstance(value, np.generic) else value for value in spec]
        if isinstance(spec, dict):
            return {key: value.item() if isinstance(value, np.generic) else value for key, value in spec.items()}
        raise ValueError(f"Range specification must be an array or dict, got {type(spec).__name__}")

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate range node specification.

        Args:
            node: Range node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        range_spec = node.get(RANGE_KEYWORD)

        if range_spec is None:
            errors.append("Missing _range_ key")
            return errors

        # Validate array syntax
        if isinstance(range_spec, list):
            if len(range_spec) not in (2, 3):
                errors.append(
                    f"Range array must have 2 or 3 elements, got {len(range_spec)}"
                )
            elif not all(isinstance(x, (int, float)) for x in range_spec):
                errors.append("Range array elements must be numeric")
        # Validate dict syntax
        elif isinstance(range_spec, dict):
            required = {"from", "to"}
            missing = required - set(range_spec.keys())
            if missing:
                errors.append(f"Range dict missing required keys: {missing}")
        else:
            errors.append(
                f"Range spec must be array or dict, got {type(range_spec).__name__}"
            )

        # Validate count if present
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        return errors
