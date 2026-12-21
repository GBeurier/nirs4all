"""Log-range strategy for logarithmic sequence generation.

This module handles _log_range_ nodes that generate logarithmically-spaced
numeric sequences - useful for hyperparameter optimization (learning rates, etc.)

Syntax:
    {"_log_range_": [from, to, num]}           -> num log-spaced values from from to to
    {"_log_range_": {"from": f, "to": t, "num": n}}
    {"_log_range_": {"from": f, "to": t, "base": b}}
    {"_log_range_": ..., "count": n}           -> Limit to n random samples

Examples:
    {"_log_range_": [0.001, 1, 4]}     -> [0.001, 0.01, 0.1, 1.0]
    {"_log_range_": [1, 1000, 4]}      -> [1, 10, 100, 1000]
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..keywords import COUNT_KEYWORD, LOG_RANGE_KEYWORD, PURE_LOG_RANGE_KEYS
from .base import BuiltinStrategy, GeneratorNode
from .registry import register_strategy


@register_strategy
class LogRangeStrategy(BuiltinStrategy):
    """Strategy for handling _log_range_ nodes.

    Generates logarithmically-spaced numeric sequences. Useful for
    hyperparameter search over values that span multiple orders of magnitude.

    Supported formats:
        - Array: [from, to, num] - num values from from to to
        - Dict: {"from": start, "to": end, "num": n}
        - Dict: {"from": start, "to": end, "base": b} - explicit base
        - With count: Limits output to n random samples

    Attributes:
        keywords: {_log_range_, count}
        priority: 25 (checked before range and or strategies)
    """

    keyword = LOG_RANGE_KEYWORD
    keywords: frozenset[str] = PURE_LOG_RANGE_KEYS
    priority: int = 25  # High priority

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure log range node.

        A pure log range node contains only _log_range_ and optionally count/seed.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node contains _log_range_ and only log-range-related keys.
        """
        if not isinstance(node, dict):
            return False
        return LOG_RANGE_KEYWORD in node and set(node.keys()).issubset(PURE_LOG_RANGE_KEYS)

    def _project(self, spec: Any, child: Callable[[Any, bool], Any]) -> Any:
        """Marshal numeric scalars directly without dispatching child strategies."""
        if isinstance(spec, list):
            return [value.item() if isinstance(value, np.generic) else value for value in spec]
        if isinstance(spec, dict):
            return {key: value.item() if isinstance(value, np.generic) else value for key, value in spec.items()}
        raise ValueError(f"Log range specification must be an array or dict, got {type(spec).__name__}")

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate log range node specification.

        Args:
            node: Log range node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        log_range_spec = node.get(LOG_RANGE_KEYWORD)

        if log_range_spec is None:
            errors.append("Missing _log_range_ key")
            return errors

        # Validate array syntax
        if isinstance(log_range_spec, list):
            if len(log_range_spec) != 3:
                errors.append(
                    f"Log range array must have 3 elements [from, to, num], got {len(log_range_spec)}"
                )
            elif not all(isinstance(x, (int, float)) for x in log_range_spec):
                errors.append("Log range array elements must be numeric")
            else:
                start, end, num = log_range_spec
                if start <= 0 or end <= 0:
                    errors.append("Log range start and end must be positive")
                if not isinstance(num, int) or num < 1:
                    errors.append("Log range num must be a positive integer")

        # Validate dict syntax
        elif isinstance(log_range_spec, dict):
            required = {"from", "to"}
            missing = required - set(log_range_spec.keys())
            if missing:
                errors.append(f"Log range dict missing required keys: {missing}")

            for key in ("from", "to"):
                if key in log_range_spec:
                    val = log_range_spec[key]
                    if not isinstance(val, (int, float)):
                        errors.append(f"Log range '{key}' must be numeric")
                    elif val <= 0:
                        errors.append(f"Log range '{key}' must be positive")

            if "num" in log_range_spec:
                num = log_range_spec["num"]
                if not isinstance(num, int) or num < 1:
                    errors.append("Log range 'num' must be a positive integer")

            if "base" in log_range_spec:
                base = log_range_spec["base"]
                if not isinstance(base, (int, float)) or base <= 0 or base == 1:
                    errors.append("Log range 'base' must be a positive number != 1")
        else:
            errors.append(
                f"Log range spec must be array or dict, got {type(log_range_spec).__name__}"
            )

        # Validate count if present
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        return errors
