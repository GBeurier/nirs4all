"""Chain strategy for sequential ordered choices.

This module handles _chain_ nodes that produce configurations in a specific
order (unlike _or_ which is unordered).

Syntax:
    {"_chain_": [config1, config2, config3]}

Examples:
    {"_chain_": [{"model": "baseline"}, {"model": "improved"}, {"model": "best"}]}
    -> Generates configs in that exact order: baseline, improved, best

Unlike _or_ which might be randomized with count, _chain_ preserves order.
"""

from collections.abc import Callable
from typing import Any

from ..keywords import CHAIN_KEYWORD, COUNT_KEYWORD, PURE_CHAIN_KEYS
from .base import BuiltinStrategy, GeneratorNode
from .registry import register_strategy


@register_strategy
class ChainStrategy(BuiltinStrategy):
    """Strategy for handling _chain_ nodes.

    Generates configurations in sequential order. Each item in the chain
    is expanded and added to the result list in order.

    Supported formats:
        - Array: [config1, config2, ...]
        - With count: Limits output to the first n items, or to n sampled items with a seed

    Attributes:
        keywords: {_chain_, count}
        priority: 26 (between log_range and range)
    """

    keyword = CHAIN_KEYWORD
    spec_type = list
    keywords: frozenset[str] = PURE_CHAIN_KEYS
    priority: int = 26

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure chain node.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node contains _chain_ and only chain-related keys.
        """
        if not isinstance(node, dict):
            return False
        return CHAIN_KEYWORD in node and set(node.keys()).issubset(PURE_CHAIN_KEYS)

    def _project(self, spec: list[Any], child: Callable[[Any, bool], Any]) -> list[Any]:
        """Expand only the container items of the chain."""
        return [child(item, isinstance(item, (dict, list))) for item in spec]

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate chain node specification.

        Args:
            node: Chain node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        chain_spec = node.get(CHAIN_KEYWORD)

        if chain_spec is None:
            errors.append("Missing _chain_ key")
            return errors

        if not isinstance(chain_spec, list):
            errors.append(f"_chain_ must be a list, got {type(chain_spec).__name__}")
            return errors

        # Validate count
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        return errors
