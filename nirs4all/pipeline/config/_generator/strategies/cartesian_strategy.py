"""Cartesian strategy for staged pipeline expansion with selection.

This module handles _cartesian_ nodes that first compute the Cartesian product
of nested stages (each with _or_ choices), then apply pick/arrange selection
on the resulting complete pipelines.

This is the key pattern for preprocessing pipeline generation:
- Define stages (scatter, smooth, derivative, etc.)
- Each stage has multiple options via _or_
- Generate all combinations (Cartesian product)
- Then pick/arrange from the complete pipelines

Syntax:
    {"_cartesian_": [stage1, stage2, ...], "pick": N}
    {"_cartesian_": [stage1, stage2, ...], "arrange": N}

Examples:
    # Generate all pipeline combinations, then pick 2
    {"_cartesian_": [
        {"_or_": ["MSC", "SNV", "EMSC"]},
        {"_or_": ["SavGol", "Gaussian", None]},
        {"_or_": [None, "Deriv1", "Deriv2"]}
    ], "pick": 2}

    -> Generates all 27 pipelines (3×3×3), then picks 2-combinations
    -> Result: [["MSC", "SavGol", None], ["SNV", "Gaussian", "Deriv1"]], ...

    # Pick 1-3 complete pipelines
    {"_cartesian_": [...], "pick": (1, 3), "count": 20}
"""

from collections.abc import Callable
from typing import Any

from ..keywords import (
    ARRANGE_KEYWORD,
    COUNT_KEYWORD,
    EXCLUDE_KEYWORD,
    METADATA_KEYWORD,
    MUTEX_KEYWORD,
    PICK_KEYWORD,
    REQUIRES_KEYWORD,
    SEED_KEYWORD,
    TAGS_KEYWORD,
)
from .base import BuiltinStrategy, GeneratorNode
from .registry import register_strategy

# Define the keyword
CARTESIAN_KEYWORD: str = "_cartesian_"

# Valid keys for a pure cartesian node
PURE_CARTESIAN_KEYS: frozenset[str] = frozenset({
    CARTESIAN_KEYWORD,
    PICK_KEYWORD,
    ARRANGE_KEYWORD,
    COUNT_KEYWORD,
    SEED_KEYWORD,
    MUTEX_KEYWORD,
    REQUIRES_KEYWORD,
    EXCLUDE_KEYWORD,
    TAGS_KEYWORD,
    METADATA_KEYWORD,
})

@register_strategy
class CartesianStrategy(BuiltinStrategy):
    """Strategy for handling _cartesian_ nodes.

    Generates the Cartesian product of all stages first (each stage being
    an _or_ node or list of options), then applies pick or arrange
    selection to the complete pipelines.

    This differs from _grid_ which produces dicts. _cartesian_ produces
    lists (ordered stages) which is ideal for preprocessing pipelines.

    Supported formats:
        - Array of stages: [stage1, stage2, ...]
        - With pick: Select N combinations of complete pipelines
        - With arrange: Select N permutations of complete pipelines
        - With count: Limit number of results
        - With constraints: Filter invalid combinations

    Attributes:
        keywords: {_cartesian_, pick, arrange, count, ...}
        priority: 35 (high priority, checked before grid)
    """

    keyword = CARTESIAN_KEYWORD
    spec_type = list
    keywords: frozenset[str] = PURE_CARTESIAN_KEYS
    priority: int = 35  # High priority

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure cartesian node.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node contains _cartesian_ and only cartesian-related keys.
        """
        if not isinstance(node, dict):
            return False
        return CARTESIAN_KEYWORD in node and set(node.keys()).issubset(PURE_CARTESIAN_KEYS)

    def _project(self, spec: list[Any], child: Callable[[Any, bool], Any]) -> list[Any]:
        """Expand only the container stages."""
        return [child(stage, isinstance(stage, (dict, list))) for stage in spec]

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate cartesian node specification.

        Args:
            node: Cartesian node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        stages = node.get(CARTESIAN_KEYWORD)

        if stages is None:
            errors.append("Missing _cartesian_ key")
            return errors

        if not isinstance(stages, list):
            errors.append(
                f"_cartesian_ must be a list, got {type(stages).__name__}"
            )
            return errors

        # Validate pick/arrange
        pick = node.get(PICK_KEYWORD)
        arrange = node.get(ARRANGE_KEYWORD)

        if pick is not None and arrange is not None:
            errors.append("Cannot specify both 'pick' and 'arrange'")

        for key, spec in [(PICK_KEYWORD, pick), (ARRANGE_KEYWORD, arrange)]:
            if spec is not None and not self._is_valid_size_spec(spec):
                errors.append(
                    f"{key} must be int or tuple (from, to), "
                    f"got {type(spec).__name__}"
                )

        # Validate count
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        return errors

    def _is_valid_size_spec(self, spec: Any) -> bool:
        """Check if a size specification is valid."""
        if isinstance(spec, int):
            return True
        if isinstance(spec, (tuple, list)) and len(spec) == 2:
            return all(isinstance(x, int) for x in spec)
        return False
