"""OR strategy for choice-based expansion.

This module handles _or_ nodes that define choices with various selection modes:
- Basic choice: Pick one from alternatives
- pick: Unordered selection (combinations)
- arrange: Ordered arrangement (permutations)
- Second-order: explicit then_pick or then_arrange
- Constraints: _mutex_, _requires_, _exclude_ for filtering combinations

Syntax examples:
    {"_or_": ["A", "B", "C"]}                    -> "A", "B", "C"
    {"_or_": ["A", "B", "C"], "pick": 2}         -> ["A", "B"], ["A", "C"], ["B", "C"]
    {"_or_": ["A", "B", "C"], "arrange": 2}      -> ["A", "B"], ["B", "A"], ...
    {"_or_": ["A", "B", "C"], "pick": (1, 2)}    -> Pick 1 or 2 items
    {"_or_": [...], "pick": 1, "then_pick": 2}   -> Second-order selection
    {"_or_": [...], "pick": 2, "_mutex_": [["A", "B"]]} -> A and B can't be together
"""

from collections.abc import Callable, Iterable
from typing import Any

from ..keywords import (
    ARRANGE_KEYWORD,
    COUNT_KEYWORD,
    OR_KEYWORD,
    PICK_KEYWORD,
    PURE_OR_KEYS,
    THEN_ARRANGE_KEYWORD,
    THEN_PICK_KEYWORD,
    WEIGHTS_KEYWORD,
)
from .base import BuiltinStrategy, ExpandedResult, GeneratorNode
from .cartesian_strategy import CARTESIAN_KEYWORD, CartesianStrategy
from .registry import register_strategy


@register_strategy
class OrStrategy(BuiltinStrategy):
    """Strategy for handling _or_ nodes with selection semantics.

    Supports:
        - Basic choice expansion (each alternative becomes a variant)
        - pick: Unordered selection using combinations
        - arrange: Ordered arrangement using permutations
        - Second-order selection via then_pick/then_arrange or [outer, inner]
        - count: Limit number of generated variants
        - Constraints: _mutex_, _requires_, _exclude_ for filtering (Phase 4)

    Attributes:
        keywords: {_or_, count, pick, arrange, then_pick, then_arrange,
                   _mutex_, _requires_, _exclude_}
        priority: 10 (standard priority)
    """

    keyword = OR_KEYWORD
    keywords: frozenset[str] = PURE_OR_KEYS
    priority: int = 10

    @classmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if node is a pure OR node.

        A pure OR node contains _or_ and only OR-related modifier keys.

        Args:
            node: Dictionary node to check.

        Returns:
            True if node is a pure OR node.
        """
        if not isinstance(node, dict):
            return False
        return OR_KEYWORD in node and set(node.keys()).issubset(PURE_OR_KEYS)

    def _project(self, spec: Iterable[Any], child: Callable[[Any, bool], Any]) -> list[Any]:
        """Expand every choice, whatever its type."""
        return [child(choice, True) for choice in spec]

    def expand(
        self,
        node: GeneratorNode,
        seed: int | None = None,
        expand_nested: Callable | None = None
    ) -> ExpandedResult:
        """Expand an OR node to list of variants.

        With pick or arrange, the callback runs for every member of every
        selection, so a choice used in several selections is expanded anew.

        Args:
            node: OR specification node.
            seed: Optional seed for random sampling.
            expand_nested: Callback to expand nested generator nodes.

        Returns:
            List of expanded variants.
        """
        selects = node.get(PICK_KEYWORD) is not None or node.get(ARRANGE_KEYWORD) is not None
        if expand_nested is None or not selects:
            return super().expand(node, seed, expand_nested)

        regroups = node.get(THEN_PICK_KEYWORD) is not None or node.get(THEN_ARRANGE_KEYWORD) is not None

        def variants(selection: list[Any]) -> ExpandedResult:
            # One-item lists make every member a nested stage, scalars included.
            rows = CartesianStrategy().expand(
                {CARTESIAN_KEYWORD: [[member] for member in selection]},
                expand_nested=lambda stage: expand_nested(stage[0]),
            )
            return [row[0] for row in rows] if regroups and len(selection) == 1 else rows

        selections = super().expand({key: node[key] for key in (OR_KEYWORD, PICK_KEYWORD, ARRANGE_KEYWORD, WEIGHTS_KEYWORD) if key in node})
        outer = {key: value for key, value in node.items() if key not in (PICK_KEYWORD, ARRANGE_KEYWORD, WEIGHTS_KEYWORD)}
        outer[OR_KEYWORD] = selections
        if regroups:
            outer[PICK_KEYWORD] = 1  # The second-order selection applies to single variants.
        return super().expand(outer, seed, variants)

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate OR node specification.

        Args:
            node: OR node to validate.

        Returns:
            List of error messages. Empty if valid.
        """
        errors = []
        choices = node.get(OR_KEYWORD)

        if choices is None:
            errors.append("Missing _or_ key")
            return errors

        if not isinstance(choices, list):
            errors.append(f"_or_ must be a list, got {type(choices).__name__}")

        # Validate pick/arrange specs
        for key in (PICK_KEYWORD, ARRANGE_KEYWORD):
            if key in node:
                spec = node[key]
                if not self._is_valid_size_spec(spec):
                    errors.append(
                        f"{key} must be int, tuple (from, to), or list [outer, inner], "
                        f"got {type(spec).__name__}"
                    )

        # Validate count
        count = node.get(COUNT_KEYWORD)
        if count is not None and not isinstance(count, int):
            errors.append(f"count must be an integer, got {type(count).__name__}")

        # Validate weights
        weights = node.get(WEIGHTS_KEYWORD)
        if weights is not None:
            if not isinstance(weights, list):
                errors.append(f"{WEIGHTS_KEYWORD} must be a list, got {type(weights).__name__}")
            elif isinstance(choices, list) and len(weights) != len(choices):
                errors.append(
                    f"{WEIGHTS_KEYWORD} length ({len(weights)}) must match "
                    f"{OR_KEYWORD} choices length ({len(choices)})"
                )
            selection_keys = [
                key
                for key in (PICK_KEYWORD, ARRANGE_KEYWORD, THEN_PICK_KEYWORD, THEN_ARRANGE_KEYWORD)
                if key in node
            ]
            if selection_keys:
                joined = ", ".join(selection_keys)
                errors.append(
                    f"{WEIGHTS_KEYWORD} is only supported for simple {OR_KEYWORD} count sampling; "
                    f"it cannot be combined with {joined}"
                )

        return errors

    def _is_valid_size_spec(self, spec: Any) -> bool:
        """Check if a size specification is valid."""
        if isinstance(spec, int):
            return True
        if isinstance(spec, (tuple, list)) and len(spec) == 2:
            return all(isinstance(x, int) for x in spec)
        return False
