"""Base class for generator expansion strategies.

This module defines the abstract base class for all expansion strategies.
Each strategy handles a specific type of generator node (e.g., _or_, _range_).
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import dag_ml

from ..constraints import _normalize_item
from ..keywords import (
    ARRANGE_KEYWORD,
    COUNT_KEYWORD,
    EXCLUDE_KEYWORD,
    MUTEX_KEYWORD,
    OR_KEYWORD,
    PICK_KEYWORD,
    RANGE_KEYWORD,
    REQUIRES_KEYWORD,
    SEED_KEYWORD,
    THEN_ARRANGE_KEYWORD,
    THEN_PICK_KEYWORD,
    WEIGHTS_KEYWORD,
)

# Type aliases for clarity
GeneratorNode = dict[str, Any]
ExpandedResult = list[Any]
SizeSpec = int | tuple | list

_SELECTION = (PICK_KEYWORD, ARRANGE_KEYWORD, THEN_PICK_KEYWORD, THEN_ARRANGE_KEYWORD, COUNT_KEYWORD)
_CONSTRAINTS = (MUTEX_KEYWORD, REQUIRES_KEYWORD, EXCLUDE_KEYWORD)

class ExpansionStrategy(ABC):
    """Abstract base class for generator expansion strategies.

    Each strategy is responsible for:
    1. Detecting if it can handle a specific node type
    2. Expanding the node into all possible variants
    3. Counting the variants without generating them

    Subclasses must implement:
        - handles(node): Check if strategy can handle this node
        - expand(node, seed): Expand node to list of variants
        - count(node): Count variants without generating

    Attributes:
        keywords: Set of keywords this strategy recognizes.
        priority: Higher priority strategies are checked first.
    """

    # Keywords this strategy recognizes (to be overridden by subclasses)
    keywords: frozenset[str] = frozenset()

    # Priority for strategy matching (higher = checked first)
    priority: int = 0

    @classmethod
    @abstractmethod
    def handles(cls, node: GeneratorNode) -> bool:
        """Check if this strategy can handle the given node.

        Args:
            node: A dictionary node from the configuration.

        Returns:
            True if this strategy can expand the node, False otherwise.
        """

    @abstractmethod
    def expand(
        self,
        node: GeneratorNode,
        seed: int | None = None,
        expand_nested: Callable | None = None
    ) -> ExpandedResult:
        """Expand a node into all possible variants.

        Args:
            node: A dictionary node to expand.
            seed: Optional random seed for reproducible generation.
            expand_nested: Callback to expand nested nodes recursively.
                This allows strategies to delegate back to the main
                expansion logic for nested structures.

        Returns:
            List of expanded variants.
        """

    @abstractmethod
    def count(self, node: GeneratorNode, count_nested: Callable | None = None) -> int:
        """Count the number of variants without generating them.

        Args:
            node: A dictionary node to count.
            count_nested: Callback to count nested nodes recursively.

        Returns:
            Number of variants that would be generated.
        """

    def validate(self, node: GeneratorNode) -> list[str]:
        """Validate a node and return any errors.

        Args:
            node: A dictionary node to validate.

        Returns:
            List of error messages. Empty list if valid.
        """
        return []

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(priority={self.priority})"

class BuiltinStrategy(ExpansionStrategy):
    """Direct Python access to one built-in keyword, evaluated by DAG-ML.

    Subclasses only state where the children of a specification are. DAG-ML
    owns order, cardinality, sampling and constraints. The template is built
    here rather than through ``expand_spec`` because children stay unexpanded
    without a callback, and because a registered strategy may handle the same
    keyword and delegate to this class.

    Custom strategies extend ``ExpansionStrategy``.

    Attributes:
        keyword: Generation keyword of the strategy.
        spec_type: Required type of the keyword's value.
    """

    keyword: str
    spec_type: type = object

    def _project(self, spec: Any, child: Callable[[Any, bool], Any]) -> Any:
        """Replace every child of a specification by its template.

        Args:
            spec: Value of the generation keyword.
            child: Maps a child, and whether nested callbacks apply to it, to
                its template.

        Returns:
            The projected specification. Keywords without children keep theirs.
        """
        return spec

    def _template(self, node: GeneratorNode, modifiers: tuple[str, ...], child: Callable[[Any, bool], Any], projection: Any) -> dict[str, Any]:
        """Build the owner template of a node with the given modifiers."""
        from ..core import _KEY

        spec = self._project(node[self.keyword], child)
        if isinstance(spec, dict):
            spec = {
                key if type(key) is str and not key.startswith("\x00") else f"{_KEY}{projection._index(key)}": value
                for key, value in spec.items()
            }
        return {self.keyword: spec, **{key: node[key] for key in modifiers if key in node and key in self.keywords}}

    def expand(
        self,
        node: GeneratorNode,
        seed: int | None = None,
        expand_nested: Callable | None = None
    ) -> ExpandedResult:
        """Expand a node, keeping its children unexpanded without a callback.

        Args:
            node: Specification node.
            seed: Optional seed for count sampling.
            expand_nested: Callback returning the variants of a nested child.

        Returns:
            List of variants holding the original Python objects.

        Raises:
            ValueError: If the specification is invalid.
        """
        from ..core import _COMPARISON, _SLOT, _Projection

        spec = node[self.keyword]
        if not isinstance(spec, self.spec_type):
            raise ValueError(f"{self.keyword} must be a {self.spec_type.__name__}, got {type(spec).__name__}")

        projection = _Projection(None, seed)
        constraints = {key: node[key] for key in _CONSTRAINTS if key in self.keywords and node.get(key)}
        # Constraints filter list variants, including the lists of a plain _or_.
        filters_lists = bool(constraints) and self.keyword == OR_KEYWORD and node.get(PICK_KEYWORD) is None and node.get(ARRANGE_KEYWORD) is None
        identities: dict[Any, int] = {}

        def compared(value: Any) -> Any:
            """Give values that are equal in Python the same comparison value."""
            if isinstance(value, (list, tuple)):
                return [compared(item) for item in value]
            return identities.setdefault(_normalize_item(value), len(identities))

        def slot(value: Any) -> dict[str, Any]:
            reference: dict[str, Any] = {_SLOT: projection._index(value)}
            if constraints:
                reference[_COMPARISON] = compared(value)
            return reference

        def leaf(value: Any) -> Any:
            return [slot(item) for item in value] if filters_lists and isinstance(value, list) else slot(value)

        def child(value: Any, nested: bool) -> Any:
            if expand_nested is None or not nested:
                return leaf(value)
            return {OR_KEYWORD: [leaf(item) for item in expand_nested(value)]}

        projection.template = {
            **self._template(node, (*_SELECTION, SEED_KEYWORD, WEIGHTS_KEYWORD), child, projection),
            **{key: compared(groups) for key, groups in constraints.items()},
        }
        return [value for value, _ in projection.rows()]

    def count(self, node: GeneratorNode, count_nested: Callable | None = None) -> int:
        """Count variants before constraints, without generating them.

        Args:
            node: Specification node.
            count_nested: Callback returning the number of variants of a
                nested child. Without it, every child counts once.

        Returns:
            Number of variants, or 0 if the specification has the wrong type.
        """
        from ..core import _PROFILE, _Projection

        if not isinstance(node[self.keyword], self.spec_type):
            return 0

        def child(value: Any, nested: bool) -> dict[str, list[int]]:
            width = count_nested(value) if count_nested is not None and nested else 1
            return {RANGE_KEYWORD: [0, width - 1]} if width else {OR_KEYWORD: []}

        return dag_ml.estimate_template(self._template(node, _SELECTION, child, _Projection(None, None)), profile=_PROFILE)
