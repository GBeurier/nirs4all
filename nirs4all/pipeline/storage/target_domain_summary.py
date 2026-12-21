"""Validate comparability of captured target-domain contexts."""

from __future__ import annotations

from typing import Any

# Historical v5 summary field retained for the frozen reference assertions.
KEY = "dagml_target_domain_summaries"


class TargetDomainComparisonError(ValueError):
    """Stored results cannot be compared across captured target domains."""


def validate_comparison(contexts: dict[str, dict[str, Any] | None]) -> None:
    """Require the exact SDK context for every candidate before ORDER/LIMIT."""
    if not any(value is not None for value in contexts.values()):
        return
    identities = {value["target_domain_context"] if value is not None else None for value in contexts.values()}
    if None in identities or len(identities) != 1:
        raise TargetDomainComparisonError(
            "Cannot rank results across different native target-domain protocols (macrofold, pooled OOF, "
            "or different bin recipes/partitions). Inspect individual runs or select an explicit source."
        )
