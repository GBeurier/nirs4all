"""Native execution profiles for custom hosts."""

from __future__ import annotations

from typing import Any


def capability_manifest() -> dict[str, Any]:
    """Return Core's capability manifest."""
    from . import _native

    return _native.capability_manifest()


def runtime_surfaces() -> tuple[str, ...]:
    """Return runtime surface ids that custom hosts may target."""
    return tuple(capability_manifest()["runtime_surfaces"])


def execution_profiles() -> dict[str, Any]:
    """Return the versioned profiles and external R federation record."""
    return capability_manifest()["execution_profiles"]
