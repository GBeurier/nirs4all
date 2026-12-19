"""Resolve public execution selectors before opening data or starting a controller."""

from __future__ import annotations

import os
from typing import Literal, cast

Engine = Literal["dag-ml", "native"]
ExecutionProfile = Literal["rollback-capable", "strict"]

DEFAULT_ENGINE: Engine = "native"
DEFAULT_EXECUTION_PROFILE: ExecutionProfile = "rollback-capable"
ENGINE_ENV_VAR = "N4A_ENGINE"
ENGINES: tuple[Engine, ...] = ("dag-ml", "native")
EXECUTION_PROFILES: tuple[ExecutionProfile, ...] = ("rollback-capable", "strict")


class ExecutionProfileError(ValueError):
    """A fail-closed execution-profile preflight rejected the requested path."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def resolve_engine(
    engine: str | None = None,
    *,
    execution_profile: str = DEFAULT_EXECUTION_PROFILE,
    allow_fallback: bool = False,
) -> Engine:
    """Resolve native and general DAG profiles. Retired selectors always fail closed."""
    if not isinstance(execution_profile, str):
        raise ExecutionProfileError(
            "profile_invalid_type",
            "nirs4all execution profile must be a string",
        )
    normalized_profile = execution_profile.strip().lower()
    if normalized_profile not in EXECUTION_PROFILES:
        raise ExecutionProfileError(
            "profile_unknown",
            f"unknown nirs4all execution profile {normalized_profile!r}; valid profiles: {list(EXECUTION_PROFILES)}",
        )
    requested = engine if engine is not None else os.environ.get(ENGINE_ENV_VAR, DEFAULT_ENGINE)
    name = requested.strip().lower()
    if name in {"legacy", "dual"}:
        ambient = engine is None and normalized_profile != "strict"
        raise ExecutionProfileError(
            "ambient_legacy_execution_forbidden" if ambient else "legacy_execution_forbidden",
            f"engine={name!r} is retired. Use 'dag-ml' or 'native'.",
        )
    if allow_fallback:
        raise ExecutionProfileError("legacy_fallback_forbidden", "allow_fallback=True is forbidden")
    if name not in ENGINES:
        raise ValueError(f"unknown nirs4all engine {name!r}; valid engines: {list(ENGINES)}")
    return cast(Engine, name)
