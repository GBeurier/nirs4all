"""Resolve public execution selectors before opening data or starting a controller."""

from __future__ import annotations

import json
import os
import threading
import warnings
from collections.abc import Mapping
from typing import Any, Literal, cast

Engine = Literal["legacy", "dag-ml", "native", "dual"]
ExecutionProfile = Literal["rollback-capable", "strict"]

DEFAULT_ENGINE: Engine = "native"
DEFAULT_EXECUTION_PROFILE: ExecutionProfile = "rollback-capable"
ENGINE_ENV_VAR = "N4A_ENGINE"
LEGACY_USAGE_COUNTER_ENV_VAR = "N4A_LEGACY_USAGE_COUNTER"
ENGINES: tuple[Engine, ...] = ("dag-ml", "native")
EXECUTION_PROFILES: tuple[ExecutionProfile, ...] = ("rollback-capable", "strict")
_LEGACY_USAGE_COUNTER_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_LEGACY_USAGE_COUNTS: dict[str, int] = {"legacy": 0, "dual": 0}
_LEGACY_USAGE_COUNTS_LOCK = threading.Lock()


class ExecutionProfileError(ValueError):
    """A fail-closed execution-profile preflight rejected the requested path."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class DualRunUnsupported(NotImplementedError):
    """The strict side-by-side oracle cannot prove support for a requested run.

    Only the private regression oracle performs dual runs.
    """


class DualRunMismatchError(RuntimeError):
    """The native and explicit legacy oracle legs disagreed."""

    def __init__(self, report: Mapping[str, Any]) -> None:
        self.report = dict(report)
        mismatches = self.report.get("mismatches", [])
        super().__init__(f"engine='dual' detected {len(mismatches)} native/legacy mismatch(es): {mismatches}")


class LegacyEngineUsageWarning(UserWarning):
    """Stable structured warning for an explicit legacy-bearing API request."""

    def __init__(self, *, engine: Engine, operation: str) -> None:
        self.diagnostic: dict[str, str | int] = {
            "schema_version": 1,
            "code": "nirs4all.explicit_legacy_engine",
            "engine": engine,
            "operation": operation,
        }
        super().__init__(json.dumps(self.diagnostic, sort_keys=True, separators=(",", ":")))


def report_explicit_legacy_engine(
    requested_engine: str | None,
    selected_engine: Engine,
    *,
    operation: str,
) -> None:
    """Make an explicit legacy-bearing public request visible and optionally count it.

    The counter is process-local and disabled unless
    ``N4A_LEGACY_USAGE_COUNTER`` is set to a conventional true value. It records
    only the selected engine, never request inputs, scientific data, paths, or
    network telemetry.
    """
    if requested_engine is None or selected_engine not in {"legacy", "dual"}:
        return

    if os.environ.get(LEGACY_USAGE_COUNTER_ENV_VAR, "").strip().lower() in _LEGACY_USAGE_COUNTER_TRUE_VALUES:
        with _LEGACY_USAGE_COUNTS_LOCK:
            _LEGACY_USAGE_COUNTS[selected_engine] += 1

    warnings.warn(
        LegacyEngineUsageWarning(engine=selected_engine, operation=operation),
        stacklevel=3,
    )


def get_legacy_engine_usage_counts() -> dict[str, int]:
    """Return a data-free snapshot of the opt-in process-local support counter."""
    with _LEGACY_USAGE_COUNTS_LOCK:
        legacy = _LEGACY_USAGE_COUNTS["legacy"]
        dual = _LEGACY_USAGE_COUNTS["dual"]
    return {"legacy": legacy, "dual": dual, "total": legacy + dual}


def legacy_fallback_metrics() -> dict[str, int]:
    """Return the frozen fallback telemetry shape for compatibility checks.

    V1 has no implicit fallback path, so these counters deliberately remain at
    zero.  Keeping the published snapshot API lets migration preflights prove
    that a refusal did not silently execute a legacy retry.
    """

    return {"total": 0, "backend_unavailable": 0, "unsupported_shape": 0}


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
