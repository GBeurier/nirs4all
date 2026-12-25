"""Distinguish unsupported graphs, unavailable runtimes and execution errors without retrying."""

from __future__ import annotations

from typing import Any

# Structured error-classification protocol between the process adapter and the host. When node
# execution raises, the adapter emits a JSONL error frame (``type == "error"``) carrying ``error_kind``:
#   * ``"unsupported"`` — the node deliberately raised :class:`DagMlUnsupported` (a shape the dag-ml
#     path cannot run) → the host re-raises ``DagMlUnsupported`` to the caller.
#   * ``"operator_failure"`` — an operator failed in cross-validation → a comparison leaves its variant out.
#   * ``"error"`` — ANY other exception (a GENUINE bug, e.g. a model fit failure) → the host PROPAGATES
#     the real error, matching the in-process path (where an operator exception surfaces as the raw
#     bridge error, never swallowed into a fallback).
# It is a dedicated STRUCTURED field on the captured frame — NOT free text in stdout — so a genuine
# error whose message merely *contains* the marker words cannot spoof the classification.
_ERROR_FRAME_TYPE = "error"
_ERROR_KIND_KEY = "error_kind"
ERROR_KIND_UNSUPPORTED = "unsupported"
ERROR_KIND_GENERIC = "error"
ERROR_KIND_OPERATOR = "operator_failure"


class DagMlUnsupported(NotImplementedError):
    """The requested graph cannot be executed by the DAG backend."""


class _OperatorLoweringUnsupported(DagMlUnsupported):
    """A flat-single ``_or_`` whose LOWERING (DSL serialization / variant_label fingerprinting) is unsupported.

    The DISTINCT signal the native operator-generation path (#23 Phase 7) raises from its narrow LOWERING
    guard ONLY, so the routing branch can catch JUST this and demote to the Python-expand path while a
    RUNTIME ``DagMlUnsupported`` — e.g. :func:`_raise_run_failure` classifying a non-zero run as
    ``error_kind == "unsupported"`` AFTER the lowering guard — PROPAGATES untouched. Catching the broad
    :class:`DagMlUnsupported` at the routing branch would mask such a runtime demotion (a real coverage
    boundary the host has not pre-checked), so the two are kept separate by type, not by message.
    """


class DagMlUnavailable(RuntimeError):
    """Neither the in-process DAG extension nor the DAG CLI is available."""


class DagMlMigrationRequired(RuntimeError):
    """An unsupported historical semantic requires a recipe migration."""


class DagMlStatefulConcatTransformMigrationRequired(DagMlMigrationRequired):
    """Legacy pre-CV stateful ``concat_transform`` semantics need an explicit migration."""


class DagMlPipelinePreflightRequired(DagMlMigrationRequired):
    """A generator cannot prove whether it selects a stateful pre-CV concat."""


class DagMlExportRefusal(RuntimeError):
    """A completed run has no captured artifacts supporting the requested export."""

    def __init__(self, operation: str, reason: str, *, mitigation: str) -> None:
        self.operation = operation
        self.reason = reason
        self.mitigation = mitigation
        super().__init__(f"engine='dag-ml' {operation} cannot proceed: {reason}. {mitigation}")

def _cli_child_error(stdout: str) -> str:
    """Preserve CLI stdout/stderr, including nested ``Caused by`` and traceback lines.

    Selecting only the last ``Error:`` line hid the native cause of an intermittent
    JAX subprocess failure. Keep both ends of unusually large output so the
    top-level error and deepest cause remain visible without flooding JUnit.
    """
    detail = stdout.strip()
    if len(detail) <= 16000:
        return detail
    omitted = len(detail) - 16000
    return f"{detail[:8000]}\n... {omitted} CLI output characters omitted ...\n{detail[-8000:]}"


ONE_RECIPE_EACH = "Give one recipe for each branch, model or choice: nirs4all.run([recipe_1, recipe_2], dataset)"
BRANCH_FORMS = (
    "This branch does not run with these steps. After a splitter, without `exclude`, `sample_augmentation` or choices, these recipes run: branches that each have a model, then {'merge': 'mean'}, or {'merge': 'predictions'} and one model; "
    "branches without a model, then {'merge': 'features'} and one model; by_metadata with the same steps for all groups, then {'merge': 'concat'}; "
    f"by_source with the same steps for all sources, then {{'merge': 'mean'}}, or {{'merge': {{'sources': 'concat'}}}} and one model. {ONE_RECIPE_EACH}"
)


def _reject_multi_model(steps: list[Any], *, splitter: bool = True) -> None:
    """Refuse ambiguous model fan-out before binding the training views."""
    model_steps = [step for step in steps if isinstance(step, dict) and "model" in step]
    if len(model_steps) > 1:
        hint = "" if splitter else ". A MetaModel needs a splitter"
        raise DagMlUnsupported(f"These steps run with one model, and this recipe has {len(model_steps)}. {ONE_RECIPE_EACH}{hint}")


def _run_failure_kind(outcome: dict[str, Any]) -> str | None:
    """The ``error_kind`` the adapter emitted in a structured error frame for this run, or ``None``.

    Reads the dedicated structured field off the captured JSONL frames (``outcome["results"]``) — NOT a
    substring of stdout — so the classification cannot be spoofed by an error message that happens to
    contain the marker words. The last error frame wins (the failing node's). ``None`` when no node-level
    error frame was emitted (a dag-ml CLI/planner-level rejection before/around node execution).
    """
    kinds = [
        frame.get(_ERROR_KIND_KEY)
        for frame in outcome.get("results", [])
        if isinstance(frame, dict) and frame.get("type") == _ERROR_FRAME_TYPE and frame.get(_ERROR_KIND_KEY)
    ]
    return kinds[-1] if kinds else None


class OperatorRunFailure(RuntimeError):
    """An operator failed in a cross-validation that ran in a separate DAG-ML program."""

    code = ERROR_KIND_OPERATOR

    def __init__(self, message: str, error: str) -> None:
        super().__init__(message)
        self.context = {"error": error}


def _raise_run_failure(outcome: dict[str, Any], context: str) -> None:
    """Raise the structured capability refusal or propagate the child execution error."""
    cause = _cli_child_error(outcome["stdout"])
    if _run_failure_kind(outcome) == ERROR_KIND_UNSUPPORTED:
        raise DagMlUnsupported(f"{context} (rc={outcome['returncode']}): {cause}")
    message = f"{context} (rc={outcome['returncode']}): {cause}"
    if _run_failure_kind(outcome) == ERROR_KIND_OPERATOR:
        raise OperatorRunFailure(message, [frame for frame in outcome["results"] if frame.get(_ERROR_KIND_KEY)][-1]["error"]["message"])
    raise RuntimeError(message)
