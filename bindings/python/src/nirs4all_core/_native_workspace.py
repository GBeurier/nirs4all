"""One-shot access to a local Core project, independent of SDK snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._native_pipeline import _hosts, _invoke

if TYPE_CHECKING:
    from ._workspace import Workspace


def workspace(path: str | Path | Workspace, operation: str, *, read_only: bool = False, **fields: Any) -> Any:
    """Run one operation on a workspace and return its result."""
    return native_workspace(path, operation, read_only=read_only, **fields)["result"]


def native_workspace(
    path: str | Path | Workspace,
    operation: str,
    *,
    read_only: bool = False,
    cli: str | Path | None = None,
    methods_library_path: str | Path | None = None,
    host: Any = None,
    **fields: Any,
) -> dict[str, Any]:
    """Run a native workspace operation and return the revision and result.

    Supply the local Methods library only for explicit native prediction, and ``host``
    for a model with the operators of a host: see ``run_pipeline``.
    The append operation takes the path to a native multimodal export.
    Pass expected_workspace_id and expected_revision to pin a project at
    a directory. A stale precondition fails even on an identical retry.
    A read can pass at_revision instead, to see the project as it was at that
    revision after later writes. It fails once a run was removed since then.
    For ``append_prediction``, an optional ``source_run`` with ``run_id``
    and ``sha256`` requires both pins and a matching retained experiment.
    For a named output set include the selected ``output_binding_id`` in
    ``source_run``. Omit this field for a single fitted model.
    This records the host's declaration. It does not certify execution.
    The historical reference survives removal of the experiment.
    """
    from ._workspace import Workspace

    if "name" in fields:
        raise ValueError("The operation name is reserved")
    request: dict[str, Any] = {
        "schema": "nirs4all.native-workspace.v1",
        "read_only": read_only,
    }
    if isinstance(path, Workspace):
        request.update(path._pin())
        cli = cli or path._cli
        path = path.path
    for key in ("expected_revision", "at_revision", "expected_workspace_id"):
        if key in fields:
            request[key] = fields.pop(key)
    request["operation"] = {"name": operation, **fields}
    return _invoke(
        cli,
        "workspace",
        request,
        workspace=path,
        methods_library=methods_library_path,
        hosts=_hosts(host),
    )


def native_workspace_capabilities(*, cli: str | Path | None = None) -> dict[str, Any]:
    """Describe this Core build's workspace operations without opening a project.

    A read-only operation leaves the catalog unchanged. It can still create an
    export or require a separately supplied Methods library.
    """
    return _invoke(cli, "workspace-capabilities", None)
