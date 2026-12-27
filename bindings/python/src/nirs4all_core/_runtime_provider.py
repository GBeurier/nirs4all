"""Explicit offline resolution and preparation of trusted local runtimes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._native_pipeline import _invoke


def resolve_python_runtime(
    requirements: dict[str, Any],
    *,
    python: str | Path,
    uv: str | Path,
    wheelhouse: str | Path,
    cli: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve a POSIX Python wheel lock offline for review before preparation.

    Core uses the approved Python and uv executables and local wheelhouse
    with a ``nirs4all.python-requirements.v1`` request. Returns a
    ``nirs4all.python-wheels.v2`` lock without importing the selected wheels.
    """
    return _invoke(
        cli,
        "runtime-resolve-python",
        requirements,
        python=python,
        uv=uv,
        wheelhouse=wheelhouse,
    )


def resolve_r_runtime(
    requirements: dict[str, Any],
    *,
    bundle: str | Path,
    cli: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve an approved Linux R bundle to an exact private library lock.

    Core verifies a private copy and starts its Rscript to check the ranges
    in a nirs4all.r-requirements.v1 request. Review the complete resulting
    nirs4all.r-library.v1 lock before calling prepare_r_runtime.
    """
    return _invoke(cli, "runtime-resolve-r", requirements, bundle=bundle)


def prepare_python_runtime(
    lock: dict[str, Any],
    *,
    destination: str | Path,
    python: str | Path,
    uv: str | Path,
    wheelhouse: str | Path,
    restore_inventory_sha256: str | None = None,
    cli: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare a trusted POSIX Python environment under an existing cache directory.

    Core uses the supplied Python and uv executables, local wheels and
    ``nirs4all.python-wheels.v2`` or original v1 lock. Preparation executes the
    import probes.
    For recovery, supply the previous response's ``inventory["lock_sha256"]``.
    Returns the resolution digest, installation, inventory and reuse flag.
    """
    return _invoke(
        cli,
        "runtime-prepare-python",
        lock,
        destination=destination,
        python=python,
        uv=uv,
        wheelhouse=wheelhouse,
        restore_inventory_sha256=restore_inventory_sha256,
    )


def prepare_r_runtime(
    lock: dict[str, Any],
    *,
    destination: str | Path,
    bundle: str | Path,
    restore_inventory_sha256: str | None = None,
    cli: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare a trusted Linux R distribution under an existing cache directory.

    Core checks the private bundle copy against the ``nirs4all.r-library.v1``
    lock before running Rscript and loading the requested namespaces.
    For recovery, supply the previous response's ``inventory["lock_sha256"]``.
    Returns the resolution digest, installation, inventory and reuse flag.
    """
    return _invoke(
        cli,
        "runtime-prepare-r",
        lock,
        destination=destination,
        bundle=bundle,
        restore_inventory_sha256=restore_inventory_sha256,
    )


def restore_runtimes(
    workspace: str | Path,
    request: dict[str, Any],
    *,
    destination: str | Path,
    cli: str | Path | None = None,
) -> dict[str, Any]:
    """Restore one managed run from host-approved local tools and archives.

    Inspect with the read-only workspace operation ``plan_installations``.
    Supply a ``nirs4all.runtime-restore.v1`` request with independent approval
    of both digests per installation. This explicit operation can run code.
    Its ``prepared`` list contains private local paths. Verify installations
    against the retained run before dispatch.
    """
    return _invoke(
        cli, "runtime-restore", request, workspace=workspace, destination=destination
    )


def bind_training_runtimes(
    training_request: str | Path,
    request: dict[str, Any],
    *,
    cli: str | Path | None = None,
) -> dict[str, Any]:
    """Match all nodes of an original DAG training request to local installations.

    Pass the path to the signed request and a trusted
    ``nirs4all.runtime-bind-training.v1`` record with requirements and candidates.
    Returns zero-based indices into the supplied installation list. Core
    measures the selected files without loading models or starting workers.
    """
    return _invoke(
        cli, "runtime-bind-training", request, training_request=training_request
    )
