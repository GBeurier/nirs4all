"""Publish completed Methods training directly through Core's project contract."""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from nirs4all.api.result import RunResult
from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor

from .methods_multimodal import MethodsMultimodalRunResult


class NativeWorkspacePublicationError(RuntimeError):
    """The workspace did not store a completed run. ``result`` holds its scores, predictions and models."""

    def __init__(self, message: str, result: RunResult) -> None:
        super().__init__(message)
        self.result = result


# What the current public run has reached: its workspace ``path``, its ``dataset`` and, after a first result, ``stored``.
RUN_ATTEMPT: ContextVar[dict[str, Any] | None] = ContextVar("nirs4all_run_attempt", default=None)


@contextmanager
def keep_result(path: Path, result: RunResult) -> Iterator[None]:
    """Attach the completed result to the error when the workspace cannot store it."""
    from .cancellation import DagRunCancelled

    try:
        yield
    except DagRunCancelled:
        raise
    except Exception as exc:
        raise NativeWorkspacePublicationError(
            f"The run is complete, but the workspace {path} did not store it. This exception has the result in its 'result' attribute: {exc}", result,
        ) from exc


def prepare_native_workspace(path: Path, *, model: Any, host_refit: bool, save_artifacts: bool | None) -> dict[str, Any]:
    """Pin the project. Python host controllers are measured after the DAG resolves its variants."""
    from nirs4all.workspace._project import ensure_project

    identity = ensure_project(path)
    if not save_artifacts and model is None:
        return identity
    if not save_artifacts:
        raise ValueError("A native workspace Methods experiment requires save_artifacts=True")
    if not isinstance(model, (MultimodalClassifier, MultimodalRegressor)):
        if not host_refit:
            raise ValueError("A native workspace host experiment requires one local REFIT")
        return identity

    return _measure_runtime(path, classification=isinstance(model, MultimodalClassifier))


def _measure_runtime(path: Path, *, classification: bool) -> dict[str, Any]:
    """Measure files selected by the loaded Python modules in this process."""
    import dag_ml._dag_ml as dag_native
    import n4m
    from nirs4all_core import native_workspace
    from nirs4all_core.methods import multimodal

    from . import methods_multimodal

    library = Path(n4m.library_path())
    if not library.is_absolute() or not library.is_file():
        raise ValueError("A native workspace requires the absolute path of the loaded Methods library")
    components = [
        {"id": "controller", "path": str(Path(multimodal.__file__).resolve(strict=True))},
        {"id": "n4m", "path": str(library.resolve(strict=True))},
        {"id": "sdk-controller", "path": str(Path(methods_multimodal.__file__).resolve(strict=True))},
        {"id": "dag-ml", "path": str(Path(dag_native.__file__).resolve(strict=True))},
    ]
    if classification:
        from nirs4all_core.methods import classification as controller

        from . import methods_classification

        components.extend([
            {"id": "classifier-controller", "path": str(Path(controller.__file__).resolve(strict=True))},
            {"id": "sdk-classifier-controller", "path": str(Path(methods_classification.__file__).resolve(strict=True))},
        ])
    installation = {
        "runtime": "python",
        "executable": str(Path(sys.executable).resolve(strict=True)),
        "components": components,
    }
    return native_workspace(path, "runtime_inventory", installation=installation, read_only=True)


def publish_native_workspace_result(path: Path, measured: dict[str, Any], result: MethodsMultimodalRunResult) -> None:
    """Let Core validate the signed request and linked DAG roots in one append."""
    from nirs4all.workspace._project import publish_at_current_revision

    from .cancellation import check_cancellation
    from .methods_classification import PROFILE as CLASSIFICATION_PROFILE

    inventory = measured["result"]
    if inventory is None:
        raise ValueError("Portable Methods publication requires a measured runtime inventory")
    package = result._methods_multimodal_package
    requirements = [
        {"node": node, "runtime": "python", "lock_sha256": inventory["lock_sha256"]}
        for node in package.to_dict()["predictor_node_ids"]
    ]
    with tempfile.TemporaryDirectory(prefix="n4a-training-") as directory:
        root = Path(directory)
        request_path, outcome_path, package_path = root / "request.json", root / "outcome.json", root / "package.json"
        request_path.write_text(json.dumps(result.methods_multimodal_training_request, allow_nan=False), encoding="utf-8")
        outcome_path.write_text(result._methods_multimodal_outcome.json(), encoding="utf-8")
        package_path.write_text(package.json(), encoding="utf-8")
        check_cancellation()
        current = _measure_runtime(path, classification=result.native_profile == CLASSIFICATION_PROFILE)
        if current["result"] != inventory:
            raise RuntimeError("inventory_changed: the measured runtime changed during training")
        # Core checks the workspace and the revision on the same catalog connection.
        receipt = publish_at_current_revision(
            path, "import_training", expected_workspace_id=measured["workspace_id"], workspace_id=measured["workspace_id"],
            training_request=str(request_path),
            outcome=str(outcome_path), package=str(package_path), requirements=requirements, inventories=[inventory],
        )
    for metadata in result.per_dataset.values():
        metadata.update(run_id=receipt["result"]["run_id"], workspace_path=str(path), workspace_id=receipt["workspace_id"],
                        workspace_revision=receipt["revision"], workspace_schema=receipt["schema"])
    if (attempt := RUN_ATTEMPT.get()) is not None:
        attempt["stored"] = True
