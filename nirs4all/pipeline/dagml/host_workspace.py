"""Publish dense DAG results and a Python REFIT as one Core project entry."""

from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any

from nirs4all.api.result import PredictResult, RunResult

_CODEC = "nirs4all-sdk-host-n4a.v1"


def check_host_pipeline(pipeline: Any) -> None:
    """Admit one fixed scikit-learn fit on original observations."""
    from nirs4all_core import native_workspace_capabilities
    from sklearn.base import BaseEstimator, is_classifier, is_regressor

    from .steps import _is_split_step

    if "import_host_experiment" not in native_workspace_capabilities()["operations"]:
        raise ValueError("This native workspace requires Core support for import_host_experiment")
    steps = [step for step in pipeline if not _is_split_step(step)] if isinstance(pipeline, list) else []
    if not steps or len(steps) + 1 != len(pipeline):
        raise ValueError("A native workspace host experiment requires one splitter")
    model = steps[-1]
    if isinstance(model, dict) and set(model) <= {"model", "name"}:
        model = model.get("model")
    if not type(model).__module__.startswith("sklearn.") or not (is_regressor(model) or is_classifier(model)):
        raise ValueError("A native workspace host experiment requires one fixed scikit-learn regressor or classifier")
    for step in steps[:-1]:
        if (not type(step).__module__.startswith(("sklearn.", "n4m.")) or not callable(getattr(step, "transform", None))
                or is_regressor(step) or is_classifier(step)):
            raise ValueError("A native workspace host experiment requires a sequence of scikit-learn or Methods transforms")
    for component in [*steps[:-1], model]:
        if isinstance(component, BaseEstimator) and any(
            isinstance(value, BaseEstimator) for value in component.get_params(deep=True).values()
        ):
            raise ValueError("A native workspace host experiment requires fixed components without nested estimators")


def installation() -> dict[str, Any]:
    """Describe the Python controller files Core must measure without invoking them."""
    from importlib.metadata import distribution

    import dag_ml._dag_ml as dag_native
    import n4m

    from nirs4all.api import result
    from nirs4all.pipeline.bundle import loader

    from . import general_archive, node_runner

    files = {
        "sdk-controller": node_runner.__file__, "sdk-result": result.__file__,
        "dag-ml": dag_native.__file__, "n4m": n4m.library_path(),
        "host-archive": general_archive.__file__, "host-workspace": __file__, "bundle-loader": loader.__file__,
    }
    for package in ("scikit-learn", "numpy", "scipy", "joblib"):
        dist = distribution(package)
        metadata = next((f for f in dist.files or [] if f.name == "METADATA" and f.parent.name.endswith(".dist-info")), None)
        if metadata is None:
            raise ValueError(f"Missing installed package metadata for {package}")
        files[package] = str(dist.locate_file(metadata))
    return {
        "runtime": "python", "executable": str(Path(sys.executable).resolve(strict=True)),
        "components": [{"id": name, "path": str(Path(file).resolve(strict=True))} for name, file in files.items()],
    }


def _check_archive(path: Path, run_id: str, artifact_id: str) -> None:
    """Check the inert SDK manifest before accepting or loading the fitted state."""
    from nirs4all import inspect_n4a

    inventory = inspect_n4a(path, include_host_json=True)
    manifests = [d["json"] for d in inventory["documents"] if d["role"] == "bundle_manifest"]
    if (len(manifests) != 1 or manifests[0].get("source_type") != "dagml_native"
            or manifests[0].get("dagml_run_id") != run_id or manifests[0].get("dagml_artifact_count") != 1
            or manifests[0].get("dagml_artifact_id") != artifact_id):
        raise ValueError("Python REFIT archive does not identify this run and artifact")


def publish(path: Path, measured: dict[str, Any], result: RunResult) -> None:
    """Commit a complete result only if the project and runtime still match."""
    from nirs4all_core import native_workspace

    from nirs4all import __version__

    from .cancellation import check_cancellation
    from .native_results import _producer_node_from_artifact_id, write_workspace_experiment
    from .native_workspace_projection import NativeWorkspacePublicationError

    check_cancellation()
    try:
        artifact, = result._dagml_refit_artifacts
        node = _producer_node_from_artifact_id(artifact["artifact_id"])
        with tempfile.TemporaryDirectory(prefix="n4a-host-refit-") as directory:
            root = Path(directory)
            archive = result.export(root / "model.n4a")
            with archive.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            descriptor = {
                "codec": _CODEC, "sha256": digest,
                "controller_id": artifact["controller_id"], "controller_version": __version__,
                "requirement": {"node": node, "runtime": "python", "lock_sha256": measured["result"]["lock_sha256"]},
            }
            experiment = root / "experiment"
            run_id = write_workspace_experiment(result, experiment, descriptor)
            _check_archive(archive, run_id, artifact["artifact_id"])
            archive.rename(experiment / "host_state")
            current = native_workspace(path, "runtime_inventory", installation=installation(), read_only=True)
            if current["result"] != measured["result"]:
                raise RuntimeError("inventory_changed: the measured runtime changed during training")
            check_cancellation()
            receipt = native_workspace(
                path, "import_host_experiment", workspace_id=measured["workspace_id"], expected_revision=measured["revision"],
                artifact=str(experiment),
            )
    except (RuntimeError, ValueError, OSError, TypeError, KeyError) as exc:
        from .cancellation import DagRunCancelled

        if isinstance(exc, DagRunCancelled):
            raise
        raise NativeWorkspacePublicationError(str(exc), result) from exc
    for metadata in result.per_dataset.values():
        metadata.update(run_id=run_id, workspace_path=str(path), workspace_id=receipt["workspace_id"],
                        workspace_revision=receipt["revision"], workspace_schema=receipt["schema"])


def predict_host_refit(path: Path, run_id: str, data: Any) -> PredictResult:
    """Replay only after the caller has explicitly trusted this project's Python state."""
    from nirs4all_core import native_workspace, open_experiment

    from nirs4all import __version__, predict

    from .node_runner import _artifact_id

    checked = native_workspace(path, "verify_installations", read_only=True, run_id=run_id, installations=[installation()])
    with tempfile.TemporaryDirectory(prefix="n4a-host-replay-") as directory:
        root = Path(directory) / "experiment"
        receipt = native_workspace(path, "export_run", read_only=True, expected_revision=checked["revision"], run_id=run_id, destination=str(root))
        entry = receipt["result"]
        refit = entry.get("host_refit") or {}
        if receipt["workspace_id"] != checked["workspace_id"] or entry["sha256"] != checked["result"]["package_sha256"]:
            raise ValueError("Workspace experiment changed after installation verification")
        if refit.get("codec") != _CODEC or refit.get("controller_version") != __version__:
            raise ValueError("Unsupported Python host REFIT codec or SDK version")
        experiment = open_experiment(root)
        if experiment.view["manifest"]["host_refit"] != refit:
            raise ValueError("Workspace experiment host REFIT descriptor mismatch")
        archive = root / "host_state"
        _check_archive(archive, run_id, _artifact_id(refit["requirement"]["node"], entry["winner_variant_id"]))
        return predict(model=archive, data=data, engine="dag-ml")
