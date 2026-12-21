"""Publish dense DAG results and a Python REFIT as one Core project entry."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from nirs4all.api.result import PredictResult, RunResult

from .workspace_record import run_companion

_CODEC = "nirs4all-sdk-host-n4a.v1"


def check_host_pipeline(pipeline: Any) -> None:
    """Check host prerequisites. The DAG owns branch and merge validation."""
    from nirs4all_core import native_workspace_capabilities
    from sklearn.base import BaseEstimator, is_classifier, is_regressor

    from .detect import _duplication_branch_bodies
    from .steps import _is_split_step

    if "import_host_experiment" not in native_workspace_capabilities()["operations"]:
        raise ValueError("This native workspace requires Core support for import_host_experiment")
    steps = [step for step in pipeline if not _is_split_step(step)] if isinstance(pipeline, list) else []
    if not steps or len(steps) + 1 != len(pipeline):
        raise ValueError("A native workspace host experiment requires one splitter")

    def check_component(step: Any, *, model: bool = False) -> None:
        target = isinstance(step, dict) and set(step) == {"y_processing"}
        if isinstance(step, dict) and "model" in step and set(step) <= {"model", "name"}:
            component, model = step["model"], True
        else:
            component = step["y_processing"] if target else step
        module = type(component).__module__
        if model:
            if not module.startswith("sklearn.") or not (is_regressor(component) or is_classifier(component)):
                raise ValueError("A native workspace host experiment requires fixed scikit-learn estimators")
        elif (not module.startswith(("sklearn.", "n4m.")) or not callable(getattr(component, "transform", None))
              or is_regressor(component) or is_classifier(component)
              or (target and not callable(getattr(component, "inverse_transform", None)))):
            raise ValueError("A native workspace host experiment requires transforms and invertible target processing")
        if isinstance(component, BaseEstimator) and any(
            isinstance(value, BaseEstimator) for value in component.get_params(deep=True).values()
        ):
            raise ValueError("A native workspace host experiment requires fixed components without nested estimators")

    check_component(steps[-1], model=True)
    for step in steps[:-1]:
        if isinstance(step, dict) and set(step) == {"merge"}:
            continue
        bodies = _duplication_branch_bodies(step)
        if bodies is None:
            check_component(step)
        else:
            for body in bodies:
                for member in body:
                    check_component(member)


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


def _check_archive(path: Path, run_id: str, artifact_id: str, *, replay: dict[str, Any] | None = None) -> None:
    """Check the inert SDK manifest before accepting or loading the fitted state."""
    from nirs4all import inspect_n4a

    inventory = inspect_n4a(path, include_host_json=True)
    manifests = [d["json"] for d in inventory["documents"] if d["role"] == "bundle_manifest"]
    manifest = manifests[0] if len(manifests) == 1 else {}
    if manifest.get("source_type") != "dagml_native" or manifest.get("dagml_run_id") != run_id:
        raise ValueError("Python REFIT archive does not identify this run and artifact")
    if replay is None:
        if (manifest.get("dagml_artifact_count") != 1 or manifest.get("dagml_artifact_id") != artifact_id
                or "dagml_stacking_replay" in manifest):
            raise ValueError("Python REFIT archive does not identify this run and artifact")
        return
    bases = replay.get("base_producers")
    if (not isinstance(bases, list) or not bases
            or manifest.get("dagml_native_export_shape") != "branch_stacking_predictions"
            or manifest.get("dagml_artifact_count") != len(bases) + 1
            or manifest.get("dagml_stacking_base_count") != len(bases)
            or manifest.get("dagml_stacking_meta_artifact_id") != artifact_id
            or replay.get("meta_artifact_id") != artifact_id
            or manifest.get("dagml_stacking_replay") != replay):
        raise ValueError("Python REFIT archive does not identify the captured stacking dependencies")


def _terminal(result: RunResult) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resolve the actual exported terminal and retain its ordered feature construction."""
    from .native_results import _producer_node_from_artifact_id

    artifacts = result._dagml_refit_artifacts
    if len(artifacts) == 1:
        return artifacts[0], None
    if not artifacts or result._dagml_results_dir is None:
        raise ValueError("Missing captured REFIT artifacts")
    manifest = json.loads((result._dagml_results_dir / "manifest.json").read_bytes())
    replay = manifest.get("stacking_replay")
    if not isinstance(replay, dict) or replay.get("schema_version") != 1:
        raise ValueError("Workspace publication requires one captured terminal model")
    by_id = {a["artifact_id"]: a for a in artifacts}
    terminal = by_id[replay["meta_artifact_id"]]
    dependencies = [*replay["base_producers"], {"artifact_id": terminal["artifact_id"], "producer_node": replay["producer_node"]}]
    if (len(by_id) != len(artifacts) or len(dependencies) != len(artifacts)
            or set(by_id) != {item["artifact_id"] for item in dependencies}
            or any(_producer_node_from_artifact_id(item["artifact_id"]) != item["producer_node"] for item in dependencies)):
        raise ValueError("Incomplete or ambiguous captured stacking dependencies")
    return terminal, replay


def _entry_identity(experiment: Path, refit: dict[str, Any] | None = None) -> dict[str, Any]:
    """Capture the same immutable experiment reference that Core verifies on import."""
    raw = (experiment / "experiment.json").read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "winner_variant_id": json.loads(raw)["winner_variant_id"], "host_refit": refit}


def publish_report(path: Path, measured: dict[str, Any], result: RunResult, header: dict[str, Any]) -> None:
    """Keep the original score and prediction evidence without serializing Python state."""
    from nirs4all_core import native_workspace

    from .cancellation import DagRunCancelled, check_cancellation
    from .native_results import write_workspace_experiment
    from .native_workspace_projection import NativeWorkspacePublicationError

    check_cancellation()
    try:
        with tempfile.TemporaryDirectory(prefix="n4a-report-") as directory:
            experiment = Path(directory) / "experiment"
            run_id = write_workspace_experiment(result, experiment)
            entry = _entry_identity(experiment)
            companion, chains = run_companion(result, header, run_id, entry)
            check_cancellation()
            receipt = native_workspace(path, "import_experiment", expected_workspace_id=measured["workspace_id"],
                                       artifact=str(experiment), companion=companion)
    except DagRunCancelled:
        raise
    except (RuntimeError, ValueError, OSError, TypeError, KeyError) as exc:
        raise NativeWorkspacePublicationError(str(exc), result) from exc
    _attach_receipt(result, path, run_id, receipt, entry, chains)


def publish(path: Path, measured: dict[str, Any], result: RunResult, header: dict[str, Any]) -> None:
    """Commit a complete result only if the project and runtime still match."""
    from nirs4all_core import native_workspace

    from nirs4all import __version__

    from .cancellation import check_cancellation
    from .native_results import _producer_node_from_artifact_id, write_workspace_experiment
    from .native_workspace_projection import NativeWorkspacePublicationError

    check_cancellation()
    try:
        with tempfile.TemporaryDirectory(prefix="n4a-host-refit-") as directory:
            root = Path(directory)
            archive = result.export(root / "model.n4a")
            artifact, replay = _terminal(result)
            node = _producer_node_from_artifact_id(artifact["artifact_id"])
            with archive.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            descriptor = {
                "codec": _CODEC, "sha256": digest,
                "controller_id": artifact["controller_id"], "controller_version": __version__,
                "requirement": {"node": node, "runtime": "python", "lock_sha256": measured["result"]["lock_sha256"]},
            }
            experiment = root / "experiment"
            run_id = write_workspace_experiment(result, experiment, descriptor, replay=replay)
            entry = _entry_identity(experiment, descriptor)
            companion, chains = run_companion(result, header, run_id, entry)
            _check_archive(archive, run_id, artifact["artifact_id"], replay=replay)
            archive.rename(experiment / "host_state")
            current = native_workspace(path, "runtime_inventory", installation=installation(), read_only=True)
            if current["result"] != measured["result"]:
                raise RuntimeError("inventory_changed: the measured runtime changed during training")
            check_cancellation()
            receipt = native_workspace(
                path, "import_host_experiment", workspace_id=measured["workspace_id"], expected_revision=measured["revision"],
                artifact=str(experiment), companion=companion,
            )
    except (RuntimeError, ValueError, OSError, TypeError, KeyError) as exc:
        from .cancellation import DagRunCancelled

        if isinstance(exc, DagRunCancelled):
            raise
        raise NativeWorkspacePublicationError(str(exc), result) from exc
    _attach_receipt(result, path, run_id, receipt, entry, chains)


def _attach_receipt(
    result: RunResult, path: Path, run_id: str, receipt: dict[str, Any], entry: dict[str, Any], chains: list[dict[str, Any]],
) -> None:
    for metadata in result.per_dataset.values():
        metadata.update(run_id=run_id, workspace_path=str(path), workspace_id=receipt["workspace_id"],
                        workspace_revision=receipt["revision"], workspace_schema=receipt["schema"])
    locator = {"workspace_id": receipt["workspace_id"], "run_id": run_id, "sha256": entry["sha256"]}
    by_id = {prediction["prediction_id"]: chain for chain in chains for prediction in chain["predictions"]}
    for row in result.predictions._buffer:
        chain = by_id[row["id"]]
        row.update(workspace_path=str(path), chain_id=chain["chain_id"], pipeline_uid=chain["pipeline_id"],
                   model_classname=chain["model_class"], preprocessings=chain["preprocessings"])
        row["result_metadata"]["workspace_run"] = dict(locator)


def _is_retained_projection(entry: dict[str, Any], projection: dict[str, Any]) -> bool:
    refit = entry.get("host_refit")
    if not refit or projection.get("role") != "refit" or projection.get("variant_id") != entry["winner_variant_id"]:
        return False
    sources = projection.get("score_provenance") or {}
    return any(sources.get(partition, {}).get("producer_node") == refit["requirement"]["node"] for partition in ("train", "test"))


def workspace_selection(source: Any) -> bool:
    """Identify a Core-backed SDK selection without granting permission to load it."""
    if not isinstance(source, dict):
        return False
    metadata = source.get("result_metadata")
    if not isinstance(metadata, dict) or "workspace_run" not in metadata:
        return False
    locator = metadata["workspace_run"]
    if not isinstance(locator, dict) or source.get("chain_id") != locator.get("run_id") or source.get("fold_id") != "final":
        raise ValueError("Selected prediction has no retained workspace REFIT")
    return True


@contextmanager
def verified_host_refit(
    path: Path, run_id: str, selection: dict[str, Any] | None = None, *, retrain: bool = False,
) -> Iterator[tuple[Path, str, dict[str, str]]]:
    """Expose the inert, installation-bound archive for the duration of a trusted call."""
    from nirs4all_core import native_workspace, open_experiment

    from nirs4all import __version__

    from .node_runner import _artifact_id

    checked = native_workspace(path, "verify_installations", read_only=True, run_id=run_id, installations=[installation()])
    with tempfile.TemporaryDirectory(prefix="n4a-host-replay-") as directory:
        root = Path(directory) / "experiment"
        receipt = native_workspace(path, "export_run", read_only=True, expected_workspace_id=checked["workspace_id"],
                                   expected_revision=checked["revision"], run_id=run_id, destination=str(root))
        entry = receipt["result"]
        refit = entry.get("host_refit") or {}
        if receipt["workspace_id"] != checked["workspace_id"] or entry["sha256"] != checked["result"]["package_sha256"]:
            raise ValueError("Workspace experiment changed after installation verification")
        if refit.get("codec") != _CODEC or refit.get("controller_version") != __version__:
            raise ValueError("Unsupported Python host REFIT codec or SDK version")
        locator = {"workspace_id": receipt["workspace_id"], "run_id": run_id, "sha256": entry["sha256"]}
        if selection is not None:
            metadata = selection["result_metadata"]
            if (metadata["workspace_run"] != locator or selection.get("fold_id") != "final"
                    or not _is_retained_projection(entry, metadata.get("dagml_projection") or {})):
                raise ValueError("Selected prediction does not identify this retained workspace REFIT")
        experiment = open_experiment(root)
        if experiment.view["manifest"]["host_refit"] != refit:
            raise ValueError("Workspace experiment host REFIT descriptor mismatch")
        archive = root / "host_state"
        replay = experiment.view["manifest"].get("stacking_replay")
        if retrain and replay is not None:
            raise ValueError("A captured stacking REFIT supports prediction only. Train its original recipe for a new stack.")
        _check_archive(archive, run_id, _artifact_id(refit["requirement"]["node"], entry["winner_variant_id"]), replay=replay)
        yield archive, "sha256:" + refit["sha256"], locator


def predict_host_refit(path: Path, run_id: str, data: Any, *, selection: dict[str, Any] | None = None) -> PredictResult:
    """Replay only after the caller has explicitly trusted this project's Python state."""
    from .general_archive import predict_general_archive

    with verified_host_refit(path, run_id, selection) as (archive, fingerprint, _):
        prediction = predict_general_archive(archive, data, expected_archive_fingerprint=fingerprint)
        prediction.metadata.update(chain_id=run_id, workspace_path=str(path), artifact_scope="full_training_refit", cv_artifacts_available=False)
        return prediction
