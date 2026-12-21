"""Exact Studio job and dataset identities on library-owned workspace runs."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .studio_scientific import StudioScientificJobError

if TYPE_CHECKING:
    from nirs4all_core import Workspace

STUDIO_LINEAGE_PROFILE = "nirs4all.python.studio-lineage.v1"

_Runs = dict[str, tuple[dict[str, Any], dict[str, Any]]]
_Associations = dict[tuple[str, str], tuple[dict[str, Any], list[str]]]


def validate_studio_provenance(value: Any, job_id: str) -> dict[str, Any]:
    """Validate the bounded host-provided identity map before scientific work."""
    if (not isinstance(job_id, str) or not job_id or len(job_id.encode("utf-8")) > 256 or any(ord(char) < 32 for char in job_id)
            or not isinstance(value, dict) or set(value) != {"job_id", "dataset_ids_by_hash"} or value.get("job_id") != job_id):
        raise StudioScientificJobError("invalid_provenance", "Studio provenance must bind this job and an exact dataset hash map")
    mapping = value["dataset_ids_by_hash"]
    if not isinstance(mapping, dict) or not 1 <= len(mapping) <= 256:
        raise StudioScientificJobError("invalid_provenance", "Studio dataset hash map must contain 1 to 256 identities")
    if any(not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
           or not isinstance(identifier, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}", identifier) is None
           for digest, identifier in mapping.items()):
        raise StudioScientificJobError("invalid_provenance", "Studio provenance requires SHA-256 content hashes and bounded dataset identifiers")
    return {"job_id": job_id, "dataset_ids_by_hash": dict(mapping)}


def studio_run_associations(records: list[dict[str, Any]]) -> _Associations:
    """Verify SDK associations and index them by exact owner run and digest."""
    associations: _Associations = {}
    for record in records:
        payload_json = record["payload_json"]
        if hashlib.sha256(payload_json.encode()).hexdigest() != record["fingerprint"]:
            raise ValueError("Studio association fingerprint mismatch")
        payload = json.loads(payload_json)
        provenance = payload["provenance"]
        validate_studio_provenance(provenance, provenance["job_id"])
        runs = payload["runs"]
        references = [{"kind": "run", "run_id": key, "sha256": run["sha256"]} for key, run in sorted(runs.items())]
        if references != record["references"]:
            raise ValueError("Studio association does not identify its referenced runs")
        for key, run in runs.items():
            identity = (key, run["sha256"])
            if identity in associations:
                raise ValueError("A workspace run has multiple Studio associations")
            associations[identity] = (provenance, run["dataset_ids"])
    return associations


def attach_studio_association(run_id: str, entry: dict[str, Any], run: dict[str, Any], associations: _Associations) -> None:
    """Project Studio labels onto a run with the exact recorded owner digest."""
    association = associations.get((run_id, entry["sha256"]))
    if association is None:
        return
    provenance, ids = association
    if ids != [provenance["dataset_ids_by_hash"].get(run["dataset"]["hash"])] or not ids[0]:
        raise ValueError("Studio association conflicts with the published dataset")
    run["config"]["studio_provenance"] = provenance
    run["dataset"]["linked_dataset_id"] = ids[0]


def _open_workspace(path: str | Path) -> Workspace:
    from nirs4all_core import open_workspace

    from nirs4all.workspace._project import require_project

    require_project(path)
    return open_workspace(path)


def _published_runs(project: Workspace) -> _Runs:
    from nirs4all.pipeline.dagml.workspace_record import PROFILE

    catalog = project.index
    entries = {(entry["run_id"], entry["sha256"]): entry
               for entry in [*catalog["runs"], *catalog.get("experiment_variants", [])]}
    runs = {}
    for record in project.records(PROFILE):
        run_id = record["record_id"]
        reference, = (r for r in record["references"] if r["kind"] == "run" and r["run_id"] == run_id)
        entry = entries.get((run_id, reference["sha256"]))
        if entry is not None:
            runs[run_id] = (entry, json.loads(record["payload_json"]))
    return runs


def _associate(project: Workspace, runs: _Runs, run_ids: list[str], provenance: dict[str, Any]) -> dict[str, str]:
    from nirs4all_core import native_workspace

    prior = studio_run_associations(project.records(STUDIO_LINEAGE_PROFILE))
    resolved, pending = {}, {}
    for run_id in dict.fromkeys(run_ids):
        pair = runs.get(run_id)
        if pair is None:
            raise StudioScientificJobError("missing_persistence", "Cannot attach provenance to an absent workspace run")
        entry, run = pair
        digest = entry["sha256"]
        dataset_id = provenance["dataset_ids_by_hash"].get(run["dataset"]["hash"])
        if dataset_id is None:
            raise StudioScientificJobError("provenance_mismatch", "Recorded dataset content does not match the authorized Studio hash map")
        existing = prior.get((run_id, digest))
        if existing is None:
            pending[run_id] = {"sha256": digest, "dataset_ids": [dataset_id]}
        elif existing != (provenance, [dataset_id]):
            raise StudioScientificJobError("provenance_conflict", "A workspace run already belongs to different Studio provenance")
        resolved[run_id] = dataset_id
    if pending:
        payload_json = json.dumps({"provenance": provenance, "runs": pending}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        fingerprint = hashlib.sha256(payload_json.encode()).hexdigest()
        native_workspace(
            project.path, "append_record", profile=STUDIO_LINEAGE_PROFILE, record_id=fingerprint, fingerprint=fingerprint,
            payload_json=payload_json,
            references=[{"kind": "run", "run_id": key, "sha256": value["sha256"]} for key, value in sorted(pending.items())],
            expected_workspace_id=project.workspace_id, expected_revision=project.revision,
        )
    return resolved


def record_studio_run_provenance(workspace_path: str | Path, run_ids: list[str], provenance: dict[str, Any]) -> dict[str, str]:
    """Attach the declared identities once to the exact published experiments."""
    provenance = validate_studio_provenance(provenance, provenance.get("job_id", ""))
    with _open_workspace(workspace_path) as project:
        return _associate(project, _published_runs(project), run_ids, provenance)


def recover_studio_job_lineage(workspace_path: str | Path, *, pipeline: list[Any], datasets: list[dict[str, Any]],
                              run_name: str, started_at: str, completed_at: str) -> dict[str, Any]:
    """Read job lineage only when recipe, cohort, exact name and time agree.

    Recovery never fits or mutates a workspace. A caller may persist the
    returned identities using its existing job authority.
    """
    try:
        project = _open_workspace(workspace_path)
    except FileNotFoundError:
        runs: _Runs = {}
    else:
        with project:
            runs = _published_runs(project)
    return _recover(runs, pipeline=pipeline, datasets=datasets, run_name=run_name,
                    started_at=started_at, completed_at=completed_at)


def _recover(runs: _Runs, *, pipeline: list[Any], datasets: list[dict[str, Any]],
             run_name: str, started_at: str, completed_at: str) -> dict[str, Any]:
    from nirs4all.api.run import _is_single_pipeline
    from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component
    from nirs4all.pipeline.dagml.dataset import _materialize_dataset
    from nirs4all.pipeline.dagml.sequential_models import sequential_model_pipelines

    def timestamp(value: str) -> datetime:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)

    start, end = timestamp(started_at), timestamp(completed_at)
    if end < start or (end - start).total_seconds() > 86_400:
        raise ValueError("Lineage recovery requires a bounded valid job interval")
    if not 1 <= len(datasets) <= 256 or not pipeline or len(pipeline) > 256:
        raise ValueError("Lineage recovery requires bounded pipeline/dataset declarations")
    # Workspace timestamps have one-second precision. Compare their exact
    # recorded interval rather than requiring an unavailable fractional part.
    start, end = start.replace(microsecond=0), end.replace(microsecond=0)

    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            if str(value.get("class", "")).endswith(".FrozenDagMlSplitStep"):
                return normalize(value.get("params", {}).get("splitter"))
            return {key: normalize(child) for key, child in value.items()}
        if isinstance(value, list):
            return [normalize(child) for child in value]
        return value

    def recipe(value: Any) -> Any:
        # Canonicalize alias module paths and default parameters through the
        # same serializer used by publication, after unwrapping saved fold IDs.
        return normalize(serialize_component(deserialize_component(normalize(value))))

    pipelines = [pipeline] if _is_single_pipeline(pipeline) else pipeline
    expected = []
    for dataset in datasets:
        if set(dataset) != {"dataset_id", "config"} or not isinstance(dataset["dataset_id"], str):
            raise ValueError("Lineage dataset requires its exact Studio ID and authorized config")
        spectro = _materialize_dataset(dataset["config"])
        for index, original in enumerate(pipelines):
            base = f"{run_name}_p{index}" if len(pipelines) > 1 or len(datasets) > 1 else run_name
            steps = deserialize_component(original)
            checkpoints = sequential_model_pipelines(steps)
            for model_index, selected in enumerate(checkpoints or [steps]):
                name = f"{base}_p{model_index}" if checkpoints is not None else base
                expected.append((spectro.content_hash(), dataset["dataset_id"], name, recipe(selected)))

    candidates_in_time = []
    for run_id, (_, run) in runs.items():
        created_at = run.get("created_at")
        if created_at is not None:
            recorded_time = timestamp(created_at)
        else:
            # Early native records have local row timestamps. The SDK-generated
            # run ID contains the exact UTC publication time in its defined format.
            generated = re.fullmatch(r"(\d{8}T\d{12})Z-[0-9a-f]{8}", run_id)
            if generated is None:
                continue
            recorded_time = datetime.strptime(generated[1], "%Y%m%dT%H%M%S%f").replace(tzinfo=UTC)
        if start <= recorded_time.replace(microsecond=0) <= end:
            candidates_in_time.append((run_id, run))
    if len(candidates_in_time) > 2048:
        raise ValueError("Lineage recovery candidate set exceeds its bound")

    matches: dict[str, str] = {}
    ambiguous: set[str] = set()
    for digest, dataset_id, name, expected_recipe in expected:
        candidates = [
            run_id for run_id, run in candidates_in_time
            if run["name"] == name and run["dataset"]["hash"] == digest
            and recipe(run["config"]["pipeline"]) == expected_recipe
        ]
        if len(candidates) == 1:
            run_id = candidates[0]
            if run_id in matches and matches[run_id] != dataset_id:
                ambiguous.add(run_id)
            matches[run_id] = dataset_id
    for run_id in ambiguous:
        matches.pop(run_id, None)
    return {"run_ids": list(matches), "dataset_run_ids": matches}


def reconcile_studio_job_lineage(workspace_path: str | Path, job_id: str, **recovery: Any) -> dict[str, Any]:
    """Persist only the exact identities returned by the bounded recovery reader."""
    try:
        project = _open_workspace(workspace_path)
    except FileNotFoundError:
        return _recover({}, **recovery)
    with project:
        runs = _published_runs(project)
        recovered = _recover(runs, **recovery)
        if not recovered["run_ids"]:
            return recovered
        mapping: dict[str, str] = {}
        for run_id, dataset_id in recovered["dataset_run_ids"].items():
            digest = runs[run_id][1]["dataset"]["hash"]
            if digest in mapping and mapping[digest] != dataset_id:
                raise ValueError("Recovered content hash has ambiguous Studio dataset identities")
            mapping[digest] = dataset_id
        provenance = validate_studio_provenance({"job_id": job_id, "dataset_ids_by_hash": mapping}, job_id)
        recovered["dataset_run_ids"] = _associate(project, runs, recovered["run_ids"], provenance)
    return recovered
