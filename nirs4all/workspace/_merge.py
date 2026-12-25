"""Copy the runs of several workspaces into one, with one row for each repeated model specification."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from nirs4all.data.predictions import MergeReport

from ._project import PROFILE
from .store import WorkspaceStore

_ROW_KEYS = ("dataset_name", "model_name", "model_class", "fold_id", "partition", "preprocessings", "branch_id", "metric", "refit_context")


def _rows(store: WorkspaceStore) -> list[dict[str, Any]]:
    """List the predictions, each with its model specification. IDs differ between workspaces."""
    specifications = {}
    for entry, run, chain in store._chains():
        pipeline = store._pipeline(entry, run, chain)
        specifications[entry["run_id"], chain["chain_id"]] = [
            pipeline["expanded_config"] or [], pipeline["generator_choices"], chain.get("model_step_idx"), chain.get("branch_path"),
        ]
    rows = [row for row in store.query_predictions().to_dicts() if row["chain_id"] is not None]
    for row in rows:
        specification = [*specifications[row["native_run_id"], row["chain_id"]], json.loads(row["best_params"] or "{}")]
        row["specification"] = (*(row[key] for key in _ROW_KEYS), json.dumps(specification, sort_keys=True))
    return rows


def _is_kept(row: dict[str, Any], conflicts: list[dict[str, Any]], on_conflict: str) -> bool:
    """Say if a row that is already in the target stays in the place of the incoming ``row``."""
    from nirs4all.core.metrics import ranking_ascending

    if on_conflict != "keep_best":
        return on_conflict == "keep_existing"
    score = row["val_score"]
    if score is None or np.isnan(score):
        return True
    ascending = ranking_ascending(row["metric"] or "rmse")
    others = [other["val_score"] for other in conflicts if other["val_score"] is not None and not np.isnan(other["val_score"])]
    return any(other <= score if ascending else other >= score for other in others)


def _points(record: dict[str, Any]) -> dict[str, Any]:
    """Return the points of a stored prediction as Core takes them. Core reads the profile back only in its catalog."""
    fields = {key: record[key] for key in ("prediction", "target_domain") if record.get(key) is not None}
    if "vocabulary" in record["prediction"]:
        fields["profile"] = "dag-ml.standalone-classification-prediction.v1"
    return fields


def _copy_run(source: WorkspaceStore, target: WorkspaceStore, run_id: str) -> None:
    """Import one run with its scores, predictions, final model and retained inputs."""
    from nirs4all_core import native_workspace

    entry, run = source._run_records()[run_id]
    record = source._project.record(PROFILE, run_id)
    assert record is not None
    payload = json.loads(record["payload_json"])
    # An incomplete run is marked below. Its other models may not be copied.
    payload.pop("recipe_part", None)
    fields: dict[str, Any] = {}
    for chain in payload["chains"]:
        for row in chain["predictions"]:
            if row["native_partition"] == "prediction":
                fields["unscored_prediction"] = {
                    "prediction_id": row["prediction_id"], "producer_node": chain["producer_node"], "producer_port": chain["producer_port"],
                    **_points(source._project.read_prediction(row["prediction_id"])),
                }
    if payload.get("parent_run_id"):
        # The group stays in its own workspace. The copy keeps the project label of the group.
        payload.update(project=source.get_run(run_id)["project_id"], parent_run_id=None)  # type: ignore[index]
    with TemporaryDirectory(prefix="n4a-merge-") as directory:
        root = Path(directory)
        experiment = root / "experiment"
        native_workspace(source.workspace_path, "export_run", read_only=True, run_id=run_id, destination=str(experiment),
                         experiment_sha256=entry["sha256"], **source.snapshot())
        references = []
        for reference in record["references"]:
            if reference["kind"] == "dataset":
                path = root / "inputs.json"
                native_workspace(source.workspace_path, "export_dataset", read_only=True, dataset_id=reference["dataset_id"],
                                 destination=str(path), **source.snapshot())
                reference = {**reference, "artifact": str(path)}
            if reference["kind"] != "record":
                references.append(reference)
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        fields["companion"] = {
            "profile": PROFILE, "record_id": run_id, "payload_json": text, "references": references,
            "fingerprint": hashlib.sha256(text.encode()).hexdigest(),
        }
        if (experiment / "host_state").exists():
            target._publish("import_host_experiment", workspace_id=target._workspace_id, artifact=str(experiment), **fields)
        else:
            target._publish("import_experiment", artifact=str(experiment), **fields)
    if run.get("status") == "incomplete":
        target.mark_incomplete([run_id], run["error"])


def _copy_standalone(source: WorkspaceStore, target: WorkspaceStore, report: MergeReport, on_conflict: str, datasets: Sequence[str] | None) -> set[str]:
    """Copy the predictions that were saved without a run. Only the same record is in conflict with one."""
    from nirs4all_core import native_workspace

    from nirs4all.api._native_prediction import standalone_records

    receipt = native_workspace(target.workspace_path, "read_predictions", read_only=True, **target.snapshot())
    stored = {record["prediction_id"] for record in receipt["result"]}
    removed = target._removed_predictions()
    names = set()
    for record in standalone_records(source):
        name = record["annotation"]["payload"].get("dataset_name", "") if record["annotation"] else ""
        if datasets and name not in datasets:
            continue
        names.add(name)
        prediction_id = record["prediction_id"]
        if prediction_id in stored - removed:
            report.conflicts_resolved += 1
            report.predictions_merged += on_conflict == "overwrite"
            continue
        if prediction_id in removed:
            target._list_predictions([prediction_id], listed=True)
        else:
            fields = {**_points(record), **{key: record[key] for key in ("annotation", "input_dataset") if record.get(key) is not None}}
            if record["prediction"].get("calibration"):
                fields["bounds"] = record["intervals"]
            model = record.get("source_run")
            if model and target._run_records().get(model["run_id"], ({},))[0].get("sha256") == model["sha256"]:
                fields["source_run"] = model  # Core refuses the reference without the model run.
            target._publish("append_prediction", prediction_id=prediction_id, **fields)
        report.predictions_merged += 1
    return names


def _merge_source(source: WorkspaceStore, target: WorkspaceStore, report: MergeReport, on_conflict: str, datasets: Sequence[str] | None) -> set[str]:
    rows = [row for row in _rows(source) if not datasets or row["dataset_name"] in datasets]
    removed = {receipt["run_id"] for receipt in target._project.index.get("removed_runs", [])}
    for run_id in sorted({row["native_run_id"] for row in rows} & removed):
        report.errors.append(f"Run {run_id} of {source.workspace_path} was removed from the target. Its ID cannot be used again.")
    rows = [row for row in rows if row["native_run_id"] not in removed]
    # Only the rows of earlier sources conflict. A source can hold the same specification twice.
    existing: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    listed = set()
    for row in _rows(target):
        existing.setdefault(row["specification"], []).append(row)
        listed.add(row["prediction_id"])
    present = set(target._run_records())
    shown: set[str] = set()
    hidden: set[str] = set()
    for row in rows:
        conflicts = existing.get(row["specification"], [])
        if conflicts:
            report.conflicts_resolved += 1
            if _is_kept(row, conflicts, on_conflict):
                hidden.add(row["prediction_id"])
                continue
            hidden.update(other["prediction_id"] for other in existing.pop(row["specification"]))
        shown.add(row["prediction_id"])
        report.predictions_merged += 1
    hidden -= shown
    copied = {row["native_run_id"] for row in rows if row["prediction_id"] in shown} - present
    for run_id in sorted(copied):
        _copy_run(source, target, run_id)
    skipped = {row["prediction_id"] for row in rows if row["native_run_id"] in copied} - shown
    replaced = hidden & listed - {row["prediction_id"] for row in rows}
    if skipped | replaced:
        target._list_predictions(sorted(skipped | replaced), listed=False)
    restored = {row["prediction_id"] for row in rows if row["native_run_id"] in present} & shown - listed
    if restored:
        target._list_predictions(sorted(restored), listed=True)
    return {row["dataset_name"] for row in rows} | _copy_standalone(source, target, report, on_conflict, datasets)


def merge_stores(
    sources: Sequence[str | Path], target: str | Path, *, on_conflict: str = "keep_best", datasets: Sequence[str] | None = None,
) -> MergeReport:
    """Merge workspaces. :meth:`Predictions.merge_stores` describes the arguments."""
    if on_conflict not in {"keep_best", "keep_existing", "overwrite"}:
        raise ValueError(f"Unknown conflict strategy: {on_conflict}")
    report = MergeReport(total_sources=len(sources))
    merged: set[str] = set()
    with WorkspaceStore(target) as destination:
        for path in sources:
            try:
                source = WorkspaceStore.open_readonly(path)
            except Exception as exc:
                report.errors.append(f"Failed to open {path}: {exc}")
                continue
            with source:
                merged |= _merge_source(source, destination, report, on_conflict, datasets)
    report.datasets_merged = sorted(merged)
    return report
