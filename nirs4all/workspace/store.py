"""Read Python run metadata and DAG evidence at one Core catalog revision."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from functools import wraps
from inspect import isfunction, isgeneratorfunction
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import numpy as np
import polars as pl
import yaml

from nirs4all.core.task_type import matches_task_type

from ._fields import canonical_optional_id
from ._project import (
    PROFILE,
    ensure_project,
    group_is_open,
    open_snapshot,
    publish_at_current_revision,
    require_project,
    retry_on_conflict,
    run_timestamp,
    snapshot_pin,
)
from ._project import RUN_END as _END
from ._results import ResultKind, list_result_rows, read_result
from ._retired import STORE, missing_attribute
from ._tables import PREDICTION_COLUMNS, RELATION_COLUMNS

if TYPE_CHECKING:
    from nirs4all.data.predictions import Predictions

_Filter = str | list[str] | None
_Key = tuple[str, str, str | None]
_Blocks = dict[tuple[_Key, str, str], dict[str, Any]]
_GROUP = "nirs4all.python.run-group.v1"
_RETIRED = "nirs4all.python.run-retired.v1"
_INCOMPLETE = "nirs4all.python.run-incomplete.v1"
_PREDICTION_LIST = "nirs4all.python.prediction-list.v1"
_SCORE_COLUMNS = ("cv_val_score", "cv_test_score", "cv_train_score", "final_test_score", "final_train_score", "selection_val_score")
_SCORE_ALIASES = {f"{part}_{role}_score": f"cv_{role}_score" for part in ("avg", "min", "max") for role in ("val", "test", "train")}
_SCORE_SCOPES = ("cv", "final", "all")
_KEPT_ROWS = 100_000


def _record(profile: str, key: str, payload: dict[str, Any], references: list[dict[str, Any]]) -> dict[str, Any]:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {
        "profile": profile, "record_id": key, "payload_json": text, "references": references,
        "fingerprint": hashlib.sha256(text.encode()).hexdigest(),
    }


def _parents(catalog: dict[str, Any]) -> dict[str, str]:
    return {
        row["record_id"]: ref["record_id"]
        for row in catalog["records"] if row["profile"] == PROFILE
        for ref in row.get("references", []) if ref["kind"] == "record" and ref["profile"] == _GROUP
    }


def _output(value: dict[str, Any]) -> _Key:
    return value["variant_id"], value["producer_node"], value["producer_port"]


def _json(value: Any) -> str | None:
    return json.dumps(value, separators=(",", ":"), allow_nan=False) if value is not None else None


def _matches(value: Any, requested: Any) -> bool:
    """Compare with one value or a list of values. A text with ``%`` is a pattern, as in SQL ``LIKE``."""
    if isinstance(requested, (list, tuple)):
        return value in requested
    if isinstance(requested, str) and "%" in requested:
        pattern = re.escape(requested).replace("%", ".*").replace("_", ".")
        return value is not None and re.fullmatch(pattern, str(value), re.IGNORECASE | re.DOTALL) is not None
    return requested is None or value == requested


def _only(value: Any) -> list[Any]:
    """Filter on one exact ID, where ``%`` is a character and ``None`` matches nothing."""
    return [] if value is None else [value]


def _with_aggregates(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """List the ``_agg`` row of each measurement after it, as a prediction with its own ID."""
    rows = []
    for item in items:
        rows.append(item)
        if "aggregate_view" in item:
            view = item["aggregate_view"]
            rows.append({**item, "prediction_id": view["id"], "created_at": view["created_at"], "fold_id": f"{item['fold_id']}_agg",
                         "aggregate_of": item})
    return rows


def _utc(moment: str | datetime) -> datetime:
    """Give a stored time in UTC without a zone, as SDK 1.10.0: Excel and a comparison with a plain ``datetime`` refuse a zone."""
    moment = datetime.fromisoformat(moment) if isinstance(moment, str) else moment
    return moment if moment.tzinfo is None else moment.astimezone(UTC).replace(tzinfo=None)


def _frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, infer_schema_length=None)


def _prediction_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return _frame([{**row, "created_at": _utc(row["created_at"]) if row["created_at"] else None} for row in rows])


def _aggregate_fields(row: dict[str, Any], view: dict[str, Any]) -> dict[str, Any]:
    """Return the fields of an ``_agg`` row that differ from those of its measurement."""
    role = row["partition"]
    return {"prediction_id": view["id"], "created_at": view["created_at"], "fold_id": f"{row['fold_id']}_agg", "n_samples": view["n_samples"],
            "scores": _json(view["scores"]), f"{role}_score": view["scores"][role].get(row["metric"])}


def _aggregate_record(row: dict[str, Any], view: dict[str, Any], dataset: dict[str, Any], *, load_arrays: bool) -> dict[str, Any]:
    """Turn the record of a measurement into its ``_agg`` record, with one point for each sample of the aggregate column."""
    from nirs4all.data.predictions import Predictions
    from nirs4all.pipeline.dagml.run_paths import _add_explicit_aggregate_twin

    scores, best_params = json.loads(row["scores"]), json.loads(row["best_params"]) if row["best_params"] else row["best_params"]
    twin = Predictions()
    source = {**row, "id": row["prediction_id"], "scores": scores, "best_params": best_params, "metadata": row.get("sample_metadata") or {}}
    _add_explicit_aggregate_twin(twin, source, dataset["aggregate"], dataset["aggregate_method"] or "mean", dataset["aggregate_exclude_outliers"])
    derived = twin._buffer[-1]
    record = {**row, **_aggregate_fields(row, view), "scores": view["scores"], "best_params": best_params, "result_metadata": derived["result_metadata"]}
    if load_arrays:
        record.update({name: derived[name] if np.size(derived[name]) else None for name in ("y_true", "y_pred", "y_proba")})
        record.update(sample_indices=None, sample_metadata={}, sample_ids=None, weights=None)
    return record


def _slice(rows: list[dict[str, Any]], limit: int | None, offset: int) -> list[dict[str, Any]]:
    """Take one page. A negative limit gives every row, as in SQL."""
    if offset < 0:
        raise ValueError("Page offset must be non-negative")
    return rows[offset:None if limit is None or limit < 0 else offset + limit]


def _page(rows: list[dict[str, Any]], limit: int | None, offset: int) -> list[dict[str, Any]]:
    rows.sort(key=lambda r: (r["created_at"] is not None, r["created_at"]), reverse=True)
    return _slice(rows, limit, offset)


def _require_run_id(run_id: Any) -> None:
    if canonical_optional_id(run_id, "run_id") is None:
        raise ValueError("run_id must be a canonical non-empty string")


def _json_native(value: Any) -> Any:
    """Write dates as ISO text and non-finite numbers as null."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_native(item) for key, item in value.items()}
    return [_json_native(item) for item in value] if isinstance(value, (list, tuple)) else value


def _output_file(path: str | Path, suffix: str) -> Path:
    path = Path(path)
    path = path if path.suffix else path.with_suffix(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _one_thread_at_a_time(cls: type) -> type:
    """Give each public method the lock of its handle. A write replaces the reader that another thread may be using."""
    def locked(method: Any) -> Any:
        @wraps(method)
        def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return method(self, *args, **kwargs)
        return call

    for name, method in list(vars(cls).items()):
        if isfunction(method) and not isgeneratorfunction(method) and not name.startswith("_"):
            setattr(cls, name, locked(method))
    return cls


@_one_thread_at_a_time
class WorkspaceStore:
    """Inspect linked SDK runs without opening fitted objects or executing controllers."""

    def __init__(self, workspace_path: str | Path, *, read_only: bool = False, create: bool = True) -> None:
        """Open a pinned handle. Read-only and create=False require an existing project."""
        self.workspace_path = Path(workspace_path)
        self._lock = RLock()
        self._read_only = read_only
        identity = (require_project if read_only or not create else ensure_project)(self.workspace_path)
        self._workspace_id = identity["workspace_id"]
        self._project = open_snapshot(self.workspace_path)
        if self._project.workspace_id != self._workspace_id:
            raise RuntimeError("The workspace identity changed while opening the project")
        self._history: dict[str, tuple[dict[str, Any], dict[str, Any]]] | None = None
        self._scores: dict[str, dict[_Key, dict[str, Any]]] = {}
        self._listed: dict[str, _Blocks] = {}
        self._last_blocks: tuple[str, _Blocks] | None = None

    @classmethod
    def open_readonly(cls, workspace_path: str | Path) -> WorkspaceStore:
        """Read the current revision. Later commits stay invisible: reopen to see them."""
        return cls(workspace_path, read_only=True)

    def __enter__(self) -> WorkspaceStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    if not TYPE_CHECKING:  # A type checker reports these names as unknown.
        def __getattr__(self, name: str) -> Any:
            raise missing_attribute(self, name, STORE)

    def check_identity(self, workspace_id: str | None, revision: int | None) -> None:
        """Check optional caller pins against this handle before exposing any records."""
        if workspace_id is not None and workspace_id != self._workspace_id:
            raise RuntimeError("workspace_identity_mismatch")
        if revision is not None and revision != self._project.revision:
            raise RuntimeError("revision_conflict")

    def snapshot(self) -> dict[str, Any]:
        """Return the Core read fields for the revision of this handle."""
        return snapshot_pin(self._workspace_id, self._project.revision)

    def close(self) -> None:
        """Release the pinned reader and its descriptive score cache."""
        self._project.close()
        self._history = None
        self._scores.clear()
        self._listed.clear()
        self._last_blocks = None

    def _require_writable(self) -> None:
        if self._project.closed or self._read_only:
            raise RuntimeError("This workspace handle is closed or read-only")

    def _reopen(self) -> None:
        """Move this handle to the last committed revision."""
        self.close()
        self._project = open_snapshot(self.workspace_path)
        if self._project.workspace_id != self._workspace_id:
            self.close()
            raise RuntimeError("workspace_identity_mismatch: the project was replaced while it was open")

    def _publish(self, operation: str, **fields: Any) -> None:
        """Write what was derived from this revision. A commit by another writer refuses it."""
        from nirs4all_core import native_workspace

        self._require_writable()
        native_workspace(
            self.workspace_path, operation, **fields,
            expected_workspace_id=self._workspace_id, expected_revision=self._project.revision,
        )
        self._reopen()

    def begin_run(
        self, name: str, config: dict[str, Any], datasets: list[dict[str, Any]], *, created_at: datetime | None = None,
    ) -> str:
        """Create a group whose completion is controlled by its caller, independently of child fits.

        ``created_at`` is the start of the first child, if it was trained before the group was created.
        """
        self._require_writable()
        key = str(uuid4())
        publish_at_current_revision(self.workspace_path, "append_record", expected_workspace_id=self._workspace_id, **_record(_GROUP, key, {
            "run_id": key, "name": name, "config": config, "datasets": datasets, "status": "running",
            "created_at": (created_at or datetime.now(UTC)).isoformat(), "completed_at": None, "summary": None, "error": None,
        }, []))
        self._reopen()
        return key

    def running_group(self, run_id: str, *, expected: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return the immutable start reference of an open parent group."""
        if expected is not None:
            self.check_identity(expected["workspace_id"], None)
        entry = next((r for r in self._project.index.get("records", [])
                      if r["profile"] == _GROUP and r["record_id"] == run_id), None)
        if not entry or self._project.record(_END, run_id) is not None:
            raise ValueError("store_run_id must identify an existing running run in the supplied workspace")
        return {"kind": "record", "profile": _GROUP, "record_id": run_id, "sha256": entry["sha256"]}

    def _finish(self, run_id: str, status: str, summary: dict[str, Any] | None, error: str | None) -> None:
        self._require_writable()
        self._reopen()
        parent = self.running_group(run_id)
        publish_at_current_revision(
            self.workspace_path, "append_record", expected_workspace_id=self._workspace_id,
            check=group_is_open(self.workspace_path, self._workspace_id, run_id), **_record(_END, run_id, {
                "status": status, "completed_at": datetime.now(UTC).isoformat(), "summary": summary, "error": error,
            }, [parent]))
        self._reopen()

    def complete_run(self, run_id: str, summary: dict[str, Any]) -> None:
        """Finish a group once, without rewriting the scientific records."""
        self._finish(run_id, "completed", summary, None)

    def fail_run(self, run_id: str, error: str) -> None:
        """Record external group failure. Previously published child evidence remains inspectable."""
        self._finish(run_id, "failed", None, error)

    def mark_incomplete(self, run_ids: list[str], error: str) -> None:
        """Record that a later model of the same pipeline failed. These runs stay readable with status ``incomplete``."""
        self._require_writable()
        self._reopen()
        runs = self._runs()
        refs = [{"kind": "run", "run_id": run_id, "sha256": runs[run_id][0]["sha256"]} for run_id in run_ids if run_id in runs]
        if refs:
            publish_at_current_revision(self.workspace_path, "append_record", expected_workspace_id=self._workspace_id,
                                        **_record(_INCOMPLETE, str(uuid4()), {"error": error}, refs))
            self._reopen()

    def _list_predictions(self, prediction_ids: list[str], *, listed: bool) -> None:
        """Take stored predictions out of every list, or put them back. The immutable run keeps its bytes."""
        wanted = set(prediction_ids)
        refs = [{"kind": "run", "run_id": run_id, "sha256": entry["sha256"]} for run_id, (entry, run) in self._run_records().items()
                if any(row["prediction_id"] in wanted for chain in run["chains"] for row in chain["predictions"])]
        self._publish("append_record", **_record(_PREDICTION_LIST, str(uuid4()), {"prediction_ids": sorted(wanted), "listed": listed}, refs))

    def _dataset_prediction_ids(self, dataset_name: str | None = None) -> list[str]:
        """List the predictions of one or every dataset: those of its runs, and those saved without a run."""
        from nirs4all.api._native_prediction import standalone_records

        rows = [row["prediction_id"] for _, run, chain in self._chains() if dataset_name in (None, run["dataset"]["name"])
                for row in chain["predictions"]]
        return rows + [record["prediction_id"] for record in standalone_records(self, dataset_name)]

    def delete_dataset_predictions(self, dataset_name: str) -> int:
        """Remove all predictions of a dataset from the workspace and return their number.

        The runs stay in the history without predictions. Core keeps the bytes
        of a published run, so the files do not become smaller.
        """
        return self._delete_predictions(lambda: self._dataset_prediction_ids(dataset_name))

    def delete_prediction(self, prediction_id: str) -> bool:
        """Remove one prediction from the workspace. Return ``False`` if it does not exist.

        The chain keeps its scores, because they describe the trained models and
        not the listed rows. Core keeps the bytes of the run.
        """
        return self._delete_predictions(lambda: [prediction_id]) == 1

    def _delete_predictions(self, find: Callable[[], list[str]]) -> int:
        """Remove the predictions that ``find`` lists, in one revision, and return their number."""
        if self._read_only:
            raise PermissionError("Removing predictions requires a writable workspace")

        def remove() -> int:
            known = set(self._dataset_prediction_ids()).intersection(find())
            if known:
                self._list_predictions(sorted(known), listed=False)
            return len(known)

        return self._at_current_revision(remove)

    def _at_current_revision(self, remove: Callable[[], int]) -> int:
        """Run a removal on the last commit, and again if another writer commits before it."""
        def attempt() -> int:
            self._reopen()
            return remove()

        self._require_writable()
        return retry_on_conflict(attempt)

    def _has_removals(self) -> bool:
        catalog = self._project.index
        return bool(catalog.get("removed_runs")) or any(row["profile"] in (_RETIRED, _PREDICTION_LIST) for row in catalog.get("records", []))

    def _owner_ids(self) -> dict[str, set[str]]:
        """List the runs, pipelines, chains and predictions that a stored result can name."""
        chains = [chain for _, _, chain in self._chains()]
        return {
            "run_id": {*self._runs(), *self._groups()},
            "pipeline_id": {chain["pipeline_id"] for chain in chains},
            "chain_id": {chain["chain_id"] for chain in chains},
            "prediction_id": {*self._dataset_prediction_ids(),
                              *(row["aggregate_view"]["id"] for chain in chains for row in chain["predictions"] if "aggregate_view" in row)},
        }

    def delete_run(self, run_id: str, delete_artifacts: bool = True) -> int:
        """Remove a standalone run, or a closed group with all its runs, in one revision.

        Return the number of removed rows: the run and its pipelines, chains
        and predictions, or 0 for an unknown run. Historical records and
        digests remain readable. Individual group members cannot be detached.
        Core keeps the files of a removed run for readers that are still open,
        with either value of ``delete_artifacts``.
        """
        if self._read_only:
            raise PermissionError("Removing a run requires a writable workspace")
        return self._at_current_revision(lambda: self._remove_run(run_id))

    def _remove_run(self, run_id: str) -> int:
        catalog = self._project.index
        parents = _parents(catalog)
        runs = self._runs()
        if run_id in runs:
            if run_id in parents or runs[run_id][1].get("parent_run_id"):
                raise ValueError("Remove the parent run group instead of an individual member")
            rows = self._row_count(run_id)
            self._publish("remove_run", workspace_id=self._workspace_id, run_id=run_id)
            return rows
        if run_id not in self._groups():
            return 0
        headers = {
            entry["profile"]: entry["sha256"] for entry in catalog["records"]
            if entry["record_id"] == run_id and entry["profile"] in (_GROUP, _END)
        }
        if _END not in headers:
            raise ValueError("Cannot remove a running group. Close it first with complete_run or fail_run.")
        refs = [{"kind": "record", "profile": profile, "record_id": run_id, "sha256": headers[profile]} for profile in (_GROUP, _END)]
        members = {child for child, (_, run) in runs.items() if run.get("parent_run_id") == run_id}
        if members != {child for child, parent in parents.items() if parent == run_id and child in runs}:
            raise ValueError("Run group membership disagrees with the published parent references")
        refs.extend({"kind": "run", "run_id": child, "sha256": runs[child][0]["sha256"]} for child in sorted(members))
        rows = self._row_count(run_id)
        self._publish("retire_referenced_runs", **_record(_RETIRED, run_id, {"run_id": run_id}, refs))
        return rows

    def _row_count(self, run_id: str) -> int:
        """Count a run and its pipelines, chains and predictions."""
        chains = [chain for _, _, chain in self._chains(run_id=_only(run_id))]
        return 1 + len({chain["pipeline_id"] for chain in chains}) + len(chains) + sum(len(chain["predictions"]) for chain in chains)

    def _groups(self) -> dict[str, dict[str, Any]]:
        catalog = self._project.index
        if not any(row["profile"] == _GROUP for row in catalog.get("records", [])):
            return {}
        groups = {r["record_id"]: json.loads(r["payload_json"]) for r in self._project.records(_GROUP)}
        for end in self._project.records(_END):
            groups[end["record_id"]].update(json.loads(end["payload_json"]))
        if any(row["profile"] == _RETIRED for row in catalog["records"]):
            for marker in self._project.records(_RETIRED):
                del groups[marker["record_id"]]
        if catalog.get("removed_runs"):
            parents = _parents(catalog)
            for receipt in catalog["removed_runs"]:
                parent = parents.get(receipt["run_id"])
                if parent in groups:
                    groups[parent].update(status="incomplete", summary=None, error="A published group member was removed")
        for group in groups.values():
            group["project_id"] = group["config"].get("project_id")
            group["created_at"] = _utc(group["created_at"])
            if group["completed_at"] is not None:
                group["completed_at"] = _utc(group["completed_at"])
        return groups

    def _runs(self) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
        """Read the active runs without the predictions that were removed from the lists."""
        if self._history is not None:
            return self._history
        history = self._run_records()
        removed = self._removed_predictions()
        if removed:
            for _, run in history.values():
                for chain in run["chains"]:
                    chain["predictions"] = [row for row in chain["predictions"] if row["prediction_id"] not in removed]
                run["chains"] = [chain for chain in run["chains"] if chain["predictions"]]
        self._history = history
        return history

    def _removed_predictions(self) -> set[str]:
        """Return the IDs that were taken out of every list. Core still holds their records."""
        listed: dict[str, bool] = {}
        if any(record["profile"] == _PREDICTION_LIST for record in self._project.index.get("records", [])):
            for record in self._project.records(_PREDICTION_LIST):  # Newest first.
                change = json.loads(record["payload_json"])
                for prediction_id in change["prediction_ids"]:
                    listed.setdefault(prediction_id, change["listed"])
        return {prediction_id for prediction_id, visible in listed.items() if not visible}

    def _run_records(self) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
        catalog = self._project.index
        # Core named these runs in a warning when it opened the project.
        unread = {item["id"] for item in catalog.get("unsupported", [])}
        active = {(item["run_id"], item["sha256"]): item
                  for item in [*catalog["runs"], *catalog.get("experiment_variants", [])] if item["run_id"] not in unread}
        history, removed = {}, []
        for record in self._project.records(PROFILE):
            run_id = record["record_id"]
            ref, = (r for r in record["references"] if r["kind"] == "run" and r["run_id"] == run_id)
            entry = active.get((run_id, ref["sha256"]))
            if entry is None:
                # Core retains the link as a historical receipt on removal.
                removed.append(record)
                continue
            run = json.loads(record["payload_json"])
            for chain in run["chains"]:
                chain["predictions"] = _with_aggregates(chain["predictions"])
            history[run_id] = (entry, run)
        # The models of one recipe are stored one after the other. A killed process leaves no other sign than a missing last model.
        parts = [(run, run["recipe_part"]) for _, run in history.values() if "recipe_part" in run]
        finished = {part["recipe"] for _, part in parts if part["last"]}
        if any(part["recipe"] not in finished for _, part in parts):
            finished |= {part["recipe"] for record in removed if (part := json.loads(record["payload_json"]).get("recipe_part")) and part["last"]}
        for run, part in parts:
            if part["recipe"] not in finished:
                run.update(status="incomplete", error="The last model of the same pipeline is not stored: the run was stopped, or it still runs")
        if any(record["profile"] == _INCOMPLETE for record in catalog.get("records", [])):
            for record in self._project.records(_INCOMPLETE):
                error = json.loads(record["payload_json"])["error"]
                for ref in record["references"]:
                    if ref["run_id"] in history:
                        history[ref["run_id"]][1].update(status="incomplete", error=error)
        profile = "nirs4all.python.studio-lineage.v1"
        if any(record["profile"] == profile for record in catalog.get("records", [])):
            from nirs4all.api.studio_lineage import attach_studio_association, studio_run_associations

            associations = studio_run_associations(self._project.records(profile))
            for run_id, (entry, run) in history.items():
                attach_studio_association(run_id, entry, run, associations)
        return history

    @staticmethod
    def _run(entry: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
        rows = [item for chain in run["chains"] for item in chain["predictions"]]
        started = run_timestamp(entry["run_id"], run.get("created_at"))
        summary = {
            "execution_engine": run["config"]["engine"], "num_predictions": len(rows),
            "native_score_set_available": True, **run["provenance"],
            "evaluation": {run["dataset"]["name"]: run["provenance"]["evaluation"]} if "evaluation" in run["provenance"] else {},
        }
        return {
            "run_id": entry["run_id"], "name": run["name"], "project_id": run.get("project"),
            "parent_run_id": run.get("parent_run_id"), "status": run.get("status", "completed"), "error": run.get("error"),
            "config": {**run["config"], "has_refit": any(row["fold_id"] == "final" for row in rows)},
            "datasets": [run["dataset"]], "summary": summary,
            "created_at": _utc(started) if started is not None else None,
            # A prediction timestamp cannot establish when its run completed.
            "completed_at": _utc(run["completed_at"]) if run.get("completed_at") else None,
        }

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Return the authored recipe and dataset context without opening the model."""
        pair = self._runs().get(run_id)
        if pair is None:
            return self._groups().get(run_id)
        run = self._run(*pair)
        if run["project_id"] is None and run["parent_run_id"]:
            run["project_id"] = self._groups()[run["parent_run_id"]]["project_id"]
        return deepcopy(run)

    def run_detail(self, run_id: str) -> dict[str, Any] | None:
        """Return one run with its pipelines, in the order of the stored recipe."""
        detail = self.get_run(run_id)
        if detail is None:
            return None
        pipelines = [self._pipeline(entry, run, chain) for entry, run, chain in self._chains(run_id=run_id)]
        return deepcopy({**detail, "pipelines": pipelines, "log_summary": detail.get("log_summary", [])})

    def run_runtime(self, run_id: str) -> dict[str, Any] | None:
        """Describe the engine and retained runtime requirements without loading them."""
        if run_id not in self._runs() and run_id not in self._groups():
            return None
        fields = ("engine", "engine_requested", "engine_diagnostics", "fallback_policy", "runtime_manifest", "native_result_refs")
        # A group owns the lifecycle. Each child owns its own executable state.
        rows = [{
            "pipeline_id": chain["pipeline_id"],
            "engine": run["config"]["engine"], "engine_requested": run["config"].get("engine_requested"),
            "engine_diagnostics": run["provenance"].get("engine_diagnostics"), "fallback_policy": None,
            "runtime_manifest": {"requirements": entry.get("requirements", []), "controllers": entry.get("controllers", {})},
            "native_result_refs": [{"run_id": entry["run_id"], "sha256": entry["sha256"]}],
        } for entry, run, chain in self._chains(run_id=run_id)]
        return deepcopy({
            "pipeline_runtime": rows,
            "runtime_column_provenance": {field: "core" if any(row[field] is not None for row in rows) else "absent" for field in fields},
        })

    def list_runs(
        self, status: str | None = None, dataset: str | None = None, project_id: str | None = None,
        limit: int | None = 100, offset: int = 0,
    ) -> pl.DataFrame:
        """List published SDK runs in reverse chronological order. The filters are exact values, not patterns.

        The columns are always the same, also without any run: the texts ``run_id``, ``name``, ``config``, ``datasets``,
        ``status``, ``summary``, ``error`` and ``project_id``, and the UTC times ``created_at`` and ``completed_at``.
        ``config``, ``datasets`` and ``summary`` are JSON.
        """
        from nirs4all.workspace import _tables

        rows = []
        for group in self._groups().values():
            if (status not in (None, group["status"]) or project_id not in (None, group.get("project_id"))
                    or (dataset is not None and not any(d.get("name") == dataset for d in group["datasets"]))):
                continue
            rows.append({**group, **{key: _json(group[key]) for key in ("config", "datasets", "summary")}})
        for entry, run in self._runs().values():
            if run.get("parent_run_id"):
                continue
            if dataset not in (None, run["dataset"]["name"]) or project_id not in (None, run.get("project")):
                continue
            row = self._run(entry, run)
            if status in (None, row["status"]):
                rows.append({**row, **{key: _json(row[key]) for key in ("config", "datasets", "summary")}})
        time = pl.Datetime("us")
        schema = {name: time if name in _tables._TIMES else pl.String for name in _tables._COLUMNS["runs"]}
        return pl.DataFrame(_page(rows, limit, offset), schema=schema)

    def list_projects(self) -> pl.DataFrame:
        """List the project labels of the runs, newest first. The label is also the project ID."""
        rows: dict[str, dict[str, Any]] = {}
        for run in self.list_runs(limit=None).iter_rows(named=True):
            name = run["project_id"]
            if name is None:
                continue
            started, ended = run["created_at"], run["completed_at"] or run["created_at"]
            row = rows.setdefault(name, {"project_id": name, "name": name, "description": "", "color": "#14b8a6",
                                         "created_at": started, "updated_at": ended})
            if started is not None:
                row.update(created_at=min(row["created_at"] or started, started), updated_at=max(row["updated_at"] or ended, ended))
        return _frame(_page(list(rows.values()), None, 0))

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        """Return one project of :meth:`list_projects`, or ``None``."""
        return next((row for row in self.list_projects().to_dicts() if row["project_id"] == project_id), None)

    def get_project_by_name(self, name: str) -> dict[str, Any] | None:
        """Return the project with this name, or ``None``."""
        return self.get_project(name)

    def _log_summary(self, run_id: str) -> list[dict[str, Any]]:
        rows = []
        for entry, run, chain in self._chains(run_id=_only(run_id)):
            pipeline = self._pipeline(entry, run, chain)
            logs = chain.get("logs", [])
            rows.append((pipeline["created_at"], pipeline["pipeline_id"], {
                "pipeline_id": pipeline["pipeline_id"], "pipeline_name": pipeline["name"], "pipeline_status": pipeline["status"],
                "log_count": len(logs), "total_duration_ms": sum(row.get("duration_ms") or 0 for row in logs if row.get("event") == "end"),
                **{f"{level}_count": sum(row.get("level") == level for row in logs) for level in ("warning", "error")},
            }))
        return [row for _, _, row in sorted(rows, key=lambda item: item[:2])]

    def get_run_log_summary(self, run_id: str) -> pl.DataFrame:
        """Count the recorded events of each pipeline of a run."""
        return _frame(self._log_summary(run_id))

    @staticmethod
    def get_studio_run_detail_v1(workspace_path: str | Path, run_id: str) -> dict[str, Any] | None:
        """Read one run with its pipelines and log counts as JSON-native values.

        Raises:
            FileNotFoundError: If the workspace does not exist.
            ValueError: If the run ID is empty or has surrounding spaces.
        """
        _require_run_id(run_id)
        with WorkspaceStore.open_readonly(workspace_path) as store:
            detail = store.run_detail(run_id)
            if detail is None:
                return None
            logs = store._log_summary(run_id)
            refit = any(row["fold_id"] == "final" for _, _, chain in store._chains(run_id=run_id) for row in chain["predictions"])
        detail["config"] = {"has_refit": refit, **{key: value for key, value in detail["config"].items() if value is not None}}
        detail["summary"] = detail["summary"] or {}
        counts = {row["pipeline_id"]: row for row in logs}
        for pipeline in detail["pipelines"]:
            pipeline.update(counts[pipeline["pipeline_id"]])
        return cast(dict[str, Any], _json_native({**detail, "log_summary": logs}))

    @staticmethod
    def get_studio_run_detail_runtime_v1(workspace_path: str | Path, run_id: str) -> dict[str, Any] | None:
        """Read the engine and runtime requirements of each pipeline of a run, with the origin of each field."""
        _require_run_id(run_id)
        with WorkspaceStore.open_readonly(workspace_path) as store:
            return cast("dict[str, Any] | None", _json_native(store.run_runtime(run_id)))

    def _chains(
        self, *, run_id: _Filter = None, pipeline_id: _Filter = None, chain_id: _Filter = None, dataset_name: _Filter = None,
    ) -> Iterator[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
        for key, (entry, run) in self._runs().items():
            if not (_matches(key, run_id) or _matches(run.get("parent_run_id"), run_id)) or not _matches(run["dataset"]["name"], dataset_name):
                continue
            for chain in run["chains"]:
                if _matches(chain["pipeline_id"], pipeline_id) and _matches(chain["chain_id"], chain_id):
                    yield entry, run, chain

    def _summary(self, entry: dict[str, Any], run: dict[str, Any], chain: dict[str, Any]) -> dict[str, Any]:
        run_id = entry["run_id"]
        if run_id not in self._scores:
            self._scores[run_id] = {_output(row): row for row in self._read("query_score_summaries", run_id)}
        owner = self._scores[run_id][_output(chain)]
        metric = owner["metric"]
        cv, final = owner["cv_scores"], owner["final_scores"]
        return {
            "run_id": run.get("parent_run_id") or run_id, "native_run_id": run_id,
            "output_role": run["provenance"].get("output_role"),
            "output_binding_id": chain.get("output_binding_id"),
            "branch_id": chain.get("branch_id"), "branch_name": chain.get("branch_name"),
            "pipeline_status": "completed", "dataset_name": run["dataset"]["name"],
            "dataset_hash": run["dataset"]["hash"],
            "validation_level": entry["validation_level"], "execution_engine": run["config"]["engine"],
            "metric": metric, "task_type": owner["task_type"], "cv_basis": owner["cv_basis"],
            "selection_val_score": owner["selection_val_score"], "selection_basis": owner["selection_basis"],
            "selection_level": owner.get("selection_level", "sample"),
            "validation_fingerprint": owner["validation_fingerprint"],
            "cv_fold_count": owner["cv_fold_count"], "cv_scores": _json(cv) if cv else None,
            "cv_summary_fold_id": "macro" if owner["cv_basis"] == "macro" else None,
            "final_scores": _json(final) if final else None,
            **{f"cv_{role}_score": cv.get(role, {}).get(metric) for role in ("train", "val", "test")},
            **{f"final_{role}_score": final.get(role, {}).get(metric) for role in ("train", "test")},
            **{key: chain.get(key) for key in ("chain_id", "pipeline_id", "model_name", "model_class", "model_step_idx",
                                               "preprocessings", "variant_id", "producer_node", "producer_port")},
            "best_params": _json(chain.get("best_params") or None), "branch_path": _json(chain.get("branch_path")),
            "source_index": None, **self._aggregated_scores(chain, metric), **self._relation_replay(run),
            "target_domain_context": chain.get("target_domain_context"),
        }

    @staticmethod
    def _aggregated_scores(chain: dict[str, Any], metric: str) -> dict[str, Any]:
        """Read the scores of the final model after the declared aggregation of repeated rows."""
        view = next((row["aggregate_view"]["scores"] for row in chain["predictions"]
                     if row["fold_id"] == "final" and row["partition"] == "test" and "aggregate_view" in row), None)
        scores = view or {}
        return {
            **{f"final_agg_{role}_score": scores.get(role, {}).get(metric) for role in ("test", "train")},
            "final_agg_scores": _json(view),
        }

    @staticmethod
    def _relation_replay(run: dict[str, Any]) -> dict[str, Any]:
        manifest = run["provenance"].get("relation_replay_manifest")
        fields = manifest or {}
        return {"relation_replay_manifest": _json(manifest), "relation_replay_version": fields.get("version"),
                "relation_replay_fingerprint": fields.get("fingerprint")}

    def query_chain_summaries(
        self, run_id: _Filter = None, pipeline_id: _Filter = None, chain_id: _Filter = None,
        dataset_name: _Filter = None, model_class: _Filter = None, metric: _Filter = None, task_type: str | None = None,
    ) -> pl.DataFrame:
        """Return one descriptive summary per output, without choosing a winner. An empty list is no filter."""
        run_id, pipeline_id, chain_id, dataset_name, model_class, metric = (
            None if isinstance(value, (list, tuple)) and not value else value
            for value in (run_id, pipeline_id, chain_id, dataset_name, model_class, metric)
        )
        rows = []
        for entry, run, chain in self._chains(run_id=run_id, pipeline_id=pipeline_id, chain_id=chain_id, dataset_name=dataset_name):
            if not _matches(chain["model_class"], model_class):
                continue
            summary = self._summary(entry, run, chain)
            if _matches(summary["metric"], metric) and (task_type is None or matches_task_type(summary["task_type"], task_type)):
                rows.append(summary)
        return _frame(rows)

    def count_chain_summaries(
        self, run_id: _Filter = None, pipeline_id: _Filter = None, chain_id: _Filter = None,
        dataset_name: _Filter = None, model_class: _Filter = None, metric: _Filter = None, task_type: str | None = None,
    ) -> int:
        """Count descriptive chain summaries matching the reader's filters."""
        return self.query_chain_summaries(run_id, pipeline_id, chain_id, dataset_name, model_class, metric, task_type).height

    def query_top_chains(
        self, metric: str | None = None, n: int = 10, offset: int = 0, score_column: str = "cv_val_score",
        ascending: bool | None = None, **filters: Any,
    ) -> pl.DataFrame:
        """Rank outputs by one score of their summary, with missing scores last.

        The default is the mean of the validation fold scores. Use
        ``score_column="selection_val_score"`` for the evidence that training
        uses to select: the pooled out-of-fold score, an explicit macro score
        or the score of a single validation fold. Outputs of several datasets
        are listed together with a warning, because their raw errors are not
        comparable.
        """
        column = _SCORE_ALIASES.get(score_column, score_column)
        if column not in _SCORE_COLUMNS:
            raise ValueError(f"Invalid score column: {score_column!r}")
        summaries = self.query_chain_summaries(metric=metric, **filters)
        page = self._ranked(list(summaries.iter_rows(named=True)), column, n, offset, ascending)
        return _frame(page) if page else summaries.head(0)

    @staticmethod
    def _ranked(
        rows: list[dict[str, Any]], column: str, n: int, offset: int, ascending: bool | None,
    ) -> list[dict[str, Any]]:
        """Order rows with one metric and task type by one column, with missing scores last."""
        from nirs4all.core.metrics import ranking_ascending
        from nirs4all.pipeline.storage.target_domain_summary import TargetDomainComparisonError, validate_comparison

        if offset < 0:
            raise ValueError("Page offset must be non-negative")
        if ascending is not None and type(ascending) is not bool:
            raise ValueError("Chain ranking requires a boolean sort direction")
        if not rows:
            return []
        contexts = {}
        for row in rows:
            context = row["target_domain_context"]
            if row["cv_summary_fold_id"] == "macro" and (not isinstance(context, str) or not context):
                raise TargetDomainComparisonError("Stored macro results lack captured target-domain context")
            contexts[row["chain_id"]] = {"target_domain_context": context} if context is not None else None
        validate_comparison(contexts)
        metrics = {row["metric"] for row in rows}
        if len(metrics) != 1:
            raise ValueError(f"A ranking has one metric, found {', '.join(sorted(map(str, metrics)))}. "
                             f"Give one: query_top_chains(metric={min(map(str, metrics))!r}), or --evaluation-metric on the command line.")
        if len({row["task_type"] for row in rows}) != 1:
            raise ValueError("A ranking has one task type. Filter by run or dataset, and make one call for each task.")
        if len({(row["dataset_name"], row["dataset_hash"]) for row in rows}) != 1:
            warnings.warn("This ranking lists results of several datasets. Their raw errors are not comparable. Filter by run or dataset.",
                          UserWarning, stacklevel=4)
        if ascending is None:
            ascending = ranking_ascending(metrics.pop())
        sign = 1 if ascending else -1

        def order(row: dict[str, Any]) -> tuple[bool, float, str]:
            score = row[column]
            missing = score is None or not np.isfinite(score)
            return missing, 0.0 if missing else sign * score, row["chain_id"]

        return _slice(sorted(rows, key=order), n, offset)

    def _scoped(self, summaries: list[dict[str, Any]], score_scope: str) -> list[dict[str, Any]]:
        """Describe the stored rows of each output: fold models (``cv``), final model (``final``) or both (``all``).

        Fold averages, ``_agg`` twins and unscored predictions never count.
        """
        measured: dict[str, list[dict[str, Any]]] = {row["chain_id"]: [] for row in summaries if row["cv_basis"] != "macro"}
        for item in self._predictions(chain_id=list(measured), measurements_only=True) if measured else ():
            fold, final = str(item["fold_id"]), bool(item["refit_context"]) or item["fold_id"] == "final"
            if fold not in ("avg", "w_avg") and not fold.endswith("_agg") and (score_scope == "all" or final == (score_scope == "final")):
                measured[item["chain_id"]].append(item)
        rows = []
        for summary in summaries:
            if summary["cv_basis"] == "macro":
                rows.append({**summary, "avg_val_score": summary["cv_val_score"]})
                continue
            items = measured[summary["chain_id"]]
            if not items and score_scope != "cv":
                continue
            scores: dict[str, Any] = {"scope_chain_id": summary["chain_id"], "score_scope": score_scope}
            for role in ("val", "test", "train"):
                values = [item[f"{role}_score"] for item in items if item[f"{role}_score"] is not None]
                scores[f"avg_{role}_score"] = summary[f"cv_{role}_score"] if score_scope == "cv" else float(np.mean(values)) if values else None
                scores[f"min_{role}_score"] = min(values, default=None)
                scores[f"max_{role}_score"] = max(values, default=None)
            folds = list(dict.fromkeys(str(item["fold_id"]) for item in items))
            rows.append({**summary, **scores, "prediction_count": len(items), "fold_count": len(folds),
                         "prediction_ids": _json([item["prediction_id"] for item in items]), "fold_ids": _json(folds)})
        return rows

    def _attach_oof_predictions(self, summaries: pl.DataFrame) -> pl.DataFrame:
        """Attach only the native unweighted validation block for each output."""
        if summaries.is_empty():
            return summaries
        chains = {chain["chain_id"]: chain for _, _, chain in self._chains(chain_id=summaries["chain_id"].to_list())}
        by_run = {}
        rows = []
        points = []
        for summary in summaries.iter_rows(named=True):
            run_id = summary["native_run_id"]
            block = None
            prediction_id = None
            basis = "macro" if summary["cv_basis"] == "macro" else None
            if summary["cv_basis"] == "fold_mean":
                if run_id not in by_run:
                    by_run[run_id] = self._blocks(run_id)
                point = by_run[run_id].get((_output(summary), "val", "avg"))
                if point is not None and point["arrays_present"]:
                    report = point["score_links"]["val"]["report"]
                    if (report["partition"], report["fold_id"], report["level"]) != ("validation", "avg", "sample"):
                        raise ValueError("Native OOF points require a linked sample-level validation average")
                    prediction_id = next(
                        (item["prediction_id"] for item in chains[summary["chain_id"]]["predictions"]
                         if item["partition"] == item["native_partition"] == "val" and item["fold_id"] == "avg"), None)
                    if prediction_id is not None:  # The row can have been removed from the lists.
                        block = point
                        basis = "oof"
            rows.append({**summary, "prediction_basis": basis, "prediction_id": prediction_id})
            points.append(block)
        # A Struct column would pad distinct native ScoreSet objects with
        # synthetic null keys. Preserve the exact nested prediction record.
        return _frame(rows).with_columns(pl.Series("point_prediction", points, dtype=pl.Object))

    def query_aggregated_predictions(
        self, run_id: _Filter = None, pipeline_id: _Filter = None, chain_id: _Filter = None,
        dataset_name: _Filter = None, model_class: _Filter = None, metric: str | None = None, score_scope: str = "cv",
    ) -> pl.DataFrame:
        """Read one summary per output with the scores of its stored rows.

        ``score_scope`` selects the rows behind ``avg_*``, ``min_*``, ``max_*``
        and ``prediction_count``: ``"cv"`` for the fold models, ``"final"`` for
        the final model, ``"all"`` for both. The native OOF block is attached
        without pooling predictions.
        """
        from nirs4all.pipeline.storage.target_domain_summary import TargetDomainComparisonError

        if score_scope not in _SCORE_SCOPES:
            raise ValueError(f"Invalid score_scope: {score_scope!r}")
        summaries = self.query_chain_summaries(run_id, pipeline_id, chain_id, dataset_name, model_class, metric)
        rows = list(summaries.iter_rows(named=True))
        if any(row["cv_basis"] == "macro" for row in rows):
            raise TargetDomainComparisonError("Cannot aggregate prediction arrays across fitted target domains")
        if score_scope == "cv":
            rows = [row for row in rows if row["cv_basis"] != "none"]
        rows = self._scoped(rows, score_scope)
        return self._attach_oof_predictions(_frame(rows) if rows else summaries.head(0))

    def query_top_aggregated_predictions(
        self, metric: str, n: int = 10, offset: int = 0, score_column: str = "avg_val_score",
        ascending: bool | None = None, score_scope: str = "cv", **filters: Any,
    ) -> pl.DataFrame:
        """Rank the aggregated predictions by one of their scores.

        ``score_scope`` is described in :meth:`query_aggregated_predictions`.
        With ``"final"``, the default order uses the test scores of the final
        models. It describes them and must not choose one.
        """
        from nirs4all.pipeline.storage.target_domain_summary import TargetDomainComparisonError

        if score_scope not in _SCORE_SCOPES:
            raise ValueError(f"Invalid score_scope: {score_scope!r}")
        if score_column not in _SCORE_COLUMNS and score_column not in _SCORE_ALIASES:
            raise ValueError(f"Invalid score column: {score_column!r}")
        summaries = self.query_chain_summaries(metric=metric, **filters)
        rows = list(summaries.iter_rows(named=True))
        if score_scope == "cv":
            rows = [row for row in rows if row["cv_basis"] != "none"]
            if score_column.startswith("avg_"):
                score_column = _SCORE_ALIASES[score_column]
        elif any(row["cv_basis"] == "macro" for row in rows):
            raise TargetDomainComparisonError("Native target domains require explicit macro CV summaries; no pooled scope is available")
        elif score_scope == "final" and score_column == "avg_val_score":
            score_column = "avg_test_score"
        # The default order reads the summaries. Only its page needs the stored rows.
        if score_scope == "cv" and score_column in _SCORE_COLUMNS:
            page = self._scoped(self._ranked(rows, score_column, n, offset, ascending), score_scope)
        else:
            page = self._ranked(self._scoped(rows, score_scope), score_column, n, offset, ascending)
        return self._attach_oof_predictions(_frame(page) if page else summaries.head(0))

    def update_chain_summary(self, chain_id: str) -> None:
        """Recompute a descriptive summary from the same pinned evidence."""
        self.bulk_update_chain_summaries([chain_id])

    def bulk_update_chain_summaries(self, chain_ids: list[str]) -> None:
        """Rebuild the in-memory summaries for the affected native runs."""
        chains = list(self._chains(chain_id=chain_ids))
        for run_id in {entry["run_id"] for entry, _, _ in chains}:
            self._scores.pop(run_id, None)
        for entry, run, chain in chains:
            self._summary(entry, run, chain)

    def _pipeline(self, entry: dict[str, Any], run: dict[str, Any], chain: dict[str, Any]) -> dict[str, Any]:
        summary = self._summary(entry, run, chain)
        resolved = run["config"].get("resolved_recipes")
        expanded = chain.get("expanded_config")
        if resolved is not None:
            expanded = resolved.get(chain["config_name"]) if resolved else run["config"]["pipeline"]
        times = [_utc(row["created_at"]) for row in chain["predictions"]]
        started, completed = min(times), max(times)
        # ``best_val`` counts each independent unit once, so ``best_test`` does too.
        rows = self._listed_blocks(entry["run_id"]) if summary["selection_level"] == "group" else {}
        units = rows.get((_output(chain), "test", "final"), {}).get("unit_test")
        best_test = units["metrics"].get(summary["metric"]) if units else summary["final_test_score"]
        return {
            "pipeline_id": chain["pipeline_id"], "run_id": run.get("parent_run_id") or entry["run_id"],
            "name": chain["config_name"] or run["name"],
            "dataset_name": run["dataset"]["name"], "dataset_hash": run["dataset"]["hash"],
            "status": "completed", "engine": run["config"]["engine"], "metric": summary["metric"],
            "best_val": summary["selection_val_score"], "best_test": best_test,
            "created_at": started, "completed_at": completed, "error": None,
            # The rows are written together after the run: their times do not measure a training.
            "duration_ms": chain.get("duration_ms"),
            "original_template": run["config"]["pipeline"], "expanded_config": expanded,
            "variant_id": chain["variant_id"], "generator_choices": chain.get("generator_choices") or [],
        }

    def _pipelines(self, *, run_id: _Filter = None, pipeline_id: _Filter = None) -> Iterator[dict[str, Any]]:
        """Return the measured configurations, then the variants and the recipes that failed in cross-validation."""
        for item in self._chains(run_id=run_id, pipeline_id=pipeline_id):
            yield self._pipeline(*item)
        failed = [(run.get("parent_run_id") or key, run, run["dataset"], row) for key, (_, run) in self._runs().items() if run["chains"]
                  and (_matches(key, run_id) or _matches(run.get("parent_run_id"), run_id)) for row in run.get("failed_variants", ())]
        failed += [(key, group, group["datasets"][0], {"pipeline_id": key, "config_name": group["name"], "error": group["error"]})
                   for key, group in self._groups().items() if group["config"].get("left_out") and _matches(key, run_id)]
        for key, run, dataset, row in failed:
            if _matches(row["pipeline_id"], pipeline_id):
                recipe = run["config"]["pipeline"]
                yield {
                    "pipeline_id": row["pipeline_id"], "run_id": key, "name": row["config_name"] or run["name"],
                    "dataset_name": dataset["name"], "dataset_hash": dataset.get("hash"),
                    "status": "failed", "engine": run["config"]["engine"], "metric": None, "best_val": None, "best_test": None,
                    "created_at": _utc(run["created_at"]), "completed_at": _utc(run["completed_at"]), "error": row["error"], "duration_ms": None,
                    "original_template": recipe, "expanded_config": (run["config"].get("resolved_recipes") or {}).get(row["config_name"], recipe),
                    "variant_id": row.get("variant_id"), "generator_choices": row.get("generator_choices", []),
                }

    def get_pipeline(self, pipeline_id: str) -> dict[str, Any] | None:
        """Look up one recorded output configuration."""
        from nirs4all.pipeline.dagml.operator_parameters import decode_constructor_value

        for found in self._pipelines(pipeline_id=_only(pipeline_id)):
            row = deepcopy(found)
            return {**row, **{key: decode_constructor_value(row[key]) for key in ("original_template", "expanded_config")}}
        return None

    def get_pipeline_log(self, pipeline_id: str) -> pl.DataFrame:
        """Return recorded events only. Publication does not imply a training log. An unknown pipeline has no events."""
        for _, _, chain in self._chains(pipeline_id=_only(pipeline_id)):
            return _frame(chain.get("logs", []))
        return pl.DataFrame()

    def list_pipelines(self, run_id: str | None = None, dataset_name: str | None = None) -> pl.DataFrame:
        """List newest SDK configurations first, breaking ties by ascending pipeline ID. The filters are exact values.

        ``duration_ms`` adds up the training and prediction of all steps in each fold, and in the final fit of a selected
        variant, without reading, scoring and storage. It is ``None`` if the variant was not timed. ``generator_choices``
        lists the choices that made the variant, for example ``[{"_range_": 4}]``. A variant that failed in cross-validation
        has the ``status`` ``failed``, its ``error`` and no score.
        """
        rows = [{**row, **{key: _json(row[key]) for key in ("original_template", "expanded_config", "generator_choices")}}
                for row in self._pipelines(run_id=None if run_id is None else _only(run_id)) if dataset_name in (None, row["dataset_name"])]
        return _frame(rows).sort(["created_at", "pipeline_id"], descending=[True, False]) if rows else pl.DataFrame()

    def _chain_rows(self, pipeline_id: _Filter = None) -> list[dict[str, Any]]:
        """List the chain summaries with the steps and files of each chain, as JSON text."""
        fields = ("steps", "fold_artifacts", "shared_artifacts", "best_params", "relation_replay_manifest")
        rows = (self._chain(*item) for item in self._chains(pipeline_id=pipeline_id))
        return [{**row, **{key: _json(row[key]) for key in fields}} for row in rows]

    def get_chains_for_pipeline(self, pipeline_id: str) -> pl.DataFrame:
        """Return measured output chains for a pipeline."""
        return _frame(self._chain_rows(_only(pipeline_id)))

    def get_chain(self, chain_id: str) -> dict[str, Any] | None:
        """Return the binding to the retained terminal only for its actual chain."""
        return next((self._chain(*item) for item in self._chains(chain_id=_only(chain_id))), None)

    def _chain(self, entry: dict[str, Any], run: dict[str, Any], chain: dict[str, Any]) -> dict[str, Any]:
        summary = self._summary(entry, run, chain)
        host = entry.get("host_refit")
        artifacts = {}
        if host:
            if "outputs" in host:
                for item in host["outputs"]:
                    if item["output_binding_id"] == chain.get("output_binding_id"):
                        if _output(chain) != (item["variant_id"], item["requirement"]["node"], item["producer_port"]):
                            raise ValueError("Named workspace chain does not match the retained output")
                        artifacts["final"] = host["sha256"]
            elif (entry["run_id"] == chain["chain_id"] and entry["winner_variant_id"] == chain["variant_id"]
                  and host["requirement"]["node"] == chain["producer_node"]):
                artifacts["final"] = host["sha256"]
        params = deepcopy(chain.get("best_params")) or None
        # The archive holds the transforms and the model of the final fit as one object.
        steps = [{
            "step_idx": chain["model_step_idx"], "operator_class": chain["model_class"], "params": params or {},
            "stateless": False, "artifact_id": artifacts["final"],
        }] if artifacts else []
        return {
            **summary, "steps": steps, "fold_strategy": "refit_only" if artifacts else "score_only",
            "fold_artifacts": artifacts, "shared_artifacts": {}, "best_params": params,
            "relation_replay_manifest": deepcopy(run["provenance"].get("relation_replay_manifest")),
            "created_at": min(_utc(row["created_at"]) for row in chain["predictions"]),
        }

    def replay_chain(self, chain_id: str, X: np.ndarray, wavelengths: np.ndarray | None = None, *, trust_host_state: bool = False) -> np.ndarray:
        """Predict new rows with the retained final model of a chain.

        The model is stored Python state, so the call needs ``trust_host_state=True``
        for a workspace that you or someone you trust wrote.
        """
        from nirs4all.pipeline.storage.chain_replay import replay_chain

        if self.get_chain(chain_id) is None:
            raise KeyError(f"Chain not found: {chain_id}")
        return replay_chain(self, chain_id, X, wavelengths, trust_host_state=trust_host_state)

    def export_pipeline_config(self, pipeline_id: str, output_path: str | Path) -> Path:
        """Write the steps of a pipeline as JSON, after the expansion of its generators."""
        pipeline = self.get_pipeline(pipeline_id)
        if pipeline is None:
            raise KeyError(f"Pipeline not found: {pipeline_id}")
        path = _output_file(output_path, ".json")
        path.write_text(json.dumps(pipeline["expanded_config"], indent=2, default=str), encoding="utf-8")
        return path

    def export_run(self, run_id: str, output_path: str | Path) -> Path:
        """Write a run with its pipelines and chains as YAML, without models and arrays."""
        run = self.get_run(run_id)
        if run is None:
            raise KeyError(f"Run not found: {run_id}")
        path = _output_file(output_path, ".yaml")
        fields = ("pipeline_id", "name", "status", "dataset_name", "best_val", "best_test", "metric", "duration_ms")
        pipelines = [{**{key: row[key] for key in fields}, "chains": self._chain_rows(row["pipeline_id"])}
                     for row in self.list_pipelines(run_id=run_id).iter_rows(named=True)]
        document = {**{key: run[key] for key in ("run_id", "name", "status", "created_at", "completed_at", "config", "datasets", "summary")},
                    "pipelines": pipelines}
        path.write_text(yaml.safe_dump(_json_native(document), sort_keys=False, allow_unicode=True), encoding="utf-8")
        return path

    def export_predictions_parquet(self, output_path: str | Path, **filters: Any) -> Path:
        """Write the rows of :meth:`query_predictions`, without arrays, as a Parquet file."""
        path = _output_file(output_path, ".parquet")
        self.query_predictions(**filters).write_parquet(path)
        return path

    def _list_results(self, kind: ResultKind, limit: int, offset: int) -> pl.DataFrame:
        return _frame(list_result_rows(self.workspace_path, kind, limit=limit, offset=offset))

    def save_conformal_result(
        self, result: Any, *, name: str = "", run_id: str | None = None, pipeline_id: str | None = None,
        chain_id: str | None = None, prediction_id: str | None = None, conformal_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Store a calibration result with the optional IDs of its source and return its own ID."""
        from nirs4all.api.calibrate import save_workspace_calibrated_result

        self._require_writable()
        key = save_workspace_calibrated_result(
            self.workspace_path, result, name=name, conformal_id=conformal_id, metadata=metadata, run_id=run_id,
            pipeline_id=pipeline_id, chain_id=chain_id, prediction_id=prediction_id)
        self._reopen()
        return key

    def load_conformal_result(self, conformal_id_or_fingerprint: str) -> Any:
        """Read a calibration result by its ID or fingerprint. An unknown one raises ``KeyError``."""
        return read_result(self.workspace_path, "conformal", conformal_id_or_fingerprint)

    def list_conformal_results(self, *, limit: int = 100, offset: int = 0) -> pl.DataFrame:
        """List the stored calibration results, newest first."""
        return self._list_results("conformal", limit, offset)

    def save_robustness_result(
        self, report: Any, *, name: str = "", run_id: str | None = None, pipeline_id: str | None = None,
        chain_id: str | None = None, conformal_id: str | None = None, prediction_id: str | None = None,
        robustness_id: str | None = None, metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Store a robustness report with the optional IDs of its source and return its own ID."""
        from nirs4all.api.robustness import save_workspace_robustness_report

        self._require_writable()
        key = save_workspace_robustness_report(
            self.workspace_path, report, name=name, robustness_id=robustness_id, metadata=metadata, run_id=run_id,
            pipeline_id=pipeline_id, chain_id=chain_id, conformal_id=conformal_id, prediction_id=prediction_id)
        self._reopen()
        return key

    def load_robustness_result(self, robustness_id_or_fingerprint: str) -> Any:
        """Read a robustness report by its ID or fingerprint. An unknown one raises ``KeyError``."""
        return read_result(self.workspace_path, "robustness", robustness_id_or_fingerprint)

    def list_robustness_results(self, *, limit: int = 100, offset: int = 0) -> pl.DataFrame:
        """List the stored robustness reports, newest first."""
        return self._list_results("robustness", limit, offset)

    def save_tuning_result(
        self, result: Any, *, name: str = "", run_id: str | None = None, pipeline_id: str | None = None,
        chain_id: str | None = None, tuning_id: str | None = None, metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Store a tuning study with the optional IDs of its source and return its own ID."""
        from nirs4all.pipeline.dagml.tuning_adapters import save_objective_tuning_result

        self._require_writable()
        key = save_objective_tuning_result(
            self.workspace_path, result, name=name, tuning_id=tuning_id, metadata=metadata, run_id=run_id,
            pipeline_id=pipeline_id, chain_id=chain_id)
        self._reopen()
        return key

    def load_tuning_result(self, tuning_id_or_fingerprint: str) -> Any:
        """Read a tuning study by its ID or fingerprint. An unknown one raises ``KeyError``."""
        return read_result(self.workspace_path, "tuning", tuning_id_or_fingerprint)

    def list_tuning_results(self, *, limit: int = 100, offset: int = 0) -> pl.DataFrame:
        """List the stored tuning studies, newest first."""
        return self._list_results("tuning", limit, offset)

    def _validate_chain_export(self, chain_id: str) -> None:
        """Check that the chain has its own retained host archive."""
        chain = self.get_chain(chain_id)
        if chain is None:
            raise KeyError(f"Chain not found: {chain_id}")
        digest = chain["fold_artifacts"].get("final")
        if digest is None:
            raise ValueError(f"Chain has no retained Python host REFIT: {chain_id}")
        if chain.get("output_binding_id") is not None:
            raise ValueError("A named output shares its fitted archive. Export the complete output set from the run.")

    def export_chain(
        self,
        chain_id: str,
        output_path: str | Path,
        format: str = "n4a",
        relation_replay_manifest: Any | None = None,
        *,
        expected_experiment_sha256: str | None = None,
    ) -> Path:
        """Copy the verified retained host archive from a pinned experiment.

        This operation does not load fitted state or check its executability in
        the current installation. The existing replay closure stays intact.
        """
        if format != "n4a":
            raise ValueError(f"Unsupported bundle format {format!r}. Models are exported as .n4a archives (format='n4a').")
        if relation_replay_manifest is not None:
            raise NotImplementedError("Retained Python host REFIT exports preserve their original replay closure")
        self._validate_chain_export(chain_id)
        return self.export_run_archive(chain_id, output_path, expected_experiment_sha256=expected_experiment_sha256)

    def export_run_archive(
        self, run_id: str, output_path: str | Path, *, expected_experiment_sha256: str | None = None,
    ) -> Path:
        """Copy the whole pinned host archive, keeping named REFIT bindings intact.

        Raises:
            KeyError: If the workspace has no run with this ID.
            ValueError: If the ID is a group, whose runs each have their own archive, or if the run kept no model.
        """
        from tempfile import TemporaryDirectory

        from nirs4all_core import native_workspace

        from nirs4all.pipeline.dagml.general_archive import copy_general_archive

        runs = self._runs()
        if run_id not in runs:
            if run_id not in self._groups():
                raise KeyError(f"Run not found: {run_id}")
            members = [key for key, (_, run) in runs.items() if run.get("parent_run_id") == run_id]
            raise ValueError(f"{run_id} is a group of runs. Pass the ID of one of its runs: {members}")
        entry, _ = runs[run_id]
        digest = (entry.get("host_refit") or {}).get("sha256")
        if digest is None:
            raise ValueError(f"Run has no retained Python host REFIT: {run_id}")
        if expected_experiment_sha256 is not None and entry["sha256"] != expected_experiment_sha256:
            raise ValueError("The retained experiment differs from the selected result")
        with TemporaryDirectory(prefix="n4a-chain-export-") as directory:
            experiment = Path(directory) / "experiment"
            native_workspace(
                self.workspace_path, "export_run", read_only=True, run_id=run_id,
                **self.snapshot(),
                experiment_sha256=entry["sha256"], destination=str(experiment),
            )
            return copy_general_archive(experiment / "host_state", output_path, expected_fingerprint=f"sha256:{digest}")

    def _blocks(self, run_id: str) -> _Blocks:
        """Keep the arrays of the last run only: its predictions are often read one by one."""
        from nirs4all_core import open_workspace_experiment

        if self._last_blocks is None or self._last_blocks[0] != run_id:
            view = open_workspace_experiment(self.workspace_path, run_id, **self.snapshot()).view
            self._last_blocks = run_id, self._view_blocks(view)
        return self._last_blocks[1]

    def _read(self, operation: str, run_id: str | list[str], **fields: Any) -> Any:
        from nirs4all_core import native_workspace

        return native_workspace(self.workspace_path, operation, run_id=run_id, read_only=True, **self.snapshot(), **fields)["result"]

    def _listed_blocks(self, run_id: str) -> _Blocks:
        """Read the rows of a list. The last runs stay in memory for the next call, up to ``_KEPT_ROWS`` rows (0.3 GB) or one run."""
        if run_id not in self._listed:
            view, = self._read("query", [run_id], arrays=False)  # The form with a list adds the summaries.
            self._scores[run_id] = {_output(row): row for row in view["score_summaries"]}
            self._listed[run_id] = self._view_blocks(view)
            for row in self._listed[run_id].values():
                del row["score_links"]  # Half of the memory, and no list shows them.
            while len(self._listed) > 1 and sum(map(len, self._listed.values())) > _KEPT_ROWS:
                del self._listed[next(iter(self._listed))]
        return self._listed[run_id]

    @staticmethod
    def _view_blocks(view: dict[str, Any]) -> _Blocks:
        from nirs4all.pipeline.dagml.result import unit_score_projection, unit_score_reports

        units = unit_score_reports(view["score_set"]) if "independent_units" in view["manifest"] else {}
        axes = {
            (axis["variant_id"], axis["producer_node"], axis.get("producer_port")): axis
            for axis in view["manifest"].get("classification_axes", ())
        }
        blocks = {}
        for row in view["predictions"]:
            role = row["partition"]
            report = row["score_links"][role]["report"]
            output = (row["variant_id"], report["producer_node"], report.get("producer_port"))
            key = output, role, row["fold_id"]
            if key in blocks:
                raise ValueError("Ambiguous native prediction scope")
            if output in axes:
                row["classification_axis"] = axes[output]
            if units:
                links = (row["score_links"].get(name) for name in ("val", "test"))
                row.update(unit_score_projection(units, *(link["report"] if link else None for link in links)))
            if row.get("y_true_mask") is not None:
                # The native zero is a storage placeholder for hidden cells.
                # Both OOF summaries and individual predictions expose observations.
                row = {**row, "y_true": np.where(row["y_true_mask"], row["y_true"], np.nan).tolist()}
            blocks[key] = row
        return blocks

    def _unscored_block(
        self, entry: dict[str, Any], run: dict[str, Any], chain: dict[str, Any], item: dict[str, Any],
        measured: dict[str, Any],
    ) -> dict[str, Any]:
        """Join inference to the verified experiment digest and exact output."""
        record = self._project.read_prediction(item["prediction_id"])
        expected = {
            "run_id": entry["run_id"], "sha256": entry["sha256"],
            **{key: chain[key] for key in ("variant_id", "producer_node", "producer_port")},
        }
        if record.get("experiment_output") != expected:
            raise ValueError("Unscored prediction does not belong to this experiment output")
        prediction = record["prediction"]
        labels = prediction["sample_labels"]
        extra: dict[str, Any] = {}
        probabilities = np.empty(0)
        if measured["task_type"] == "classification":
            targets = [prediction["target_name"]]
            points = prediction["predicted_class_ids"]
            if "target_domain" in record:
                extra["target_domain"] = record["target_domain"]
            else:
                extra["classification_axis"] = measured["classification_axis"]
            distribution = prediction.get("probabilities")
            if distribution is not None:
                probabilities = np.asarray(distribution["values"])[:, np.argsort(distribution["class_ids"])]
        else:
            targets = prediction["target_names"]
            points = [value for point in prediction["points"] for value in point]
        shape = [len(labels), len(targets)]
        if item["point_rank"] == 1 and len(targets) == 1:
            shape.pop()
        if len(item["sample_indices"]) != len(labels) or item["point_rank"] != len(shape):
            raise ValueError("Unscored prediction axes disagree with the run descriptor")
        return {
            "dataset": run["dataset"]["name"], "task_type": measured["task_type"], "metric": item["metric"], **extra,
            **{key: chain[key] for key in ("config_name", "model_name", "variant_id")},
            "partition": "prediction", "refit_context": "unscored_prediction", "fold_id": "final",
            "sample_ids": labels, "sample_indices": item["sample_indices"], "target_names": targets,
            "y_pred": points, "y_pred_shape": shape, "y_true": [], "y_true_shape": [],
            "y_proba": probabilities.ravel().tolist(), "y_proba_shape": list(probabilities.shape) if probabilities.size else [],
            "weights": [], "scores": {}, "score_links": {},
        }

    def _predictions(
        self, *, run_id: _Filter = None, pipeline_id: str | None = None, chain_id: _Filter = None,
        dataset_name: _Filter = None, partition: _Filter = None, fold_id: str | int | None = None,
        prediction_id: _Filter = None, load_arrays: bool = False, presentation: bool = False, measurements_only: bool = False,
        include_display_aliases: bool = True,
    ) -> Iterator[dict[str, Any]]:
        from nirs4all.pipeline.dagml.native_results import _restore_array

        if isinstance(fold_id, (int, np.integer)):
            fold_id = str(fold_id)
        current = None
        arrays = load_arrays or presentation
        for entry, run, chain in self._chains(run_id=run_id, pipeline_id=pipeline_id, chain_id=chain_id, dataset_name=dataset_name):
            for item in chain["predictions"]:
                if (not _matches(item["partition"], partition) or not _matches(item["fold_id"], fold_id)
                        or not _matches(item["prediction_id"], prediction_id)):
                    continue
                role = item["partition"]
                native_role = item["native_partition"]
                if measurements_only and native_role == "prediction":
                    continue
                base = item.get("aggregate_of")
                if base is not None and (measurements_only or not include_display_aliases):
                    continue
                if not include_display_aliases and (role != native_role or "branch_view_of" in item):
                    continue
                if current != entry["run_id"]:
                    current = entry["run_id"]
                    blocks = self._blocks(current) if arrays else self._listed_blocks(current)
                if native_role == "prediction":
                    # A stack has no measured training row. Every measured row of one output has the same task and classes.
                    measured = next(row for (output, _, _), row in blocks.items() if output == _output(chain))
                    block = self._unscored_block(entry, run, chain, item, measured)
                else:
                    block = blocks[_output(chain), native_role, (base or item)["fold_id"]]
                if role != native_role and (role, native_role, block["refit_context"]) != ("val", "test", "full_train"):
                    raise ValueError("Invalid presentation alias for native prediction")
                scores = block["scores"]
                val = block.get("val_score")
                # Only the SDK's original presentation exposes the no-split test
                # alias. Measurements and chain summaries keep validation absent.
                alias = block["refit_context"] == "full_train" and "test" in scores
                if presentation and alias and include_display_aliases:
                    scores = {**scores, "val": scores["test"]}
                    val = block.get("test_score")
                row = {
                    "run_id": run.get("parent_run_id") or current, "native_run_id": current,
                    "pipeline_id": chain["pipeline_id"], "chain_id": chain["chain_id"],
                    "dataset_name": block["dataset"], "prediction_id": item["prediction_id"],
                    "created_at": item["created_at"], "step_idx": item["step_idx"], "partition": role,
                    "n_features": item.get("n_features", 0), "exclusion_count": 0, "exclusion_rate": 0.0,
                    **dict.fromkeys(RELATION_COLUMNS),
                    "native_partition": native_role, "validation_alias": "test" if alias else None,
                    "validation_level": entry["validation_level"],
                    "n_samples": block["y_pred_shape"][0] if block["y_pred_shape"] else 0, "branch_path": _json(chain.get("branch_path")),
                    "scores": _json(scores), "val_score": val,
                    # The selected REFIT may have tuned different values than any CV fold.
                    "best_params": _json(chain.get("best_params") if block["fold_id"] == "final" else {}),
                    **{k: chain.get(k) for k in ("model_class", "preprocessings", "branch_id", "branch_name")},
                    **{k: item[k] for k in ("branch_id", "branch_name") if k in item},
                    **{k: block.get(k) for k in ("model_name", "config_name", "variant_id", "task_type", "metric", "test_score",
                                               "train_score", "refit_context", "fold_id")},
                }
                for key in ("branch_name", "refit_context"):
                    row[key] = row[key] or None
                if base is not None and presentation:
                    # The reader computes the arrays of the aggregated row from this measurement.
                    row.update(prediction_id=base["prediction_id"], created_at=base["created_at"], aggregate_view=(item["aggregate_view"], run["dataset"]))
                elif base is not None:
                    row.update(_aggregate_fields(row, item["aggregate_view"]))
                if presentation:
                    projection = {
                        **item["projection"], "variant_id": block["variant_id"], "config_name": chain["config_name"],
                        "target_names": block["target_names"],
                        "score_provenance": {
                            key: {**link["report"], "purpose": link["purpose"],
                                  **({"aggregation": item["aggregations"][key]} if key in item["aggregations"] else {})}
                            for key, link in block["score_links"].items() if link is not None
                        },
                    }
                    if block.get("y_true_mask") is not None:
                        projection["validity_masks"] = np.asarray(block["y_true_mask"], dtype=bool).reshape(block["y_true_shape"]).tolist()
                    projection.update({key: block[key] for key in ("unit_validation", "unit_test") if key in block})
                    if "output_binding_id" in chain:
                        projection["output_binding_id"] = chain["output_binding_id"]
                    row["result_metadata"] = {
                        "dagml_projection": projection,
                        "workspace_run": {"workspace_id": self._workspace_id, "run_id": current, "sha256": entry["sha256"]},
                    }
                    if "branch_view_of" in item:
                        row["result_metadata"]["branch_view_of"] = item["branch_view_of"]
                    if "output_role" in run["provenance"]:
                        row["result_metadata"]["output_role"] = run["provenance"]["output_role"]
                    if "classification_axis" in block:
                        axis = block["classification_axis"]
                        projection["classification_axis"] = axis
                        projection["class_labels"] = row["result_metadata"]["class_labels"] = axis["class_labels"]
                    if native_role == "prediction":
                        origin = dict(item["target_missing_prediction"])
                        if "target_domain" in block:
                            origin["target_domain"] = block["target_domain"]
                        row["result_metadata"]["target_missing_prediction"] = origin
                    if alias:
                        row["result_metadata"]["evaluation"] = run["provenance"].get("evaluation")
                if load_arrays:
                    row.update({name: _restore_array(block[name], block[name + "_shape"]) for name in ("y_true", "y_pred", "y_proba")})
                    row.update(sample_indices=np.asarray(block["sample_indices"]), sample_metadata={"physical_sample_id": list(block["sample_ids"])},
                               weights=np.asarray(block["weights"]) if block["weights"] else None)
                    origins = run.get("sample_origins", {})
                    if not origins.keys().isdisjoint(block["sample_ids"]):
                        row["sample_metadata"]["origin_sample_id"] = [origins.get(key, key) for key in block["sample_ids"]]
                    if presentation and block["sample_ids"] and native_role != "prediction":
                        for column, labels in run.get("observation_groups", {}).items():
                            destination = row["sample_metadata"]
                            if column in destination:
                                destination = projection.setdefault("group_labels", {})
                            destination[column] = [labels[key] for key in block["sample_ids"]]
                yield row
        if not measurements_only and include_display_aliases and all(value is None for value in (run_id, pipeline_id, chain_id, fold_id)):
            yield from self._standalone_predictions(dataset_name, partition, prediction_id, load_arrays=load_arrays, presentation=presentation)

    def _standalone_predictions(
        self, dataset_name: _Filter, partition: _Filter, prediction_id: _Filter = None, *, load_arrays: bool = False, presentation: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """List the predictions saved without a run. They have no chain, fold or score: a ranking or a model export cannot select them."""
        if not _matches("prediction", partition) or not self._project.index.get("predictions"):
            return
        from nirs4all.api._native_prediction import _sdk_payload, _to_predict_result, standalone_records

        for record in standalone_records(self):
            saved = _sdk_payload(record) or {}
            if not _matches(saved.get("dataset_name"), dataset_name) or not _matches(record["prediction_id"], prediction_id):
                continue
            result, points = _to_predict_result(record), record["prediction"]
            row = {
                **dict.fromkeys((*PREDICTION_COLUMNS, "run_id", "native_run_id", "branch_path")),
                "prediction_id": record["prediction_id"], "dataset_name": saved.get("dataset_name"), "created_at": saved.get("created_at", ""),
                "model_name": saved.get("model_name"), "model_class": saved.get("model_classname"), "metric": saved.get("metric"),
                "partition": "prediction", "native_partition": "prediction", "refit_context": "standalone_prediction",
                "task_type": "classification" if "vocabulary" in points else "regression", "n_samples": len(result), "step_idx": 0,
                "n_features": saved.get("n_features") or 0, "scores": "{}", "preprocessings": _json(saved.get("preprocessings")),
                "exclusion_count": 0, "exclusion_rate": 0.0,
            }
            if presentation:
                row.update(config_name="", result_metadata=saved.get("result_metadata") or {})
            if load_arrays:
                chances, ids = points.get("probabilities"), result.sample_ids
                row.update(y_true=np.empty(0), y_pred=result.y_pred, weights=None, sample_indices=np.asarray(() if result.sample_indices is None else result.sample_indices),
                           y_proba=np.asarray(chances["values"])[:, np.argsort(chances["class_ids"])] if chances else np.empty(0),
                           sample_metadata={**(saved.get("metadata") or {}), **({} if ids is None else {"physical_sample_id": ids})},
                           **{name: result.metadata[name] for name in ("X", "spectra") if name in result.metadata})
            yield row

    def get_chain_predictions(self, chain_id: str, partition: str | None = None, fold_id: str | int | None = None) -> pl.DataFrame:
        """Read individual fold or terminal descriptors without loading fitted state."""
        return _prediction_frame(sorted(self._predictions(chain_id=_only(chain_id), partition=partition, fold_id=fold_id),
                                        key=lambda r: (r["partition"], r["fold_id"])))

    def query_predictions(
        self, dataset_name: str | None = None, model_class: str | None = None, partition: str | None = None,
        fold_id: str | int | None = None, branch_id: int | None = None, pipeline_id: str | None = None,
        run_id: str | None = None, task_type: str | None = None, limit: int | None = None, offset: int = 0,
    ) -> pl.DataFrame:
        """List evaluation outputs, display aliases and unscored predictions, the newest run first.

        A prediction saved with ``save_workspace_predict_result`` is one row with
        ``refit_context="standalone_prediction"``, without a run, chain, fold or score.
        Use ``partition="prediction"`` for the target-free outputs of a fitted
        model or :meth:`iter_prediction_records` to enumerate measurements.
        """
        def keep(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
            return [row for row in rows if _matches(row["model_class"], model_class) and _matches(row["branch_id"], branch_id)
                    and (task_type is None or matches_task_type(row["task_type"], task_type))]

        newest: dict[str, str] = {}
        for entry, run, chain in self._chains(run_id=None if run_id is None else _only(run_id), pipeline_id=pipeline_id, dataset_name=dataset_name):
            key = run.get("parent_run_id") or entry["run_id"]
            newest[key] = max([newest.get(key, ""), *(row["created_at"] for row in chain["predictions"])])
        alone = self._standalone_predictions(dataset_name, partition) if run_id is None and pipeline_id is None and fold_id is None else ()
        found = {row["prediction_id"]: [row] for row in keep(alone)}
        started = {key: row["created_at"] for key, (row,) in found.items()}
        # The newest run comes first. Stop when the runs that are left are all older than enough rows.
        for key in sorted(newest, key=newest.__getitem__, reverse=True):
            if limit is not None and 0 <= limit <= sum(len(found[k]) for k in found if started[k] > newest[key]) - offset:
                break
            rows = keep(self._predictions(run_id=[run_id or key], pipeline_id=pipeline_id, dataset_name=dataset_name, partition=partition, fold_id=fold_id))
            if rows:
                found[key], started[key] = rows, min(row["created_at"] for row in rows)
        # The rows of a run keep the order of writing.
        order = {key: at for at, key in enumerate(self._runs())}
        rows = [row for part in found.values() for row in part]
        rows.sort(key=lambda row: (row["created_at"], order.get(row["native_run_id"], len(order))))
        rows.sort(key=lambda row: started[row["run_id"] or row["prediction_id"]], reverse=True)
        return _prediction_frame(_slice(rows, limit, offset))

    def top_predictions(
        self, n: int, metric: str = "val_score", ascending: bool = True, partition: str = "val",
        dataset_name: str | None = None, task_type: str | None = None, group_by: str | None = None,
    ) -> pl.DataFrame:
        """List the ``n`` best stored predictions of a partition by one score column, with missing scores last.

        With ``group_by``, list the ``n`` best rows for each value of that column.
        Set ``ascending=False`` for a metric whose higher values are better.
        """
        from nirs4all.pipeline.storage.target_domain_summary import TargetDomainComparisonError

        for name, column in (("metric", metric), ("group_by", group_by)):
            if column is not None and column not in PREDICTION_COLUMNS:
                raise ValueError(f"Invalid {name} column: {column!r}")
        if any(chain.get("target_domain_context") is not None for _, _, chain in self._chains(dataset_name=dataset_name)):
            raise TargetDomainComparisonError(
                "Cannot rank individual fold predictions across fitted target domains; use native macro chain summaries.")
        dataset = None if dataset_name is None else _only(dataset_name)
        rows = [row for row in self._predictions(dataset_name=dataset, partition=partition)
                if row["chain_id"] is not None and (task_type is None or matches_task_type(row["task_type"], task_type))]
        if not rows:
            return pl.DataFrame()
        # Equal scores keep the order of writing: the plain average of the folds comes before the weighted one.
        rows.sort(key=lambda row: row["created_at"])
        ranked = _prediction_frame(rows).sort(metric, descending=not ascending, nulls_last=True, maintain_order=True)
        n = ranked.height if n < 0 else n
        if group_by is None:
            return ranked.head(n)
        best = ranked.group_by(group_by, maintain_order=True).head(n).select(ranked.columns)
        return best.sort(group_by, maintain_order=True)

    def _prediction_records(
        self, *, dataset_name: str | None = None, run_id: str | None = None,
        prediction_id: _Filter = None, load_arrays: bool, measurements_only: bool = False,
        include_display_aliases: bool = True, include_inputs: bool = False,
    ) -> Iterator[dict[str, Any]]:
        from nirs4all.pipeline.dagml.workspace_inputs import RetainedInputs

        if include_inputs and not load_arrays:
            raise ValueError("include_inputs requires load_arrays=True")
        current = None
        inputs = None
        for row in self._predictions(
            dataset_name=dataset_name, run_id=run_id, prediction_id=prediction_id,
            load_arrays=load_arrays, presentation=True, measurements_only=measurements_only,
            include_display_aliases=include_display_aliases,
        ):
            if "aggregate_view" in row:
                yield _aggregate_record(row, *row.pop("aggregate_view"), load_arrays=load_arrays)
                continue
            if load_arrays:
                row["sample_ids"] = row["sample_metadata"].get("physical_sample_id")
            if include_inputs and current != row["native_run_id"]:
                current = row["native_run_id"]
                inputs = RetainedInputs.open(self._project, current)
            if inputs is not None:
                row.update(inputs.select(row["sample_ids"], row["partition"]))
                evidence: dict[str, Any] = {"input_dataset": dict(inputs.reference)}
                if row.get("X") is not None:
                    evidence["X"] = "prediction_arrays.X"
                if row["fold_id"] == "final" and "branch_view_of" not in row["result_metadata"]:
                    chain = self.get_chain(row["chain_id"])
                    digest = chain["fold_artifacts"].get("final") if chain is not None else None
                    if digest is not None:
                        evidence["predictor_refit"] = {"chain_id": row["chain_id"], "sha256": digest}
                row["result_metadata"]["robustness_evidence"] = evidence
            for key in ("scores", "best_params"):
                if row[key] is not None:
                    row[key] = json.loads(row[key])
            yield row

    def iter_prediction_records(
        self, *, dataset_name: str | None = None, run_id: str | None = None, load_arrays: bool = True,
        measurements_only: bool = True, include_inputs: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield saved measurement records without replay or aggregation.

        Each row carries the original projection and workspace run reference.
        Sample identifiers and native array shapes are available with ``load_arrays``.
        With ``include_inputs=True``, also gather explicitly retained inputs by
        observation ID. Dense inputs are returned in ``X``. Named multimodal
        sources are returned as an IO ``Dataset`` in ``input_dataset``, with
        the source axes and presence masks intact. No model is loaded and
        folds never inherit the final refit. Training predictions with
        augmented rows have no ``X``, since these rows are not inputs.
        Set ``measurements_only=False`` to include linked unscored inference
        (partition ``"prediction"``, refit context ``"unscored_prediction"``).
        Both modes exclude display aliases such as full-training test scores
        shown under validation. Explicit record lookup can retrieve those aliases.
        """
        return self._prediction_records(
            dataset_name=dataset_name, run_id=run_id, load_arrays=load_arrays,
            measurements_only=measurements_only, include_display_aliases=False, include_inputs=include_inputs,
        )

    def retained_input_evidence(self, predictions: Predictions) -> list[dict[str, Any]]:
        """Verify retained rows and replay capabilities for the supplied published runs.

        Resolve the result's workspace and run digests at this handle's revision.
        Return one receipt per physical prediction without exposing the matrix
        or deserializing fitted objects. A retained REFIT belongs only to its
        own measured final outputs and still requires explicit trust for replay.
        """
        from nirs4all_core import native_workspace

        from nirs4all.api._native_prediction import _evaluation_result

        refs: dict[str, dict[str, str]] = {}
        active = self._runs()
        for item in predictions.to_dicts(load_arrays=False):
            locator = (item.get("result_metadata") or {}).get("workspace_run")
            if not isinstance(locator, dict):
                raise ValueError("A prediction has no published workspace reference")
            run_id = locator["run_id"]
            if (locator["workspace_id"] != self._workspace_id or run_id not in active
                    or locator["sha256"] != active[run_id][0]["sha256"]):
                raise ValueError("The result does not match the published workspace runs")
            refs[run_id] = locator
        if not refs:
            raise ValueError("The result has no published workspace references")

        receipts: list[dict[str, Any]] = []
        for run_id, locator in refs.items():
            before = len(receipts)
            for row in self.iter_prediction_records(run_id=run_id, measurements_only=False, include_inputs=True):
                metadata = row["result_metadata"]
                if metadata["workspace_run"] != locator:
                    raise ValueError("The prediction does not match the published workspace run")
                evidence = metadata.get("robustness_evidence") or {}
                if "input_dataset" not in evidence:
                    raise ValueError("The run has no retained inputs for this prediction")
                status = _evaluation_result(row).spectral_replay_evidence_status
                receipts.append({
                    "prediction_id": row["prediction_id"], "workspace_run": locator,
                    "input_dataset": evidence["input_dataset"], **status,
                })
            if len(receipts) == before:
                raise ValueError("The run has no published prediction records")
        native_workspace(self.workspace_path, "identity", read_only=True, **self.snapshot())
        return receipts

    def get_prediction(self, prediction_id: str, load_arrays: bool = False, *, include_inputs: bool = False) -> dict[str, Any] | None:
        """Read one identified output with optional native-shaped arrays."""
        row = next(self._prediction_records(prediction_id=_only(prediction_id), load_arrays=load_arrays, include_inputs=include_inputs), None)
        if row is not None:
            row["created_at"] = _utc(row["created_at"]) if row["created_at"] else None
        return {"X": None, "spectra": None, **row} if row is not None and load_arrays else row

    def load_predictions(self, target: Predictions, dataset_name: str | None, load_arrays: bool) -> None:
        """Restore the public Python presentation from each native block exactly once."""
        views = []
        for row in self._predictions(dataset_name=dataset_name, load_arrays=load_arrays, presentation=True):
            # An aggregated row is computed from its measurement, also when the list no longer shows that measurement.
            holder = type(target)() if "aggregate_view" in row else target
            holder.add_prediction(
                dataset_name=row["dataset_name"], config_name=row["config_name"], pipeline_uid=row["pipeline_id"],
                model_name=row["model_name"], model_classname=row["model_class"], step_idx=row["step_idx"],
                fold_id=row["fold_id"], partition=row["partition"], metric=row["metric"], task_type=row["task_type"],
                val_score=row["val_score"], train_score=row["train_score"], test_score=row["test_score"],
                scores=json.loads(row["scores"]), refit_context=row["refit_context"] or None,
                result_metadata=row["result_metadata"], preprocessings=row["preprocessings"], n_samples=row["n_samples"], n_features=row["n_features"],
                best_params=json.loads(row["best_params"]) if row["best_params"] else None,
                branch_path=json.loads(row["branch_path"]) if row["branch_path"] else None,
                branch_id=row["branch_id"], branch_name=row["branch_name"],
                y_true=row.get("y_true"), y_pred=row.get("y_pred"), y_proba=row.get("y_proba"),
                sample_indices=row.get("sample_indices"), metadata=row.get("sample_metadata"), weights=row.get("weights"),
                X=row.get("X"), spectra=row.get("spectra"),
            )
            holder._buffer[-1].update(
                id=row["prediction_id"], prediction_id=row["prediction_id"], created_at=row["created_at"],
                chain_id=row["chain_id"], pipeline_id=row["pipeline_id"], workspace_path=str(self.workspace_path),
            )
            if "aggregate_view" in row:
                views.append((holder._buffer[-1], *row["aggregate_view"]))
        for source, view, dataset in views:
            from nirs4all.pipeline.dagml.run_paths import _add_explicit_aggregate_twin

            _add_explicit_aggregate_twin(target, source, dataset["aggregate"], dataset["aggregate_method"] or "mean",
                                          dataset["aggregate_exclude_outliers"])
            derived = target._buffer[-1]
            derived.update(id=view["id"], prediction_id=view["id"], created_at=view["created_at"],
                           chain_id=source["chain_id"], pipeline_id=source["pipeline_id"], workspace_path=str(self.workspace_path))
            if not load_arrays:
                derived.update({**_aggregate_fields(derived, view), "scores": view["scores"], "fold_id": derived["fold_id"]})
        contexts = [run["dataset"] for _, run in self._runs().values() if run["chains"] and _matches(run["dataset"]["name"], dataset_name)]
        target._restore_dataset_contexts(contexts)
