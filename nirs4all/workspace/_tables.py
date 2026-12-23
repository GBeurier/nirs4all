"""SQL and statistics on the metadata of one workspace revision, with the table names of SDK 1.10.0."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from typing import TYPE_CHECKING, Any

import polars as pl

from ._results import list_result_rows

if TYPE_CHECKING:
    from .store import WorkspaceStore

#: Labels of reduced or repeated rows. A run by ``nirs4all.run`` records none of them here.
RELATION_COLUMNS = (
    "prediction_scope", "prediction_level", "evaluation_scope", "reduction_role", "reduction_id", "physical_sample_id",
    "origin_sample_id", "derived_unit_id", "unit_level", "unit_id", "row_id", "sample_influence_weight",
)
PREDICTION_COLUMNS = (
    "prediction_id", "pipeline_id", "chain_id", "dataset_name", "model_name", "model_class", "fold_id", "partition", "val_score",
    "test_score", "train_score", "metric", "task_type", "n_samples", "n_features", "scores", "best_params", "preprocessings",
    "branch_id", "branch_name", "refit_context", "exclusion_count", "exclusion_rate", *RELATION_COLUMNS, "created_at",
)
_LABELS = ("name", "run_id", "pipeline_id", "chain_id")
_SUMMARY = (
    "chain_id", "pipeline_id", "model_class", "model_step_idx", "model_name", "preprocessings", "branch_path", "source_index", "metric",
    "task_type", "best_params", "dataset_name", "cv_val_score", "cv_test_score", "cv_train_score", "cv_fold_count", "cv_scores",
    "final_test_score", "final_train_score", "final_scores", "final_agg_test_score", "final_agg_train_score", "final_agg_scores",
    "relation_replay_manifest", "relation_replay_version", "relation_replay_fingerprint",
)
#: Columns that a table has even without rows. Rows can add more.
_COLUMNS: dict[str, tuple[str, ...]] = {
    "runs": ("run_id", "name", "config", "datasets", "status", "created_at", "completed_at", "summary", "error", "project_id"),
    "pipelines": (
        "pipeline_id", "run_id", "name", "expanded_config", "original_template", "generator_choices", "dataset_name", "dataset_hash",
        "status", "created_at", "completed_at", "best_val", "best_test", "metric", "duration_ms", "error",
    ),
    "chains": (*_SUMMARY, "steps", "fold_strategy", "fold_artifacts", "shared_artifacts", "created_at"),
    "predictions": PREDICTION_COLUMNS,
    "artifacts": ("artifact_id", "artifact_path", "content_hash", "operator_class", "artifact_type", "format", "size_bytes"),
    "logs": ("log_id", "pipeline_id", "step_idx", "operator_class", "event", "duration_ms", "message", "details", "level", "created_at"),
    "projects": ("project_id", "name", "description", "color", "created_at", "updated_at"),
    "conformal_results": (
        "conformal_id", *_LABELS, "prediction_id", "artifact_fingerprint", "result_fingerprint", "target_name", "coverages",
        "artifact_json", "result_json", "metadata", "created_at",
    ),
    "tuning_results": (
        "tuning_id", *_LABELS, "tuning_fingerprint", "result_fingerprint", "engine", "metric", "direction", "best_value", "n_trials",
        "tuning_json", "result_json", "metadata", "created_at",
    ),
    "robustness_results": (
        "robustness_id", *_LABELS, "conformal_id", "prediction_id", "result_fingerprint", "mode", "scenario_count", "slice_by",
        "report_json", "metadata", "created_at",
    ),
    "v_chain_summary": (*_SUMMARY, "run_id", "pipeline_status"),
}
_TIMES = {"created_at", "completed_at", "updated_at"}
# The type name is private to this module, because sqlite3 keeps its converters for the whole process.
_TIME_TYPE = "N4A_TIME"
sqlite3.register_converter(_TIME_TYPE, lambda raw: datetime.fromisoformat(raw.decode()))


def _artifacts(store: WorkspaceStore) -> list[dict[str, Any]]:
    """List each retained model file once. Runs with the same bytes share it."""
    rows = {}
    for entry, run in store._runs().values():
        refit = entry.get("host_refit")
        if refit and run["chains"]:
            digest = refit["sha256"]
            path = store.workspace_path / "objects" / digest
            rows[digest] = {
                "artifact_id": digest, "artifact_path": f"objects/{digest}", "content_hash": digest, "artifact_type": "model",
                "format": refit["codec"], "size_bytes": path.stat().st_size,
            }
    return list(rows.values())


def _rows(store: WorkspaceStore, table: str) -> list[dict[str, Any]]:
    readers = {
        "runs": lambda: store.list_runs(limit=None).to_dicts(),
        "pipelines": lambda: store.list_pipelines().to_dicts(),
        "chains": lambda: store._chain_rows(),
        "predictions": lambda: store.query_predictions().to_dicts(),
        "artifacts": lambda: _artifacts(store),
        "logs": lambda: [{**row, "pipeline_id": chain["pipeline_id"]} for _, _, chain in store._chains() for row in chain.get("logs", [])],
        "projects": lambda: store.list_projects().to_dicts(),
        "conformal_results": lambda: list_result_rows(store.workspace_path, "conformal", limit=-1, offset=0),
        "tuning_results": lambda: list_result_rows(store.workspace_path, "tuning", limit=-1, offset=0),
        "robustness_results": lambda: list_result_rows(store.workspace_path, "robustness", limit=-1, offset=0),
        "v_chain_summary": lambda: store.query_chain_summaries().to_dicts(),
    }
    return readers[table]()


def _cell(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    return json.dumps(value) if isinstance(value, (dict, list)) else value


def query(store: WorkspaceStore, sql: str) -> pl.DataFrame:
    """Run one SQLite statement on an in-memory copy of the tables that it names."""
    with closing(sqlite3.connect(":memory:", detect_types=sqlite3.PARSE_DECLTYPES)) as database:
        for table, names in _COLUMNS.items():
            rows = _rows(store, table) if re.search(rf"\b{table}\b", sql, re.IGNORECASE) else []
            columns = list(dict.fromkeys([*names, *(key for row in rows for key in row)]))
            declared = ", ".join(f'"{name}" {_TIME_TYPE}' if name in _TIMES else f'"{name}"' for name in columns)
            database.execute(f'CREATE TABLE "{table}" ({declared})')
            database.executemany(
                f'INSERT INTO "{table}" VALUES ({", ".join("?" * len(columns))})',
                [[_cell(row.get(name)) for name in columns] for row in rows],
            )
        database.commit()
        database.execute("PRAGMA query_only = ON")
        cursor = database.execute(sql)
        if cursor.description is None:
            return pl.DataFrame()
        selected = [column[0] for column in cursor.description]
        return pl.DataFrame([dict(zip(selected, row, strict=True)) for row in cursor.fetchall()], infer_schema_length=None)


def stats(store: WorkspaceStore) -> dict[str, Any]:
    """Count the rows of each table and the stored prediction arrays."""
    from nirs4all.api._native_prediction import _sdk_payload, standalone_records

    datasets: dict[str, dict[str, int]] = {}
    files: dict[str, int] = {}
    for entry, run in store._runs().values():
        if not run["chains"]:
            continue
        counts = datasets.setdefault(run["dataset"]["name"], {"rows": 0, "bytes": 0})
        counts["rows"] += sum(len(chain["predictions"]) for chain in run["chains"])
        digest = entry["members"]["results/predictions.parquet"]["sha256"]
        if digest not in files:
            files[digest] = (store.workspace_path / "objects" / digest).stat().st_size
            counts["bytes"] += files[digest]
    for record in standalone_records(store):  # Saved without a run, so without an array file.
        datasets.setdefault((_sdk_payload(record) or {}).get("dataset_name") or "", {"rows": 0, "bytes": 0})["rows"] += 1
    return {
        "db_file_bytes": (store.workspace_path / "catalog.sqlite").stat().st_size,
        "tables": {
            "runs": store.list_runs(limit=None).height, "pipelines": store.list_pipelines().height,
            "chains": store.count_chain_summaries(), "predictions": sum(item["rows"] for item in datasets.values()),
            "artifacts": len(_artifacts(store)), "logs": len(_rows(store, "logs")),
        },
        "arrays": {
            "total_files": len(files), "total_rows": sum(item["rows"] for item in datasets.values()),
            "total_bytes": sum(files.values()), "datasets": datasets,
        },
    }
