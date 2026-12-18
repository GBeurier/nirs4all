"""SQLite-backed workspace storage.

Replaces: ManifestManager, SimulationSaver, PipelineWriter,
          PredictionStorage, ArrayRegistry, WorkspaceExporter,
          PredictionResolver/TargetResolver.

All metadata, configs, logs, chains, and predictions are stored in a SQLite
database. Binary artifacts (fitted models, transformers) are stored in a flat
content-addressed directory alongside the database file. Human-readable files
(exported bundles, CSVs, charts) are produced only by explicit export operations.

Workspace layout after migration::

    workspace/
        store.sqlite                    # All structured data
        artifacts/                      # Flat content-addressed binaries
            ab/abc123def456.joblib
        exports/                        # User-triggered exports (on demand)
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import inspect
import io
import json
import logging
import math
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Generator, Mapping
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np
import polars as pl
import yaml

logger = logging.getLogger(__name__)


def _parse_sqlite_timestamp(raw_value: bytes) -> datetime:
    """Parse SQLite ``TIMESTAMP`` values into ``datetime`` objects."""
    text = raw_value.decode("utf-8")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    elif " " in text and "T" not in text:
        text = text.replace(" ", "T", 1)
    return datetime.fromisoformat(text)


sqlite3.register_converter("TIMESTAMP", _parse_sqlite_timestamp)
sqlite3.register_converter("DATETIME", _parse_sqlite_timestamp)

from nirs4all.core.metrics import infer_ascending as _infer_metric_ascending
from nirs4all.pipeline.storage.array_store import ArrayStore
from nirs4all.pipeline.storage.store_queries import (
    CASCADE_DELETE_PIPELINE_LOGS,
    CASCADE_DELETE_RUN_CHAINS,
    CASCADE_DELETE_RUN_LOGS,
    CASCADE_DELETE_RUN_PIPELINES,
    CASCADE_DELETE_RUN_PREDICTIONS,
    COMPLETE_PIPELINE,
    COMPLETE_RUN,
    DECREMENT_ARTIFACT_REF,
    DELETE_CHAIN,
    DELETE_PIPELINE,
    DELETE_PREDICTION,
    DELETE_PROJECT,
    DELETE_RUN,
    FAIL_PIPELINE,
    FAIL_RUN,
    FIND_CACHED_ARTIFACT,
    GC_ARTIFACTS,
    GET_ARTIFACT,
    GET_ARTIFACT_BY_HASH,
    GET_CHAIN,
    GET_CHAINS_FOR_PIPELINE,
    GET_CONFORMAL_RESULT,
    GET_CONFORMAL_RESULT_BY_FINGERPRINT,
    GET_PIPELINE,
    GET_PIPELINE_LOG,
    GET_PREDICTION,
    GET_PROJECT,
    GET_PROJECT_BY_NAME,
    GET_ROBUSTNESS_RESULT,
    GET_ROBUSTNESS_RESULT_BY_FINGERPRINT,
    GET_RUN,
    GET_RUN_LOG_SUMMARY,
    GET_TUNING_RESULT,
    GET_TUNING_RESULT_BY_FINGERPRINT,
    INCREMENT_ARTIFACT_REF,
    INSERT_ARTIFACT,
    INSERT_ARTIFACT_WITH_CACHE_KEY,
    INSERT_CHAIN,
    INSERT_CONFORMAL_RESULT,
    INSERT_LOG,
    INSERT_PIPELINE,
    INSERT_PREDICTION,
    INSERT_PROJECT,
    INSERT_ROBUSTNESS_RESULT,
    INSERT_RUN,
    INSERT_TUNING_RESULT,
    INVALIDATE_DATASET_CACHE,
    LIST_CONFORMAL_RESULTS_BASE,
    LIST_PROJECTS,
    LIST_ROBUSTNESS_RESULTS_BASE,
    LIST_TUNING_RESULTS_BASE,
    SET_RUN_PROJECT,
    UPDATE_ARTIFACT_CACHE_KEY,
    UPDATE_CHAIN_SUMMARY,
    UPDATE_PROJECT,
    build_chain_predictions_query,
    build_chain_summary_count_query,
    build_chain_summary_query,
    build_prediction_query,
    build_top_chains_query,
    build_top_predictions_query,
)
from nirs4all.pipeline.storage.store_schema import SCHEMA_VERSION, create_schema
from nirs4all.pipeline.trace.execution_trace import fold_key_candidates

_MAX_RETRIES = 8
_BASE_DELAY = 0.15

_STUDIO_RUN_DETAIL_RUN_QUERY = (
    "SELECT run_id, name, config, datasets, status, created_at, completed_at, "
    "summary, error, project_id FROM runs WHERE run_id = ?"
)
_STUDIO_RUN_DETAIL_PIPELINES_QUERY = (
    "SELECT pipeline_id, run_id, name, expanded_config, original_template, "
    "generator_choices, dataset_name, dataset_hash, status, created_at, "
    "completed_at, best_val, best_test, metric, duration_ms, error FROM pipelines "
    "WHERE run_id = ? ORDER BY created_at DESC, pipeline_id ASC"
)
_STUDIO_RUN_DETAIL_RUNTIME_COLUMNS = (
    "engine",
    "engine_requested",
    "engine_diagnostics",
    "runtime_manifest",
    "fallback_policy",
    "native_result_refs",
)
_STUDIO_RUN_DETAIL_RUNTIME_JSON_SHAPES: dict[str, type] = {
    "engine_diagnostics": list,
    "runtime_manifest": dict,
    "fallback_policy": dict,
    "native_result_refs": list,
}
_STUDIO_RUN_DETAIL_REFIT_QUERY = (
    "SELECT CASE WHEN EXISTS (SELECT 1 FROM chains AS c JOIN pipelines AS p "
    "ON p.pipeline_id = c.pipeline_id WHERE p.run_id = ? AND "
    "(c.final_test_score IS NOT NULL OR c.final_train_score IS NOT NULL)) "
    "THEN 1 ELSE 0 END AS has_refit"
)
_STUDIO_RUN_DETAIL_LOG_QUERY = (
    "SELECT p.pipeline_id, p.name AS pipeline_name, p.status AS pipeline_status, "
    "COUNT(l.log_id) AS log_count, "
    "COALESCE(SUM(CASE WHEN l.event = 'end' THEN l.duration_ms ELSE 0 END), 0) "
    "AS total_duration_ms, "
    "SUM(CASE WHEN l.level = 'warning' THEN 1 ELSE 0 END) AS warning_count, "
    "SUM(CASE WHEN l.level = 'error' THEN 1 ELSE 0 END) AS error_count "
    "FROM pipelines AS p LEFT JOIN logs AS l ON p.pipeline_id = l.pipeline_id "
    "WHERE p.run_id = ? GROUP BY p.pipeline_id, p.name, p.status, p.created_at "
    "ORDER BY p.created_at ASC, p.pipeline_id ASC"
)


def _jittered_delay(base: float, attempt: int) -> float:
    """Exponential backoff with random jitter to avoid thundering herd."""
    return float(base * (2**attempt) * (0.5 + random.random() * 0.5))


def _consistent_read(func: Callable[..., Any]) -> Callable[..., Any]:
    """Keep provenance validation and ranked reads in one SQLite snapshot."""
    import functools

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self.transaction():
            return func(self, *args, **kwargs)

    return wrapper


def _retry_on_lock(func: Callable[..., Any]) -> Callable[..., Any]:
    """Decorator that retries the wrapped method on SQLite lock errors.

    SQLite uses file-level locks that can conflict when another process
    holds the WAL lock (e.g. a lingering child process from parallel
    execution).  Retries with exponential backoff + jitter, then raises
    the last error.

    The first argument (``self``) must be a :class:`WorkspaceStore`.
    """
    import functools

    @functools.wraps(func)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        last_error: Exception = Exception("SQLite retry exhausted")
        for attempt in range(_MAX_RETRIES + 1):
            try:
                return func(self, *args, **kwargs)
            except sqlite3.OperationalError as e:
                if not any(word in str(e).lower() for word in ("locked", "busy")):
                    raise
                last_error = e
                if attempt < _MAX_RETRIES:
                    delay = _jittered_delay(_BASE_DELAY, attempt)
                    logger.warning(
                        "SQLite lock conflict in %s (attempt %d/%d), retrying in %.2fs: %s",
                        func.__name__,
                        attempt + 1,
                        _MAX_RETRIES,
                        delay,
                        e,
                    )
                    time.sleep(delay)
        logger.error(
            "SQLite lock conflict persisted after %d retries in %s",
            _MAX_RETRIES,
            func.__name__,
        )
        raise last_error

    return wrapper


def _to_json(obj: Any) -> str | None:
    """Serialize *obj* to a JSON string, or return ``None``."""
    if obj is None:
        return None
    return json.dumps(obj, default=str)


def _strict_json_mapping(payload: Mapping[str, Any] | None, label: str) -> dict[str, Any]:
    """Return a strict JSON-native mapping without Python object stringification."""

    if payload is None:
        return {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be a mapping")
    normalized: dict[str, Any] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not key.strip() or key != key.strip() or "\x00" in key:
            raise ValueError(f"{label} keys must be canonical non-empty strings")
        if key in normalized:
            raise ValueError(f"{label} contains duplicate keys")
        normalized[key] = _strict_json_value(value, f"{label}[{key}]")
    return normalized


def _canonical_optional_id(value: Any, label: str) -> str | None:
    """Return a caller-provided workspace id without stringification."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a canonical non-empty string")
    return value


def _strict_json_value(value: Any, label: str) -> Any:
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int | float):
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"{label} must be JSON-native and finite")
        return value
    if isinstance(value, bytes | tuple | set | frozenset):
        raise ValueError(f"{label} must be JSON-native")
    if isinstance(value, Mapping):
        return _strict_json_mapping(value, label)
    if isinstance(value, list):
        return [_strict_json_value(item, f"{label}[{index}]") for index, item in enumerate(value)]
    raise ValueError(f"{label} must be JSON-native")


def _from_json(val: str | None) -> Any:
    """Deserialize a JSON string back to a Python object."""
    if val is None:
        return None
    return json.loads(val)


def _studio_run_detail_json_value(value: Any) -> Any:
    """Normalize one Store-v5 run-detail value to strict JSON output."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _studio_run_detail_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_studio_run_detail_json_value(item) for item in value]
    return value


def _studio_run_detail_parse_json(value: Any, field: str, *, projection: str = "studio_run_detail_v1") -> Any:
    """Parse a stored JSON field or fail closed on malformed Store-v5 data."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{projection} {field} must be stored JSON text or null")
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{projection} {field} contains malformed JSON") from exc
    return _studio_run_detail_json_value(parsed)


def _relation_replay_manifest_payload(value: Any | None) -> dict[str, Any] | None:
    """Normalise an optional RelationReplayManifest-like object for bundle export."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        payload = dict(value)
    elif hasattr(value, "to_dict"):
        payload = value.to_dict()
    else:
        raise TypeError("relation_replay_manifest must be a mapping or expose to_dict().")
    if not isinstance(payload, dict):
        raise TypeError("relation_replay_manifest.to_dict() must return a dict.")
    json.dumps(payload, default=str)
    return payload


def _serialize_artifact(obj: Any, fmt: str) -> bytes:
    """Serialize a Python object to bytes using *fmt* as the strategy."""
    if fmt == "joblib":
        import joblib

        buf = io.BytesIO()
        joblib.dump(obj, buf, compress=3)
        return buf.getvalue()
    import pickle

    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def _deserialize_artifact(data: bytes, fmt: str) -> Any:
    """Deserialize bytes produced by :func:`_serialize_artifact`."""
    if fmt == "joblib":
        import joblib

        return joblib.load(io.BytesIO(data))
    import pickle

    return pickle.loads(data)  # noqa: S301


def _format_to_ext(fmt: str) -> str:
    """Map serialisation format to file extension."""
    return {"joblib": "joblib", "pickle": "pkl", "cloudpickle": "pkl"}.get(fmt, "bin")


def _close_weak_workspace_store(store_ref: weakref.ReferenceType[WorkspaceStore]) -> None:
    """Close a live WorkspaceStore referenced by an atexit callback."""
    store = store_ref()
    if store is not None:
        store.close()


class WorkspaceStore:
    """SQLite-backed workspace storage.

    Central storage facade for all workspace data: runs, pipelines, chains,
    predictions, prediction arrays, artifacts, and structured execution logs.

    Replaces the file-hierarchy storage composed of ManifestManager,
    SimulationSaver, PipelineWriter, PredictionStorage, ArrayRegistry,
    WorkspaceExporter, and PredictionResolver.

    The store manages three on-disk resources:

    * ``store.sqlite`` -- a single SQLite database for relational metadata
      (runs, pipelines, chains, predictions, artifacts, logs).
    * ``arrays/`` -- one Parquet file per dataset containing dense
      prediction arrays (y_true, y_pred, y_proba, etc.) with Zstd
      compression.
    * ``artifacts/`` -- a flat, content-addressed directory for binary
      artifacts (fitted models, transformers, etc.).

    All query methods that return tabular data return ``polars.DataFrame``
    enabling efficient downstream analysis with Polars or conversion to
    pandas/numpy.

    Args:
        workspace_path: Root directory of the workspace.  The database file
            ``store.sqlite`` and the ``artifacts/`` directory are created
            inside this path.

    Example:
        >>> from pathlib import Path
        >>> store = WorkspaceStore(Path("./workspace"))
        >>> run_id = store.begin_run("experiment_1", config={}, datasets=[])
        >>> store.complete_run(run_id, summary={"total_pipelines": 5})
    """

    # Auto-compaction trigger: once this many tombstones are pending after a
    # committed delete, compact_arrays() runs automatically. The threshold
    # amortizes the whole-file Parquet rewrite across many deletes; startup
    # reconciliation reclaims whatever is still pending when a session ends.
    # Class attribute so tests (and power users) can tune it.
    AUTO_COMPACT_TOMBSTONE_THRESHOLD = 64

    def __init__(self, workspace_path: Path, *, read_only: bool = False) -> None:
        self._read_only = read_only
        self._workspace_path = Path(workspace_path)
        if not read_only:
            self._workspace_path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._atexit_callback: Callable[[], None] | None = None

        sqlite_path = self._workspace_path / "store.sqlite"

        # Runtime opens never mutate any legacy workspace format. Detection is
        # read-only; conversion belongs exclusively to nirs4all-tools and must
        # target a distinct output path.
        from nirs4all.workspace.compat import NATIVE_WORKSPACE_FORMAT, ConversionRequired, inspect_workspace_format

        format_info = inspect_workspace_format(self._workspace_path)
        if format_info.format == NATIVE_WORKSPACE_FORMAT:
            raise RuntimeError(format_info.message)
        if format_info.conversion_required:
            raise ConversionRequired(format_info)
        if read_only and not sqlite_path.is_file():
            raise FileNotFoundError(f"WorkspaceStore database not found: {sqlite_path}")

        self._conn: sqlite3.Connection | None = sqlite3.connect(
            f"{sqlite_path.resolve().as_uri()}?mode=ro" if read_only else str(sqlite_path),
            uri=read_only,
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
            isolation_level=None,  # autocommit mode
        )
        self._conn.row_factory = sqlite3.Row
        # NB: journal_mode=WAL is intentionally NOT set here -- create_schema()
        # sets it only AFTER its forward-incompatibility version check, so a
        # too-new workspace is never mutated (WAL writes -wal/-shm sidecars).
        self._conn.execute("PRAGMA busy_timeout=5000")

        # Read-only consumers keep one committed snapshot, including WAL,
        # without migration, reconciliation or changing the journal mode.
        if read_only:
            try:
                self._conn.execute("PRAGMA query_only=ON")
                self._conn.execute("BEGIN")
                version = self._conn.execute("PRAGMA user_version").fetchone()[0]
                if version != SCHEMA_VERSION:
                    raise RuntimeError(f"read-only WorkspaceStore requires schema {SCHEMA_VERSION}, got {version}")
            except Exception:
                self._conn.close()
                self._conn = None
                raise
        else:
            create_schema(self._conn)

        # Ensure artifacts directory exists
        self._artifacts_dir = self._workspace_path / "artifacts"
        if not read_only:
            self._artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Register a weak atexit callback so live stores close before interpreter
        # shutdown without making notebook sessions retain every store ever opened.
        store_ref = weakref.ref(self)
        self._atexit_callback = lambda: _close_weak_workspace_store(store_ref)
        atexit.register(self._atexit_callback)

        # Parquet-backed array storage
        self._array_store = ArrayStore(self._workspace_path, read_only=read_only)

        # Startup reconciliation (gated): pending tombstones signal that a previous
        # session deleted predictions without compacting — or crashed/rolled back
        # between a SQLite write and its tombstone. Apply them through the
        # SQLite-validated path: dead rows' arrays are reclaimed, stale tombstones
        # covering live rows are dropped. The gate is one small JSON read, so opening
        # a clean workspace (the common case) never touches Parquet; the ArrayStore
        # process lock makes the compaction safe against concurrent writers.
        if not read_only and self._array_store.has_pending_tombstones():
            try:
                self.compact_arrays()
            except Exception as exc:
                # On-disk state from a crashed session is untrusted input; never
                # block opening the workspace on a failed reconciliation.
                logger.warning("Startup array reconciliation failed (will retry on next open): %s", exc)

    @classmethod
    def open_readonly(cls, workspace_path: str | Path) -> WorkspaceStore:
        """Open current-schema queries on one read-only SQLite snapshot.

        Close this reader after a request to release its WAL snapshot. No schema
        upgrade, artifact/array directory creation or cleanup occurs. SQLite may
        maintain coordination sidecars; source records and arrays stay unchanged.
        """
        return cls(Path(workspace_path), read_only=True)

    @property
    def workspace_path(self) -> Path:
        """Root directory of the workspace."""
        return self._workspace_path

    @property
    def array_store(self) -> ArrayStore:
        """Parquet-backed array storage."""
        return self._array_store

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_open(self) -> sqlite3.Connection:
        """Return the connection or raise if closed."""
        if self._conn is None:
            raise RuntimeError("WorkspaceStore is closed")
        return self._conn

    def _require_writable(self) -> None:
        if self._read_only:
            raise RuntimeError("WorkspaceStore is read-only")

    def _execute_with_retry(
        self,
        sql: str,
        params: list[object] | None = None,
        *,
        max_retries: int = _MAX_RETRIES,
        base_delay: float = _BASE_DELAY,
    ) -> None:
        """Execute a write statement with retry on transient SQLite lock errors.

        Raises the last ``OperationalError`` after all retries are
        exhausted.

        Args:
            sql: SQL statement to execute.
            params: Query parameters.
            max_retries: Maximum number of retry attempts.
            base_delay: Initial delay in seconds (doubles each retry with jitter).
        """
        self._require_writable()
        with self._lock:
            conn = self._ensure_open()
            last_error: Exception = Exception("SQLite retry exhausted")
            for attempt in range(max_retries + 1):
                try:
                    conn.execute(sql, params or [])
                    return
                except sqlite3.OperationalError as e:
                    if not any(word in str(e).lower() for word in ("locked", "busy")):
                        raise
                    last_error = e
                    if attempt < max_retries:
                        delay = _jittered_delay(base_delay, attempt)
                        logger.warning(
                            "SQLite lock conflict (attempt %d/%d), retrying in %.2fs: %s",
                            attempt + 1,
                            max_retries,
                            delay,
                            e,
                        )
                        time.sleep(delay)
            raise last_error

    def _safe_execute(self, sql: str, params: list[object] | None = None) -> None:
        """Execute a write statement, suppressing SQLite lock errors after retries.

        Used for non-critical operations (logging, error recording) that
        must never crash the pipeline.
        """
        with contextlib.suppress(sqlite3.OperationalError):
            self._execute_with_retry(sql, params)

    def _fetch_one(self, sql: str, params: list[object] | None = None) -> dict | None:
        """Execute *sql* and return the first row as a dict, or ``None``."""
        with self._lock:
            conn = self._ensure_open()
            cursor = conn.execute(sql, params or [])
            row = cursor.fetchone()
            if row is None:
                return None
            return dict(row)

    def _fetch_pl(self, sql: str, params: list[object] | None = None) -> pl.DataFrame:
        """Execute *sql* and return results as a Polars DataFrame."""
        with self._lock:
            conn = self._ensure_open()
            cursor = conn.execute(sql, params or [])
            description = cursor.description
            if description is None:
                return pl.DataFrame()
            columns = [desc[0] for desc in description]
            rows = cursor.fetchall()
            if not rows:
                return pl.DataFrame()
            records = [dict(zip(columns, row, strict=False)) for row in rows]

            # SQLite views can expose columns that stay NULL for many rows before
            # later records introduce their real type (for example the
            # ``final_agg_*`` chain-summary fields). Polars' default schema
            # sampling can then lock those columns to ``Null`` and fail when it
            # encounters a later float/string value, so infer against the full
            # materialized record set here.
            return pl.DataFrame(records, infer_schema_length=None)

    # ------------------------------------------------------------------
    # Context manager / lifecycle
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def transaction(self) -> Generator[None, None, None]:
        """Execute a block inside a single SQLite transaction.

        Batches multiple writes into one ``BEGIN … COMMIT`` to reduce
        lock-contention windows.  Rolls back on any exception.

        Re-entrant: when a transaction is already open (e.g. ``Predictions.flush``
        running inside the orchestrator's ``transaction()`` block), the inner block
        simply joins the enclosing transaction — commit/rollback stay owned by the
        outermost block, and an inner exception propagates so the outer block rolls
        everything back.
        """
        with self._lock:
            conn = self._ensure_open()
            if conn.in_transaction:
                yield
                return
            conn.execute("BEGIN TRANSACTION")
            try:
                yield
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        """Close the database connection and release resources.

        Safe to call multiple times.  After closing, all other methods
        will raise ``RuntimeError``.
        """
        with self._lock:
            if self._atexit_callback is not None:
                callback = self._atexit_callback
                self._atexit_callback = None
                with contextlib.suppress(Exception):
                    atexit.unregister(callback)
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __del__(self) -> None:
        """Safety net: close connection if caller forgot to call :meth:`close`."""
        if sys.is_finalizing():
            return
        with contextlib.suppress(Exception):
            self.close()

    def __enter__(self) -> WorkspaceStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # =====================================================================
    # Run lifecycle
    # =====================================================================

    def begin_run(
        self,
        name: str,
        config: Any,
        datasets: list[dict],
    ) -> str:
        """Create a new run and return its unique identifier.

        A *run* groups one or more pipeline executions that share a common
        configuration and set of target datasets.  The run is created in
        ``"running"`` status.

        Args:
            name: Human-readable name for the run (e.g. ``"protein_sweep"``).
            config: Serialisable run-level configuration (stored as JSON).
                Typically contains cross-validation strategy, metric, and
                global flags.
            datasets: List of dataset metadata dictionaries.  Each entry
                should contain at minimum ``{"name": str, "path": str}``.
                Additional keys (``hash``, ``n_samples``, ``n_features``,
                ``y_stats``) are preserved for provenance tracking.

        Returns:
            A unique run identifier (UUID-based string).
        """
        run_id = str(uuid4())
        self._execute_with_retry(INSERT_RUN, [run_id, name, _to_json(config), _to_json(datasets)])
        return run_id

    def complete_run(self, run_id: str, summary: dict) -> None:
        """Mark a run as successfully completed.

        Updates the run status to ``"completed"`` and stores the provided
        summary (e.g. total pipelines completed, best overall score).

        Args:
            run_id: Identifier returned by :meth:`begin_run`.
            summary: Free-form summary dictionary persisted alongside the
                run record.
        """
        from .target_domain_summary import KEY, _contexts, _document, merge_contexts

        with self._lock:
            connection = self._ensure_open()
            row = connection.execute("SELECT summary FROM runs WHERE run_id=?", [run_id]).fetchone()
            existing = _document(row[0]) if row is not None else {}
            if KEY in existing:
                summary = merge_contexts(summary, _contexts(existing))
            self._execute_with_retry(COMPLETE_RUN, [_to_json(summary), run_id])

    def _publish_target_domain_contexts(self, run_id: str, contexts: dict[str, dict[str, str]]) -> None:
        """Persist native chain contexts in existing Store-v5 run metadata."""
        from .target_domain_summary import _document, merge_contexts

        with self._lock:
            connection = self._ensure_open()
            row = connection.execute("SELECT summary FROM runs WHERE run_id=?", [run_id]).fetchone()
            if row is None:
                raise ValueError("Target-domain contexts require an existing run")
            for chain_id in contexts:
                owner = connection.execute(
                    "SELECT p.run_id FROM chains c JOIN pipelines p ON p.pipeline_id=c.pipeline_id WHERE c.chain_id=?",
                    [chain_id],
                ).fetchone()
                if owner is None or owner[0] != run_id:
                    raise ValueError("Target-domain context chain belongs to a different run")
            summary = merge_contexts(_document(row[0]), contexts)
            self._execute_with_retry("UPDATE runs SET summary=? WHERE run_id=?", [_to_json(summary), run_id])

    def fail_run(self, run_id: str, error: str) -> None:
        """Mark a run as failed.

        Updates the run status to ``"failed"`` and records the error
        message.  Any pipelines still in ``"running"`` status under this
        run should be considered implicitly failed.

        Uses :meth:`_safe_execute` so that a lock conflict in the
        error-handling path never masks the original pipeline error.

        Args:
            run_id: Identifier returned by :meth:`begin_run`.
            error: Human-readable error description or traceback excerpt.
        """
        # FAIL_RUN param order: [error, run_id]
        self._safe_execute(FAIL_RUN, [error, run_id])

    # =====================================================================
    # Pipeline lifecycle
    # =====================================================================

    def begin_pipeline(
        self,
        run_id: str,
        name: str,
        expanded_config: Any,
        generator_choices: list,
        dataset_name: str,
        dataset_hash: str,
        original_template: Any | None = None,
    ) -> str:
        """Register a new pipeline execution under a run.

        A *pipeline* represents a single expanded configuration (after
        generator expansion) executed on a single dataset.

        Args:
            run_id: Parent run identifier.
            name: Pipeline name (e.g. ``"0001_pls_abc123"``).
            expanded_config: The fully expanded pipeline configuration
                (serialisable to JSON).  This is the resolved configuration
                after all ``_or_``, ``_range_``, ``_log_range_``, and
                ``_cartesian_`` generators have been applied.
            original_template: The original authoring-time template before
                generator expansion. Stored as canonical JSON for run reload.
            generator_choices: List of generator choices that produced this
                pipeline.  Each entry is a dict like ``{"_or_": value}``
                or ``{"_range_": 18}``.
            dataset_name: Name of the dataset being processed.
            dataset_hash: Content hash of the dataset at execution time,
                enabling later run-compatibility checks.

        Returns:
            A unique pipeline identifier (UUID-based string).
        """
        pipeline_id = str(uuid4())
        self._execute_with_retry(
            INSERT_PIPELINE,
            [
                pipeline_id,
                run_id,
                name,
                _to_json(expanded_config),
                _to_json(original_template),
                _to_json(generator_choices),
                dataset_name,
                dataset_hash,
            ],
        )
        return pipeline_id

    def complete_pipeline(
        self,
        pipeline_id: str,
        best_val: float,
        best_test: float,
        metric: str,
        duration_ms: int,
    ) -> None:
        """Mark a pipeline execution as successfully completed.

        Args:
            pipeline_id: Identifier returned by :meth:`begin_pipeline`.
            best_val: Best validation score achieved by this pipeline.
            best_test: Corresponding test score for the best validation
                model.
            metric: Name of the metric used for ranking (e.g. ``"rmse"``).
            duration_ms: Total execution time in milliseconds.
        """
        # COMPLETE_PIPELINE param order: [best_val, best_test, metric, duration_ms, pipeline_id]
        self._execute_with_retry(COMPLETE_PIPELINE, [best_val, best_test, metric, duration_ms, pipeline_id])

    def fail_pipeline(self, pipeline_id: str, error: str) -> None:
        """Mark a pipeline execution as failed and roll back its data.

        Predictions, chains, and logs associated with this pipeline are
        removed.  Artifacts whose reference count drops to zero become
        candidates for garbage collection.

        Uses :meth:`_safe_execute` so that a lock conflict in the
        error-handling path never masks the original pipeline error.

        Args:
            pipeline_id: Identifier returned by :meth:`begin_pipeline`.
            error: Human-readable error description.
        """
        try:
            with self._lock:
                self._ensure_open()
                self._decrement_artifact_refs_for_pipeline(pipeline_id)
        except Exception:
            logger.warning("Could not decrement artifact refs for pipeline %s", pipeline_id)
        # FAIL_PIPELINE param order: [error, pipeline_id]
        self._safe_execute(FAIL_PIPELINE, [error, pipeline_id])

    # =====================================================================
    # Chain management
    # =====================================================================

    def save_chain(
        self,
        pipeline_id: str,
        steps: list[dict],
        model_step_idx: int,
        model_class: str,
        preprocessings: str,
        fold_strategy: str,
        fold_artifacts: dict,
        shared_artifacts: dict,
        branch_path: list[int] | None = None,
        source_index: int | None = None,
        dataset_name: str | None = None,
        relation_replay_manifest: Any | None = None,
    ) -> str:
        """Store a preprocessing-to-model chain.

        A *chain* captures the complete, ordered sequence of steps
        (transformers and model) that were executed during training,
        together with references to the fitted artifacts for each fold.
        Chains are the unit of export and replay.

        Args:
            pipeline_id: Parent pipeline identifier.
            steps: Ordered list of step descriptors.  Each dict should
                contain at minimum::

                    {
                        "step_idx": int,
                        "operator_class": str,
                        "params": dict,
                        "artifact_id": str | None,
                        "stateless": bool,
                    }

            model_step_idx: Index (within *steps*) of the model step.
            model_class: Fully qualified class name of the model
                (e.g. ``"sklearn.cross_decomposition.PLSRegression"``).
            preprocessings: Short display string summarising the
                preprocessing chain (e.g. ``"SNV>Detr>MinMax"``).
            fold_strategy: Cross-validation fold strategy identifier
                (e.g. ``"per_fold"`` or ``"shared"``).
            fold_artifacts: Mapping from fold identifier (string) to the
                artifact ID of the model trained on that fold.
                Example: ``{"fold_0": "art_abc123", "fold_1": "art_def456"}``.
            shared_artifacts: Mapping from step index (string) to a list
                of artifact IDs of shared (non-fold-specific) fitted objects.
                Example: ``{"0": ["art_scaler_abc"], "3": ["art_snv", "art_sg"]}``.
            branch_path: For branching pipelines, the path of branch
                indices leading to this chain.  ``None`` for non-branching
                pipelines.
            source_index: For multi-source pipelines, the source index
                this chain belongs to.  ``None`` for single-source
                pipelines.
            dataset_name: Dataset name for this chain.  Resolved from
                the parent pipeline if not provided.
            relation_replay_manifest: Optional heterogeneous-source replay
                manifest.  Stored as JSON together with its version and
                fingerprint for later export and schema inspection.

        Returns:
            A unique chain identifier (UUID-based string).
        """
        relation_payload = _relation_replay_manifest_payload(relation_replay_manifest)
        relation_version = relation_payload.get("version") if relation_payload is not None else None
        relation_fingerprint = relation_payload.get("fingerprint") if relation_payload is not None else None
        with self._lock:
            conn = self._ensure_open()
            chain_id = str(uuid4())
            # Resolve dataset_name from parent pipeline if not provided
            if dataset_name is None:
                row = conn.execute(
                    "SELECT dataset_name FROM pipelines WHERE pipeline_id = ?",
                    [pipeline_id],
                ).fetchone()
                if row is not None:
                    dataset_name = row[0]
        self._execute_with_retry(
            INSERT_CHAIN,
            [
                chain_id,
                pipeline_id,
                _to_json(steps),
                model_step_idx,
                model_class,
                preprocessings,
                fold_strategy,
                _to_json(fold_artifacts),
                _to_json(shared_artifacts),
                _to_json(branch_path),
                source_index,
                dataset_name,
                _to_json(relation_payload),
                relation_version,
                relation_fingerprint,
            ],
        )
        return chain_id

    def get_chain(self, chain_id: str) -> dict | None:
        """Retrieve a chain by its identifier.

        Returns:
            A dictionary containing all chain fields (steps, model_step_idx,
            fold_artifacts, shared_artifacts, etc.), or ``None`` if the
            chain does not exist.
        """
        row = self._fetch_one(GET_CHAIN, [chain_id])
        if row is None:
            return None
        # Deserialize JSON fields
        for field in ("steps", "fold_artifacts", "shared_artifacts", "branch_path", "relation_replay_manifest"):
            row[field] = _from_json(row[field])
        return row

    def get_chains_for_pipeline(self, pipeline_id: str) -> pl.DataFrame:
        """List all chains belonging to a pipeline.

        Returns:
            A :class:`polars.DataFrame` with one row per chain, including
            columns for ``chain_id``, ``model_class``, ``preprocessings``,
            ``branch_path``, and ``source_index``.
        """
        return self._fetch_pl(GET_CHAINS_FOR_PIPELINE, [pipeline_id])

    # =====================================================================
    # Conformal calibration result management
    # =====================================================================

    def save_conformal_result(
        self,
        result: Any,
        *,
        name: str = "",
        run_id: str | None = None,
        pipeline_id: str | None = None,
        chain_id: str | None = None,
        prediction_id: str | None = None,
        conformal_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Persist a verified conformal calibration result in the workspace.

        Args:
            result: A ``CalibratedRunResult`` instance.
            name: Optional human-readable label.
            run_id: Optional owning run id.
            pipeline_id: Optional owning pipeline id.
            chain_id: Optional source chain id.
            prediction_id: Optional source prediction id.
            conformal_id: Optional caller-provided identifier; generated when omitted.
            metadata: Optional strict JSON-native workspace metadata.

        Returns:
            The stored conformal result identifier.
        """

        from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult

        if not isinstance(result, CalibratedRunResult):
            raise TypeError("save_conformal_result expects a CalibratedRunResult")
        canonical_conformal_id = _canonical_optional_id(conformal_id, "save_conformal_result.conformal_id")
        canonical_run_id = _canonical_optional_id(run_id, "save_conformal_result.run_id")
        canonical_pipeline_id = _canonical_optional_id(pipeline_id, "save_conformal_result.pipeline_id")
        canonical_chain_id = _canonical_optional_id(chain_id, "save_conformal_result.chain_id")
        canonical_prediction_id = _canonical_optional_id(prediction_id, "save_conformal_result.prediction_id")
        cid = canonical_conformal_id if canonical_conformal_id is not None else str(uuid4())
        coverages = list(result.prediction.coverages)
        payload_metadata = _strict_json_mapping(metadata, "save_conformal_result.metadata")
        self._execute_with_retry(
            INSERT_CONFORMAL_RESULT,
            [
                cid,
                name,
                canonical_run_id,
                canonical_pipeline_id,
                canonical_chain_id,
                canonical_prediction_id,
                result.artifact.fingerprint,
                result.fingerprint,
                result.artifact.target_name,
                _to_json(coverages),
                result.artifact.to_json(indent=None),
                result.to_json(indent=None),
                _to_json(payload_metadata),
            ],
        )
        return cid

    def load_conformal_result(self, conformal_id_or_fingerprint: str) -> Any:
        """Load and verify a conformal result by workspace id or result fingerprint."""

        from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult

        row = self._fetch_one(GET_CONFORMAL_RESULT, [conformal_id_or_fingerprint])
        if row is None:
            row = self._fetch_one(GET_CONFORMAL_RESULT_BY_FINGERPRINT, [conformal_id_or_fingerprint])
        if row is None:
            raise KeyError(f"conformal result not found: {conformal_id_or_fingerprint}")
        result = CalibratedRunResult.from_json(row["result_json"])
        if result.fingerprint != row["result_fingerprint"]:
            raise ValueError("workspace conformal result fingerprint mismatch")
        if result.artifact.fingerprint != row["artifact_fingerprint"]:
            raise ValueError("workspace conformal artifact fingerprint mismatch")
        return result

    def list_conformal_results(self, *, limit: int = 100, offset: int = 0) -> pl.DataFrame:
        """List persisted conformal calibration results."""

        sql = f"{LIST_CONFORMAL_RESULTS_BASE} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        return self._fetch_pl(sql, [limit, offset])

    # =====================================================================
    # Robustness report management
    # =====================================================================

    def save_robustness_result(
        self,
        report: Any,
        *,
        name: str = "",
        run_id: str | None = None,
        pipeline_id: str | None = None,
        chain_id: str | None = None,
        conformal_id: str | None = None,
        prediction_id: str | None = None,
        robustness_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Persist a verified robustness/generalization report in the workspace."""

        from nirs4all.api.robustness import RobustnessReport

        if not isinstance(report, RobustnessReport):
            raise TypeError("save_robustness_result expects a RobustnessReport")
        canonical_robustness_id = _canonical_optional_id(robustness_id, "save_robustness_result.robustness_id")
        canonical_run_id = _canonical_optional_id(run_id, "save_robustness_result.run_id")
        canonical_pipeline_id = _canonical_optional_id(pipeline_id, "save_robustness_result.pipeline_id")
        canonical_chain_id = _canonical_optional_id(chain_id, "save_robustness_result.chain_id")
        canonical_conformal_id = _canonical_optional_id(conformal_id, "save_robustness_result.conformal_id")
        canonical_prediction_id = _canonical_optional_id(prediction_id, "save_robustness_result.prediction_id")
        rid = canonical_robustness_id if canonical_robustness_id is not None else str(uuid4())
        payload_metadata = _strict_json_mapping(metadata, "save_robustness_result.metadata")
        self._execute_with_retry(
            INSERT_ROBUSTNESS_RESULT,
            [
                rid,
                name,
                canonical_run_id,
                canonical_pipeline_id,
                canonical_chain_id,
                canonical_conformal_id,
                canonical_prediction_id,
                report.fingerprint,
                report.mode,
                len(report.scenarios),
                _to_json(list(report.slice_by)),
                report.to_json(indent=None),
                _to_json(payload_metadata),
            ],
        )
        return rid

    def load_robustness_result(self, robustness_id_or_fingerprint: str) -> Any:
        """Load and verify a robustness report by workspace id or fingerprint."""

        from nirs4all.api.robustness import RobustnessReport

        row = self._fetch_one(GET_ROBUSTNESS_RESULT, [robustness_id_or_fingerprint])
        if row is None:
            row = self._fetch_one(GET_ROBUSTNESS_RESULT_BY_FINGERPRINT, [robustness_id_or_fingerprint])
        if row is None:
            raise KeyError(f"robustness report not found: {robustness_id_or_fingerprint}")
        report = RobustnessReport.from_json(row["report_json"])
        if report.fingerprint != row["result_fingerprint"]:
            raise ValueError("workspace robustness report fingerprint mismatch")
        if report.mode != row["mode"]:
            raise ValueError("workspace robustness report mode mismatch")
        if len(report.scenarios) != row["scenario_count"]:
            raise ValueError("workspace robustness report scenario count mismatch")
        return report

    def list_robustness_results(self, *, limit: int = 100, offset: int = 0) -> pl.DataFrame:
        """List persisted robustness/generalization reports."""

        sql = f"{LIST_ROBUSTNESS_RESULTS_BASE} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        return self._fetch_pl(sql, [limit, offset])

    # =====================================================================
    # Native tuning result management
    # =====================================================================

    def save_tuning_result(
        self,
        result: Any,
        *,
        name: str = "",
        run_id: str | None = None,
        pipeline_id: str | None = None,
        chain_id: str | None = None,
        tuning_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Persist a verified native tuning result in the workspace.

        Args:
            result: A ``TuningResult`` instance.
            name: Optional human-readable label.
            run_id: Optional owning run id.
            pipeline_id: Optional owning pipeline id.
            chain_id: Optional terminal/winner chain id.
            tuning_id: Optional caller-provided identifier; generated when omitted.
            metadata: Optional strict JSON-native workspace metadata.

        Returns:
            The stored tuning result identifier.
        """

        from nirs4all.pipeline.dagml.tuning_contracts import TuningResult

        if not isinstance(result, TuningResult):
            raise TypeError("save_tuning_result expects a TuningResult")
        canonical_tuning_id = _canonical_optional_id(tuning_id, "save_tuning_result.tuning_id")
        canonical_run_id = _canonical_optional_id(run_id, "save_tuning_result.run_id")
        canonical_pipeline_id = _canonical_optional_id(pipeline_id, "save_tuning_result.pipeline_id")
        canonical_chain_id = _canonical_optional_id(chain_id, "save_tuning_result.chain_id")
        tid = canonical_tuning_id if canonical_tuning_id is not None else str(uuid4())
        payload_metadata = _strict_json_mapping(metadata, "save_tuning_result.metadata")
        self._execute_with_retry(
            INSERT_TUNING_RESULT,
            [
                tid,
                name,
                canonical_run_id,
                canonical_pipeline_id,
                canonical_chain_id,
                result.tuning.fingerprint,
                result.fingerprint,
                result.tuning.engine,
                result.tuning.metric,
                result.tuning.direction,
                result.best_value,
                result.n_trials,
                _to_json(result.tuning.to_dict() | {"fingerprint": result.tuning.fingerprint}),
                result.to_json(indent=None),
                _to_json(payload_metadata),
            ],
        )
        return tid

    def load_tuning_result(self, tuning_id_or_fingerprint: str) -> Any:
        """Load and verify a native tuning result by workspace id or result fingerprint."""

        from nirs4all.pipeline.dagml.tuning_contracts import TuningResult

        row = self._fetch_one(GET_TUNING_RESULT, [tuning_id_or_fingerprint])
        if row is None:
            row = self._fetch_one(GET_TUNING_RESULT_BY_FINGERPRINT, [tuning_id_or_fingerprint])
        if row is None:
            raise KeyError(f"tuning result not found: {tuning_id_or_fingerprint}")
        result = TuningResult.from_json(row["result_json"])
        if result.fingerprint != row["result_fingerprint"]:
            raise ValueError("workspace tuning result fingerprint mismatch")
        if result.tuning.fingerprint != row["tuning_fingerprint"]:
            raise ValueError("workspace tuning contract fingerprint mismatch")
        return result

    def list_tuning_results(self, *, limit: int = 100, offset: int = 0) -> pl.DataFrame:
        """List persisted native tuning results."""

        sql = f"{LIST_TUNING_RESULTS_BASE} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        return self._fetch_pl(sql, [limit, offset])

    @_retry_on_lock
    def update_chain_summary(self, chain_id: str) -> None:
        """Recompute and store CV/final summary on the chain record.

        Reads all predictions for the given chain, computes averaged
        CV scores and multi-metric averages, extracts final/refit
        scores, and persists the summary columns on the ``chains`` table.

        This method is called automatically after predictions are flushed
        to ensure chain summary data is always up to date.

        Args:
            chain_id: The chain identifier to update.
        """
        with self._lock:
            conn = self._ensure_open()
            from .target_domain_summary import chain_contexts, copy_macro_summary

            if chain_contexts(conn, [chain_id]).get(chain_id) is not None:
                copy_macro_summary(conn, chain_id)
                return

            # --- CV averages ---
            cv_row = conn.execute(
                "SELECT "
                "  AVG(val_score) AS avg_val, "
                "  AVG(test_score) AS avg_test, "
                "  AVG(train_score) AS avg_train, "
                "  COUNT(DISTINCT NULLIF(fold_id, '')) AS fold_count "
                "FROM predictions "
                "WHERE chain_id = ? AND refit_context IS NULL "
                "  AND SUBSTR(fold_id, -4) != '_agg' AND fold_id NOT IN ('avg', 'w_avg')",
                [chain_id],
            ).fetchone()

            avg_val = cv_row[0] if cv_row else None
            avg_test = cv_row[1] if cv_row else None
            avg_train = cv_row[2] if cv_row else None
            fold_count = cv_row[3] if cv_row else 0

            representative_row = conn.execute(
                "SELECT model_name, metric, task_type FROM predictions WHERE chain_id = ? AND refit_context IS NULL ORDER BY created_at ASC, prediction_id ASC LIMIT 1",
                [chain_id],
            ).fetchone()
            if representative_row is None:
                representative_row = conn.execute(
                    "SELECT model_name, metric, task_type FROM predictions WHERE chain_id = ? ORDER BY created_at ASC, prediction_id ASC LIMIT 1",
                    [chain_id],
                ).fetchone()

            model_name = representative_row[0] if representative_row else None
            metric = representative_row[1] if representative_row else None
            task_type = representative_row[2] if representative_row else None

            best_params_row = conn.execute(
                "SELECT best_params FROM predictions WHERE chain_id = ? AND refit_context IS NULL   AND best_params IS NOT NULL AND best_params != '{}' ORDER BY created_at ASC, prediction_id ASC LIMIT 1",
                [chain_id],
            ).fetchone()
            if best_params_row is None:
                best_params_row = conn.execute(
                    "SELECT best_params FROM predictions WHERE chain_id = ?   AND best_params IS NOT NULL AND best_params != '{}' ORDER BY created_at ASC, prediction_id ASC LIMIT 1",
                    [chain_id],
                ).fetchone()
            best_params = best_params_row[0] if best_params_row else None

            # --- CV multi-metric averages (cv_scores JSON) ---
            cv_scores_json: str | None = None
            cv_metrics_rows = conn.execute(
                "SELECT partition, scores FROM predictions WHERE chain_id = ? AND refit_context IS NULL AND partition IN ('train', 'val', 'test') AND SUBSTR(fold_id, -4) != '_agg' AND fold_id NOT IN ('avg', 'w_avg')",
                [chain_id],
            ).fetchall()
            if cv_metrics_rows:
                import json as _json

                partition_scores: dict[str, dict[str, list[float]]] = {}
                for partition, scores_raw in cv_metrics_rows:
                    if not scores_raw:
                        continue
                    scores = _json.loads(scores_raw) if isinstance(scores_raw, str) else scores_raw
                    if not isinstance(scores, dict):
                        continue
                    inner = scores.get(partition, scores)
                    if not isinstance(inner, dict):
                        continue
                    if partition not in partition_scores:
                        partition_scores[partition] = {}
                    for metric_name, val in inner.items():
                        if isinstance(val, (int, float)):
                            partition_scores[partition].setdefault(metric_name, []).append(float(val))

                averaged: dict[str, dict[str, float]] = {}
                for part, metrics in partition_scores.items():
                    averaged[part] = {m: round(sum(vs) / len(vs), 6) for m, vs in metrics.items() if vs}
                if averaged:
                    cv_scores_json = _json.dumps(averaged)

            # --- Final/refit scores ---
            final_row = conn.execute(
                "SELECT test_score, train_score, scores, partition FROM predictions WHERE chain_id = ? AND refit_context IS NOT NULL AND fold_id = 'final' AND partition IN ('test', 'train') ORDER BY CASE partition WHEN 'test' THEN 0 ELSE 1 END, created_at ASC, prediction_id ASC LIMIT 1",
                [chain_id],
            ).fetchone()

            final_test = final_row[0] if final_row and final_row[3] == "test" else None
            final_train = final_row[1] if final_row else None
            final_scores_json = final_row[2] if final_row else None

            # --- Repetition-aggregated refit scores (fold_id='final_agg') ---
            final_agg_row = conn.execute(
                "SELECT test_score, train_score, scores FROM predictions WHERE chain_id = ? AND fold_id = 'final_agg' AND partition = 'test' ORDER BY created_at ASC, prediction_id ASC LIMIT 1",
                [chain_id],
            ).fetchone()
            final_agg_test = final_agg_row[0] if final_agg_row else None
            final_agg_train = final_agg_row[1] if final_agg_row else None
            final_agg_scores_json = final_agg_row[2] if final_agg_row else None

            conn.execute(
                UPDATE_CHAIN_SUMMARY,
                [
                    model_name,
                    metric,
                    task_type,
                    best_params,
                    avg_val,
                    avg_test,
                    avg_train,
                    fold_count or 0,
                    cv_scores_json,
                    final_test,
                    final_train,
                    final_scores_json,
                    final_agg_test,
                    final_agg_train,
                    final_agg_scores_json,
                    chain_id,
                ],
            )

    def _bulk_chain_setup_temp_table(self, conn: sqlite3.Connection, chain_ids: list[str]) -> None:
        """Create/clear the ``_bulk_chain_ids`` temp table and load *chain_ids*.

        Runs on the caller-provided connection inside the caller's lock; does
        not open a new connection.
        """
        # Create a temp table with the chain IDs to update
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS _bulk_chain_ids (chain_id TEXT)")
        conn.execute("DELETE FROM _bulk_chain_ids")
        conn.executemany(
            "INSERT INTO _bulk_chain_ids VALUES (?)",
            [(cid,) for cid in chain_ids],
        )

    def _bulk_chain_update_scalar_fields(self, conn: sqlite3.Connection) -> None:
        """Issue the bulk scalar summary ``UPDATE chains`` for the temp table set.

        Runs on the caller-provided connection inside the caller's lock; does
        not open a new connection.
        """
        # --- Bulk scalar summary fields ---
        conn.execute("""
            UPDATE chains SET
                model_name = COALESCE(
                    chains.model_name,
                    (
                        SELECT p.model_name
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                          AND p.refit_context IS NULL
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    ),
                    (
                        SELECT p.model_name
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    )
                ),
                metric = COALESCE(
                    chains.metric,
                    (
                        SELECT p.metric
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                          AND p.refit_context IS NULL
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    ),
                    (
                        SELECT p.metric
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    )
                ),
                task_type = COALESCE(
                    chains.task_type,
                    (
                        SELECT p.task_type
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                          AND p.refit_context IS NULL
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    ),
                    (
                        SELECT p.task_type
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    )
                ),
                best_params = COALESCE(
                    chains.best_params,
                    (
                        SELECT p.best_params
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                          AND p.refit_context IS NULL
                          AND p.best_params IS NOT NULL
                          AND p.best_params != '{}'
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    ),
                    (
                        SELECT p.best_params
                        FROM predictions p
                        WHERE p.chain_id = chains.chain_id
                          AND p.best_params IS NOT NULL
                          AND p.best_params != '{}'
                        ORDER BY p.created_at ASC, p.prediction_id ASC
                        LIMIT 1
                    )
                ),
                cv_val_score = (
                    SELECT AVG(p.val_score)
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.refit_context IS NULL
                      AND SUBSTR(p.fold_id, -4) != '_agg'
                      AND p.fold_id NOT IN ('avg', 'w_avg')
                ),
                cv_test_score = (
                    SELECT AVG(p.test_score)
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.refit_context IS NULL
                      AND SUBSTR(p.fold_id, -4) != '_agg'
                      AND p.fold_id NOT IN ('avg', 'w_avg')
                ),
                cv_train_score = (
                    SELECT AVG(p.train_score)
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.refit_context IS NULL
                      AND SUBSTR(p.fold_id, -4) != '_agg'
                      AND p.fold_id NOT IN ('avg', 'w_avg')
                ),
                cv_fold_count = COALESCE((
                    SELECT COUNT(DISTINCT NULLIF(p.fold_id, ''))
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.refit_context IS NULL
                      AND SUBSTR(p.fold_id, -4) != '_agg'
                      AND p.fold_id NOT IN ('avg', 'w_avg')
                ), 0),
                final_test_score = (
                    SELECT p.test_score
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.refit_context IS NOT NULL
                      AND p.fold_id = 'final'
                      AND p.partition = 'test'
                    ORDER BY p.created_at ASC, p.prediction_id ASC
                    LIMIT 1
                ),
                final_train_score = (
                    SELECT p.train_score
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.refit_context IS NOT NULL
                      AND p.fold_id = 'final'
                      AND p.partition IN ('test', 'train')
                    ORDER BY CASE p.partition WHEN 'test' THEN 0 ELSE 1 END, p.created_at ASC, p.prediction_id ASC
                    LIMIT 1
                ),
                final_scores = (
                    SELECT p.scores
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.refit_context IS NOT NULL
                      AND p.fold_id = 'final'
                      AND p.partition IN ('test', 'train')
                    ORDER BY CASE p.partition WHEN 'test' THEN 0 ELSE 1 END, p.created_at ASC, p.prediction_id ASC
                    LIMIT 1
                ),
                final_agg_test_score = (
                    SELECT p.test_score
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.fold_id = 'final_agg'
                      AND p.partition = 'test'
                    ORDER BY p.created_at ASC, p.prediction_id ASC
                    LIMIT 1
                ),
                final_agg_train_score = (
                    SELECT p.train_score
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.fold_id = 'final_agg'
                      AND p.partition = 'test'
                    ORDER BY p.created_at ASC, p.prediction_id ASC
                    LIMIT 1
                ),
                final_agg_scores = (
                    SELECT p.scores
                    FROM predictions p
                    WHERE p.chain_id = chains.chain_id
                      AND p.fold_id = 'final_agg'
                      AND p.partition = 'test'
                    ORDER BY p.created_at ASC, p.prediction_id ASC
                    LIMIT 1
                )
            WHERE chains.chain_id IN (SELECT chain_id FROM _bulk_chain_ids)
        """)

    def _bulk_chain_update_cv_scores(self, conn: sqlite3.Connection) -> None:
        """Compute averaged multi-metric ``cv_scores`` JSON and update each chain.

        Runs on the caller-provided connection inside the caller's lock; does
        not open a new connection.
        """
        # --- Bulk cv_scores (averaged multi-metric JSON) ---
        # SQLite JSON aggregation is limited, so we use a single
        # query to fetch all rows and compute in Python once.
        import json as _json

        rows = conn.execute(
            "SELECT chain_id, partition, scores FROM predictions WHERE refit_context IS NULL AND partition IN ('train', 'val', 'test') AND SUBSTR(fold_id, -4) != '_agg' AND fold_id NOT IN ('avg', 'w_avg') AND chain_id IN (SELECT chain_id FROM _bulk_chain_ids)",
        ).fetchall()

        if rows:
            per_chain: dict[str, dict[str, dict[str, list[float]]]] = {}
            for chain_id, partition, scores_raw in rows:
                if not scores_raw:
                    continue
                scores = _json.loads(scores_raw) if isinstance(scores_raw, str) else scores_raw
                if not isinstance(scores, dict):
                    continue
                inner = scores.get(partition, scores)
                if not isinstance(inner, dict):
                    continue
                chain_data = per_chain.setdefault(chain_id, {})
                part_data = chain_data.setdefault(partition, {})
                for metric_name, val in inner.items():
                    if isinstance(val, (int, float)):
                        part_data.setdefault(metric_name, []).append(float(val))

            for chain_id, partition_scores in per_chain.items():
                averaged: dict[str, dict[str, float]] = {}
                for part, metrics in partition_scores.items():
                    averaged[part] = {m: round(sum(vs) / len(vs), 6) for m, vs in metrics.items() if vs}
                if averaged:
                    conn.execute(
                        "UPDATE chains SET cv_scores = ? WHERE chain_id = ?",
                        [_json.dumps(averaged), chain_id],
                    )

    @_retry_on_lock
    def bulk_update_chain_summaries(self, chain_ids: list[str]) -> None:
        """Recompute CV/final summary for multiple chains in bulk SQL.

        Uses set-based aggregation instead of per-chain queries,
        reducing round-trips from ``4 x N`` to ``4`` total.

        Args:
            chain_ids: List of chain identifiers to update.
        """
        if not chain_ids:
            return

        with self._lock:
            conn = self._ensure_open()
            from .target_domain_summary import chain_contexts, copy_macro_summary

            contexts = chain_contexts(conn, chain_ids)
            ordinary = [chain_id for chain_id in chain_ids if contexts.get(chain_id) is None]
            if ordinary:
                self._bulk_chain_setup_temp_table(conn, ordinary)
                self._bulk_chain_update_scalar_fields(conn)
                self._bulk_chain_update_cv_scores(conn)
                conn.execute("DROP TABLE IF EXISTS _bulk_chain_ids")
            for chain_id, context in contexts.items():
                if context is not None:
                    copy_macro_summary(conn, chain_id)

    # =====================================================================
    # Prediction storage
    # =====================================================================

    @_retry_on_lock
    def save_prediction(
        self,
        pipeline_id: str,
        chain_id: str,
        dataset_name: str,
        model_name: str,
        model_class: str,
        fold_id: str,
        partition: str,
        val_score: float | None,
        test_score: float | None,
        train_score: float | None,
        metric: str,
        task_type: str,
        n_samples: int,
        n_features: int,
        scores: dict,
        best_params: dict,
        branch_id: int | None,
        branch_name: str | None,
        exclusion_count: int,
        exclusion_rate: float,
        preprocessings: str = "",
        prediction_id: str | None = None,
        refit_context: str | None = None,
        prediction_scope: str | None = None,
        prediction_level: str | None = None,
        evaluation_scope: str | None = None,
        reduction_role: str | None = None,
        reduction_id: str | None = None,
        physical_sample_id: str | None = None,
        origin_sample_id: str | None = None,
        derived_unit_id: str | None = None,
        unit_level: str | None = None,
        unit_id: str | None = None,
        row_id: str | None = None,
        sample_influence_weight: float | None = None,
    ) -> str:
        """Store a single prediction record.

        A prediction captures the result of evaluating one model on one
        fold/partition combination: the scalar scores, the model identity,
        the preprocessing summary, and links back to the pipeline and chain
        that produced it.

        Arrays (y_true, y_pred, etc.) are stored separately via
        :attr:`array_store`.

        Args:
            pipeline_id: Parent pipeline identifier.
            chain_id: Chain that produced this prediction.
            dataset_name: Name of the dataset.
            model_name: Short model name (e.g. ``"PLSRegression"``).
            model_class: Fully qualified model class name.
            fold_id: Fold identifier (e.g. ``"fold_0"``, ``"avg"``,
                ``"final"`` for refit).
            partition: Data partition (``"train"``, ``"val"``, ``"test"``).
            val_score: Validation score (primary ranking metric). None for refit entries.
            test_score: Test score (for reporting). None if not available.
            train_score: Training score (for overfitting diagnostics). None if not available.
            metric: Name of the metric (e.g. ``"rmse"``, ``"r2"``).
            task_type: ``"regression"`` or ``"classification"``.
            n_samples: Number of samples in this partition.
            n_features: Number of features (wavelengths).
            scores: Nested dict of all computed scores per partition.
                Example: ``{"val": {"rmse": 0.12, "r2": 0.95}, ...}``.
            best_params: Best hyperparameters found (if tuning was used).
            branch_id: Branch index (0-based) or ``None``.
            branch_name: Human-readable branch name or ``None``.
            exclusion_count: Number of samples excluded by outlier filters.
            exclusion_rate: Fraction of samples excluded (0.0 -- 1.0).
            preprocessings: Short display string for the preprocessing
                chain applied before this model.
            prediction_id: Optional explicit prediction ID.
            refit_context: Refit context label. ``None`` for CV entries,
                ``"standalone"`` for standalone refit,
                ``"stacking"`` for stacking-context refit.
            prediction_scope: Prediction scope such as ``"raw"`` or
                ``"reduced"`` for heterogeneous-source evaluations.
            prediction_level: Level represented by the prediction row.
            evaluation_scope: Evaluation scope used by reducers/metrics.
            reduction_role: Role of this row in a reduction workflow.
            reduction_id: Identifier of the reduction plan that produced
                this row, when applicable.
            physical_sample_id: Physical sample identifier before
                representation/reduction.
            origin_sample_id: Source sample identifier carried through
                relation materialization.
            derived_unit_id: Derived unit identifier after expansion or
                aggregation.
            unit_level: Level namespace for ``unit_id``.
            unit_id: Evaluation unit identifier.
            row_id: Stable row identifier from the materialized relation.
            sample_influence_weight: Optional sample influence weight used
                during fit/evaluation.

        Returns:
            A unique prediction identifier (UUID-based string).
        """
        prediction_id = _canonical_optional_id(prediction_id, "save_prediction.prediction_id")
        with self._lock:
            conn = self._ensure_open()

            # Natural-key lookup includes branch_id to distinguish
            # predictions from different branches with the same model name.
            if branch_id is not None:
                existing = conn.execute(
                    "SELECT prediction_id FROM predictions WHERE pipeline_id = ? AND chain_id = ? AND fold_id = ? AND partition = ? AND model_name = ? AND branch_id = ? LIMIT 1",
                    [pipeline_id, chain_id, fold_id, partition, model_name, branch_id],
                ).fetchone()
            else:
                existing = conn.execute(
                    "SELECT prediction_id FROM predictions WHERE pipeline_id = ? AND chain_id = ? AND fold_id = ? AND partition = ? AND model_name = ? AND branch_id IS NULL LIMIT 1",
                    [pipeline_id, chain_id, fold_id, partition, model_name],
                ).fetchone()

            if existing is not None:
                # Upsert: delete old row and re-insert. SQLite delete first, then
                # tombstone — a crash in between can only orphan arrays (harmless:
                # reads resolve through SQLite), never leave a live row whose arrays
                # a later compaction would remove.
                prediction_id = str(existing[0])
                conn.execute(DELETE_PREDICTION, [prediction_id])
                self._array_store.delete_batch({prediction_id})
            elif prediction_id is not None:
                # Explicit prediction_id provided — guard against PK collision
                # from a different natural key (e.g. different chain/branch).
                pk_existing = conn.execute(
                    "SELECT 1 FROM predictions WHERE prediction_id = ?",
                    [prediction_id],
                ).fetchone()
                if pk_existing is not None:
                    conn.execute(DELETE_PREDICTION, [prediction_id])
                    self._array_store.delete_batch({prediction_id})

            if prediction_id is None:
                prediction_id = str(uuid4())

            conn.execute(
                INSERT_PREDICTION,
                [
                    prediction_id,
                    pipeline_id,
                    chain_id,
                    dataset_name,
                    model_name,
                    model_class,
                    fold_id,
                    partition,
                    val_score,
                    test_score,
                    train_score,
                    metric,
                    task_type,
                    n_samples,
                    n_features,
                    _to_json(scores),
                    _to_json(best_params),
                    preprocessings,
                    branch_id,
                    branch_name,
                    exclusion_count,
                    exclusion_rate,
                    refit_context,
                    prediction_scope,
                    prediction_level,
                    evaluation_scope,
                    reduction_role,
                    reduction_id,
                    physical_sample_id,
                    origin_sample_id,
                    derived_unit_id,
                    unit_level,
                    unit_id,
                    row_id,
                    sample_influence_weight,
                ],
            )
            return prediction_id

    # =====================================================================
    # Artifact storage
    # =====================================================================

    @_retry_on_lock
    def save_artifact(
        self,
        obj: Any,
        operator_class: str,
        artifact_type: str,
        format: str,
    ) -> str:
        """Persist a binary artifact (fitted model or transformer).

        The object is serialised to disk in the ``artifacts/`` directory
        using content-addressed storage.  If an identical artifact already
        exists (same content hash), the existing entry is reused and its
        reference count incremented.

        Args:
            obj: The Python object to persist (e.g. a fitted
                ``sklearn.preprocessing.StandardScaler``).
            operator_class: Fully qualified class name of the operator
                that produced this artifact.
            artifact_type: Category label (``"model"``, ``"transformer"``,
                ``"scaler"``, etc.).
            format: Serialisation format hint (``"joblib"``,
                ``"cloudpickle"``, ``"keras_h5"``, etc.).

        Returns:
            A unique artifact identifier.  If the content already existed,
            the *same* identifier is returned (content-addressed
            deduplication).
        """
        self._require_writable()
        # Serialize outside the lock (CPU-bound, no DB access)
        data = _serialize_artifact(obj, format)
        content_hash = hashlib.sha256(data).hexdigest()

        with self._lock:
            conn = self._ensure_open()

            # Check for existing artifact with same hash
            existing = self._fetch_one(GET_ARTIFACT_BY_HASH, [content_hash])
            if existing is not None:
                conn.execute(INCREMENT_ARTIFACT_REF, [existing["artifact_id"]])
                return str(existing["artifact_id"])

            # New artifact
            artifact_id = str(uuid4())
            ext = _format_to_ext(format)
            shard = content_hash[:2]
            relative_path = f"{shard}/{content_hash}.{ext}"
            absolute_path = self._artifacts_dir / shard / f"{content_hash}.{ext}"
            absolute_path.parent.mkdir(parents=True, exist_ok=True)
            absolute_path.write_bytes(data)

            conn.execute(
                INSERT_ARTIFACT,
                [
                    artifact_id,
                    relative_path,
                    content_hash,
                    operator_class,
                    artifact_type,
                    format,
                    len(data),
                ],
            )
            return artifact_id

    def register_existing_artifact(
        self,
        artifact_id: str,
        path: str,
        content_hash: str,
        operator_class: str,
        artifact_type: str,
        format: str,
        size_bytes: int,
    ) -> str:
        """Register an artifact that was already saved to disk.

        This is used to bridge the ArtifactRegistry (which persists files
        during pipeline execution) with the ``artifacts`` table so
        that :meth:`load_artifact` and chain replay can find them.

        Re-registering the same identity and content is idempotent. Reusing an
        identity for different fitted content is refused, preserving old chains.

        Args:
            artifact_id: Artifact identifier (may be V3 format).
            path: Relative path within the ``artifacts/`` directory.
            content_hash: SHA-256 hex digest of the serialised content.
            operator_class: Class name of the operator that produced it.
            artifact_type: Category label (``"model"``, ``"transformer"``, ...).
            format: Serialisation format (``"joblib"``, ``"cloudpickle"``, ...).
            size_bytes: Size of the serialised content in bytes.

        Returns:
            The *artifact_id* that was registered.
        """
        with self._lock:
            conn = self._ensure_open()

            # A stable identity cannot silently switch fitted models or bind a
            # newly trained chain to an older run's artifact.
            existing = self._fetch_one(GET_ARTIFACT, [artifact_id])
            if existing is not None:
                if existing["content_hash"] != content_hash or existing["format"] != format:
                    raise ValueError(f"Artifact identity collision for {artifact_id!r}: fitted content differs")
                return artifact_id

            conn.execute(
                INSERT_ARTIFACT,
                [
                    artifact_id,
                    path,
                    content_hash,
                    operator_class,
                    artifact_type,
                    format,
                    size_bytes,
                ],
            )
            return artifact_id

    def load_artifact(self, artifact_id: str) -> Any:
        """Load a binary artifact from disk.

        Args:
            artifact_id: Identifier returned by :meth:`save_artifact`.

        Returns:
            The deserialised Python object.

        Raises:
            FileNotFoundError: If the artifact file is missing from disk.
            KeyError: If the artifact identifier is unknown.
        """
        row = self._fetch_one(GET_ARTIFACT, [artifact_id])
        if row is None:
            raise KeyError(f"Unknown artifact: {artifact_id}")
        path = self._artifacts_dir / row["artifact_path"]
        if not path.exists():
            raise FileNotFoundError(f"Artifact file missing: {path}")
        data = path.read_bytes()
        return _deserialize_artifact(data, row["format"])

    def _artifact_declared_fingerprint(self, artifact_id: str) -> str | None:
        """The stored SHA-256 of an artifact file as a declaration, or ``None`` when it is not one.

        The export declares it as the member fingerprint and Core's write receipt must
        agree with the bytes it streams, so a stale record is refused before publication.
        """
        row = self._fetch_one(GET_ARTIFACT, [artifact_id])
        digest = str(row["content_hash"]).removeprefix("sha256:") if row is not None else ""
        return f"sha256:{digest}" if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest) else None

    def get_artifact_path(self, artifact_id: str) -> Path:
        """Return the filesystem path of a stored artifact.

        Useful when external tools need direct file access (e.g. for
        building a ``.n4a`` bundle ZIP).

        Args:
            artifact_id: Identifier returned by :meth:`save_artifact`.

        Returns:
            Absolute path to the artifact file.

        Raises:
            KeyError: If the artifact identifier is unknown.
        """
        row = self._fetch_one(GET_ARTIFACT, [artifact_id])
        if row is None:
            raise KeyError(f"Unknown artifact: {artifact_id}")
        return self._artifacts_dir / str(row["artifact_path"])

    # =====================================================================
    # Cross-run artifact caching
    # =====================================================================

    @_retry_on_lock
    def save_artifact_with_cache_key(
        self,
        obj: Any,
        operator_class: str,
        artifact_type: str,
        format: str,
        chain_path_hash: str,
        input_data_hash: str,
        dataset_hash: str,
    ) -> str:
        """Persist a binary artifact with cross-run cache key metadata.

        Behaves like :meth:`save_artifact` but also stores a
        ``(chain_path_hash, input_data_hash)`` cache key alongside the
        artifact record.  This enables :meth:`find_cached_artifact` to
        locate previously computed artifacts across runs.

        Args:
            obj: The Python object to persist.
            operator_class: Fully qualified class name of the operator.
            artifact_type: Category label (``"model"``, ``"transformer"``,
                etc.).
            format: Serialisation format hint.
            chain_path_hash: Hash identifying the chain of preprocessing
                steps up to (and including) this step.
            input_data_hash: Hash of the input data fed to this step.
            dataset_hash: Content hash of the source dataset, used for
                cache invalidation when the dataset changes.

        Returns:
            A unique artifact identifier.
        """
        self._require_writable()
        data = _serialize_artifact(obj, format)
        content_hash = hashlib.sha256(data).hexdigest()

        with self._lock:
            conn = self._ensure_open()

            existing = self._fetch_one(GET_ARTIFACT_BY_HASH, [content_hash])
            if existing is not None:
                conn.execute(INCREMENT_ARTIFACT_REF, [existing["artifact_id"]])
                # Update cache key on the existing record
                # UPDATE_ARTIFACT_CACHE_KEY param order: [chain_path_hash, input_data_hash, dataset_hash, artifact_id]
                conn.execute(
                    UPDATE_ARTIFACT_CACHE_KEY,
                    [
                        chain_path_hash,
                        input_data_hash,
                        dataset_hash,
                        existing["artifact_id"],
                    ],
                )
                return str(existing["artifact_id"])

            artifact_id = str(uuid4())
            ext = _format_to_ext(format)
            shard = content_hash[:2]
            relative_path = f"{shard}/{content_hash}.{ext}"
            absolute_path = self._artifacts_dir / shard / f"{content_hash}.{ext}"
            absolute_path.parent.mkdir(parents=True, exist_ok=True)
            absolute_path.write_bytes(data)

            conn.execute(
                INSERT_ARTIFACT_WITH_CACHE_KEY,
                [
                    artifact_id,
                    relative_path,
                    content_hash,
                    operator_class,
                    artifact_type,
                    format,
                    len(data),
                    chain_path_hash,
                    input_data_hash,
                    dataset_hash,
                ],
            )
            return artifact_id

    def update_artifact_cache_key(
        self,
        artifact_id: str,
        chain_path_hash: str,
        input_data_hash: str,
        dataset_hash: str,
    ) -> None:
        """Attach cross-run cache key metadata to an existing artifact.

        This is used to retrofit cache keys onto artifacts that were
        saved with :meth:`save_artifact` (without cache keys) during
        pipeline execution.

        Args:
            artifact_id: Identifier of the artifact to update.
            chain_path_hash: Hash identifying the chain of steps.
            input_data_hash: Hash of the input data.
            dataset_hash: Content hash of the source dataset.
        """
        with self._lock:
            conn = self._ensure_open()
            # UPDATE_ARTIFACT_CACHE_KEY param order: [chain_path_hash, input_data_hash, dataset_hash, artifact_id]
            conn.execute(
                UPDATE_ARTIFACT_CACHE_KEY,
                [
                    chain_path_hash,
                    input_data_hash,
                    dataset_hash,
                    artifact_id,
                ],
            )

    def find_cached_artifact(
        self,
        chain_path_hash: str,
        input_data_hash: str,
    ) -> str | None:
        """Look up a previously cached artifact by its cache key.

        Searches the ``artifacts`` table for a record matching the
        composite key ``(chain_path_hash, input_data_hash)`` with a
        positive reference count.

        Args:
            chain_path_hash: Hash identifying the chain of steps.
            input_data_hash: Hash of the input data.

        Returns:
            The artifact identifier if a cached entry exists, or
            ``None`` on cache miss.
        """
        row = self._fetch_one(FIND_CACHED_ARTIFACT, [chain_path_hash, input_data_hash])
        if row is None:
            return None
        return str(row["artifact_id"])

    def invalidate_dataset_cache(self, dataset_hash: str) -> int:
        """Invalidate all cached artifacts for a dataset.

        Clears the ``chain_path_hash`` and ``input_data_hash`` fields on
        every artifact whose ``dataset_hash`` matches the given value.
        The artifact files and records remain intact -- only the cache
        keys are removed, preventing future cache hits.

        This should be called when the dataset content has changed (e.g.
        the source file was modified) to ensure stale cached results are
        not reused.

        Args:
            dataset_hash: Content hash of the dataset whose cached
                artifacts should be invalidated.

        Returns:
            Number of artifact records that were invalidated.
        """
        with self._lock:
            conn = self._ensure_open()
            # Count matching rows before invalidation
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM artifacts WHERE dataset_hash = ? AND chain_path_hash IS NOT NULL",
                [dataset_hash],
            ).fetchone()
            count = count_row[0] if count_row else 0
            if count > 0:
                conn.execute(INVALIDATE_DATASET_CACHE, [dataset_hash])
            return count

    # =====================================================================
    # Structured logging
    # =====================================================================

    def log_step(
        self,
        pipeline_id: str,
        step_idx: int,
        operator_class: str,
        event: str,
        duration_ms: int | None = None,
        message: str | None = None,
        details: dict | None = None,
        level: str = "info",
    ) -> None:
        """Record a structured log entry for a pipeline step.

        Step logs enable post-hoc analysis of execution timelines,
        per-step durations, warnings, and errors without parsing text
        log files.

        Args:
            pipeline_id: Pipeline the step belongs to.
            step_idx: Zero-based step index in the pipeline.
            operator_class: Fully qualified class name of the operator
                executed in this step.
            event: Event name (e.g. ``"start"``, ``"end"``, ``"skip"``,
                ``"warning"``, ``"error"``).
            duration_ms: Step execution time in milliseconds (typically
                set on ``"end"`` events).
            message: Optional human-readable message.
            details: Optional structured details (stored as JSON).
            level: Log level (``"debug"``, ``"info"``, ``"warning"``,
                ``"error"``).
        """
        log_id = str(uuid4())
        self._safe_execute(
            INSERT_LOG,
            [
                log_id,
                pipeline_id,
                step_idx,
                operator_class,
                event,
                duration_ms,
                message,
                _to_json(details),
                level,
            ],
        )

    # =====================================================================
    # Queries -- Runs
    # =====================================================================

    def get_run(self, run_id: str) -> dict | None:
        """Retrieve a single run record.

        Returns:
            A dictionary with all run fields (``run_id``, ``name``,
            ``status``, ``config``, ``datasets``, ``summary``,
            ``created_at``, ``completed_at``, ``error``), or ``None``
            if the run does not exist.
        """
        row = self._fetch_one(GET_RUN, [run_id])
        if row is None:
            return None
        for field in ("config", "datasets", "summary"):
            row[field] = _from_json(row[field])
        return row

    @staticmethod
    def get_studio_run_detail_v1(workspace_path: str | Path, run_id: str) -> dict[str, Any] | None:
        """Return the transactional Store-owned portion of Studio run detail.

        This is the Python oracle for the public ``studio_run_detail_v1``
        projection. It reads committed WAL data in one snapshot and refuses
        schema drift without writing source data. Studio dataset links, result repositories, and
        presentation/runtime inference remain separate composition inputs.

        Args:
            workspace_path: Workspace content directory containing ``store.sqlite``.
            run_id: Exact Store run identifier.

        Returns:
            A strict JSON-native run record with deterministically ordered and
            log-enriched pipelines, plus the run log summary; ``None`` when the
            run does not exist.

        Raises:
            FileNotFoundError: If ``store.sqlite`` is absent.
            RuntimeError: If the database is incompatible or unreadable.
            ValueError: If the identifier or stored JSON shapes are invalid.
        """
        canonical_run_id = _canonical_optional_id(run_id, "run_id")
        if canonical_run_id is None:
            raise ValueError("run_id must be a canonical non-empty string")

        with WorkspaceStore.open_readonly(workspace_path) as store:
            return WorkspaceStore._read_studio_run_detail_v1(store._ensure_open(), canonical_run_id)

    @staticmethod
    def _read_studio_run_detail_v1(connection: sqlite3.Connection, canonical_run_id: str) -> dict[str, Any] | None:
        """Read the base projection inside the caller-owned snapshot."""
        raw_run = connection.execute(_STUDIO_RUN_DETAIL_RUN_QUERY, [canonical_run_id]).fetchone()
        if raw_run is None:
            return None
        run = dict(raw_run)

        config = _studio_run_detail_parse_json(run.get("config"), "runs.config")
        datasets = _studio_run_detail_parse_json(run.get("datasets"), "runs.datasets")
        summary = _studio_run_detail_parse_json(run.get("summary"), "runs.summary")
        if config is not None and not isinstance(config, dict):
            raise ValueError("studio_run_detail_v1 runs.config must decode to an object or null")
        if datasets is not None and not isinstance(datasets, list):
            raise ValueError("studio_run_detail_v1 runs.datasets must decode to an array or null")
        if summary is not None and not isinstance(summary, dict):
            raise ValueError("studio_run_detail_v1 runs.summary must decode to an object or null")

        refit_row = connection.execute(_STUDIO_RUN_DETAIL_REFIT_QUERY, [canonical_run_id]).fetchone()
        has_refit = bool(refit_row and refit_row["has_refit"])
        stored_config = config or {}
        run["config"] = {
            "has_refit": has_refit,
            **{key: value for key, value in stored_config.items() if value is not None},
        }
        run["datasets"] = datasets or []
        run["summary"] = summary or {}

        log_rows = [
            _studio_run_detail_json_value(dict(row))
            for row in connection.execute(_STUDIO_RUN_DETAIL_LOG_QUERY, [canonical_run_id]).fetchall()
        ]
        log_by_pipeline = {str(row["pipeline_id"]): row for row in log_rows}

        pipelines: list[dict[str, Any]] = []
        for row in connection.execute(_STUDIO_RUN_DETAIL_PIPELINES_QUERY, [canonical_run_id]).fetchall():
            pipeline = dict(row)
            for field in ("expanded_config", "original_template", "generator_choices"):
                pipeline[field] = _studio_run_detail_parse_json(pipeline.get(field), f"pipelines.{field}")
            pipeline = _studio_run_detail_json_value(pipeline)
            pipeline.update(log_by_pipeline.get(str(pipeline["pipeline_id"]), {}))
            pipelines.append(pipeline)

        run["pipelines"] = pipelines
        run["log_summary"] = log_rows
        normalized = _studio_run_detail_json_value(run)
        if not isinstance(normalized, dict):
            raise RuntimeError("studio_run_detail_v1 normalization did not produce an object")
        return normalized

    @staticmethod
    def get_studio_run_detail_runtime_v1(workspace_path: str | Path, run_id: str) -> dict[str, Any] | None:
        """Return optional Store-v5 runtime columns with explicit provenance.

        Runtime-aware producers may add the six published columns to the
        ``pipelines`` table without changing the base Store-v5 projection.
        Historical v5 databases remain valid: an absent optional column emits
        ``null`` for every pipeline and ``"absent_in_store_v5"`` provenance.
        Present columns are read strictly; malformed JSON or unexpected SQLite
        value types fail closed.

        Args:
            workspace_path: Workspace content directory containing ``store.sqlite``.
            run_id: Exact Store run identifier.

        Returns:
            Ordered per-pipeline runtime records and per-column provenance, or
            ``None`` when the run does not exist.
        """
        canonical_run_id = _canonical_optional_id(run_id, "run_id")
        if canonical_run_id is None:
            raise ValueError("run_id must be a canonical non-empty string")

        with WorkspaceStore.open_readonly(workspace_path) as store:
            return WorkspaceStore._read_studio_run_detail_runtime_v1(store._ensure_open(), canonical_run_id)

    @staticmethod
    def _read_studio_run_detail_runtime_v1(connection: sqlite3.Connection, canonical_run_id: str) -> dict[str, Any] | None:
        """Read runtime fields inside the same snapshot as the base projection."""
        projection = "studio_run_detail_runtime_v1"
        if connection.execute("SELECT 1 FROM runs WHERE run_id = ?", [canonical_run_id]).fetchone() is None:
            return None

        available_columns = {str(row["name"]) for row in connection.execute("PRAGMA table_info(pipelines)").fetchall()}
        required_columns = {"pipeline_id", "run_id", "created_at"}
        missing_required = sorted(required_columns - available_columns)
        if missing_required:
            raise RuntimeError(f"{projection} pipelines is missing required columns: {', '.join(missing_required)}")

        provenance = {
            column: "stored_column" if column in available_columns else "absent_in_store_v5"
            for column in _STUDIO_RUN_DETAIL_RUNTIME_COLUMNS
        }
        selections = ["pipeline_id"] + [
            f'"{column}"' if column in available_columns else f'NULL AS "{column}"'
            for column in _STUDIO_RUN_DETAIL_RUNTIME_COLUMNS
        ]
        query = (
            f"SELECT {', '.join(selections)} FROM pipelines WHERE run_id = ? "
            "ORDER BY created_at DESC, pipeline_id ASC"
        )
        pipeline_runtime: list[dict[str, Any]] = []
        for raw_row in connection.execute(query, [canonical_run_id]).fetchall():
            row = dict(raw_row)
            for field in ("engine", "engine_requested"):
                value = row.get(field)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{projection} pipelines.{field} must be stored text or null")
            for field, expected_type in _STUDIO_RUN_DETAIL_RUNTIME_JSON_SHAPES.items():
                value = _studio_run_detail_parse_json(row.get(field), f"pipelines.{field}", projection=projection)
                if value is not None and not isinstance(value, expected_type):
                    expected_shape = "array" if expected_type is list else "object"
                    raise ValueError(f"{projection} pipelines.{field} must decode to a JSON {expected_shape} or null")
                row[field] = value
            pipeline_runtime.append(_studio_run_detail_json_value(row))

        return {
            "pipeline_runtime": pipeline_runtime,
            "runtime_column_provenance": provenance,
        }

    def list_runs(
        self,
        status: str | None = None,
        dataset: str | None = None,
        project_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> pl.DataFrame:
        """List runs with optional filtering and pagination.

        Args:
            status: Filter by run status (``"running"``, ``"completed"``,
                ``"failed"``).  ``None`` returns all statuses.
            dataset: Filter to runs that reference this dataset name in
                their ``datasets`` list.
            project_id: Filter by project.  ``None`` returns all projects.
            limit: Maximum number of rows to return.
            offset: Number of rows to skip (for pagination).

        Returns:
            A :class:`polars.DataFrame` with one row per matching run,
            ordered by ``created_at`` descending (newest first).
        """
        conditions: list[str] = []
        params: list[object] = []

        if status is not None:
            conditions.append("status = ?")
            params.append(status)

        if dataset is not None:
            conditions.append("EXISTS (SELECT 1 FROM json_each(runs.datasets) WHERE json_extract(value, '$.name') = ?)")
            params.append(dataset)

        if project_id is not None:
            conditions.append("project_id = ?")
            params.append(project_id)

        where = ""
        if conditions:
            where = " WHERE " + " AND ".join(conditions)

        sql = f"SELECT * FROM runs{where} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        return self._fetch_pl(sql, params)

    # =====================================================================
    # Queries -- Pipelines
    # =====================================================================

    def get_pipeline(self, pipeline_id: str) -> dict | None:
        """Retrieve a single pipeline record.

        Returns:
            A dictionary with all pipeline fields (``pipeline_id``,
            ``run_id``, ``name``, ``status``, ``expanded_config``,
            ``original_template``, ``generator_choices``, ``dataset_name``, ``dataset_hash``,
            ``best_val``, ``best_test``, ``metric``, ``duration_ms``,
            ``created_at``, ``completed_at``, ``error``), or ``None``
            if the pipeline does not exist.
        """
        row = self._fetch_one(GET_PIPELINE, [pipeline_id])
        if row is None:
            return None
        for field in ("expanded_config", "original_template", "generator_choices"):
            row[field] = _from_json(row[field])
        return row

    def list_pipelines(
        self,
        run_id: str | None = None,
        dataset_name: str | None = None,
    ) -> pl.DataFrame:
        """List pipelines with optional filtering.

        Args:
            run_id: Filter by parent run.  ``None`` returns pipelines
                from all runs.
            dataset_name: Filter by dataset name.  ``None`` returns
                pipelines for all datasets.

        Returns:
            A :class:`polars.DataFrame` with one row per matching
            pipeline, ordered by ``created_at`` descending and then
            ``pipeline_id`` ascending for deterministic ties.
        """
        conditions: list[str] = []
        params: list[object] = []

        if run_id is not None:
            conditions.append("run_id = ?")
            params.append(run_id)
        if dataset_name is not None:
            conditions.append("dataset_name = ?")
            params.append(dataset_name)

        where = ""
        if conditions:
            where = " WHERE " + " AND ".join(conditions)

        sql = f"SELECT * FROM pipelines{where} ORDER BY created_at DESC, pipeline_id ASC"
        return self._fetch_pl(sql, params)

    # =====================================================================
    # Queries -- Predictions
    # =====================================================================

    @staticmethod
    def _qualify_migration_arrays(
        workspace_path: str | Path, *, metadata_only_ids: set[str] | frozenset[str] = frozenset(),
        multitarget_ids_without_masks: list[str] | None = None,
    ) -> int:
        """Check prediction arrays in a closed workspace and return the number of array rows checked.

        Store v5 does not record whether a prediction intentionally lacks arrays.
        Only the producer can declare such IDs. A declaration permits an absent
        row but never skips validation of a present one. Check DAG target masks
        against the stored truth and report older multi-target projections
        without masks. Do not infer missingness from zeros or recalculate scores.
        """
        unknown = set(metadata_only_ids)
        checked = 0
        # A read-only SQLite connection can still create WAL sidecars. Keep
        # those writes in a private directory even when the source is writable.
        source = Path(workspace_path)
        array_store = ArrayStore(source, read_only=True)
        with contextlib.ExitStack() as stack:
            scratch = stack.enter_context(tempfile.TemporaryDirectory())
            for name in ("store.sqlite", "store.sqlite-wal"):
                path = source / name
                if name == "store.sqlite-wal" and not path.exists():
                    continue
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Expected a regular offline workspace file at {path}")
                shutil.copyfile(path, Path(scratch) / name)
            store = stack.enter_context(WorkspaceStore.open_readonly(scratch))
            rows = store._ensure_open().execute("SELECT dataset_name, prediction_id, n_samples FROM predictions ORDER BY dataset_name, prediction_id")
            for dataset, group in groupby(rows, key=lambda row: row["dataset_name"]):
                expected = {row["prediction_id"]: row["n_samples"] for row in group}
                unknown.difference_update(expected)
                batch = array_store._load_batch(list(expected), dataset, strict=True)
                for prediction_id, n_samples in expected.items():
                    if prediction_id not in batch:
                        if prediction_id in metadata_only_ids:
                            continue
                        raise ValueError(f"Missing prediction arrays for {prediction_id!r} in dataset {dataset!r}")
                    arrays = batch[prediction_id]
                    for field in ("y_pred", "y_true", "sample_indices", "weights", "y_proba", "X", "spectra"):
                        values = arrays[field]
                        if values is None and field != "y_pred":
                            continue
                        if values is None or not values.ndim or len(values) != n_samples:
                            raise ValueError(f"Invalid {field} for prediction {prediction_id!r} in dataset {dataset!r}, expected {n_samples} samples")
                    truth = arrays["y_true"]
                    projection = arrays["result_metadata"].get("dagml_projection")
                    if truth is not None and isinstance(projection, dict):
                        if "validity_masks" in projection:
                            mask = np.asarray(projection["validity_masks"])
                            if mask.dtype != np.bool_ or not np.array_equal(mask, ~np.isnan(truth)):
                                raise ValueError(f"Invalid target validity mask for prediction {prediction_id!r} in dataset {dataset!r}")
                        elif truth.ndim == 2 and truth.shape[1] > 1 and multitarget_ids_without_masks is not None:
                            multitarget_ids_without_masks.append(prediction_id)
                    checked += 1
                del batch
        if unknown:
            raise ValueError(f"Unknown metadata-only prediction ID {min(unknown)!r}")
        return checked

    def get_prediction(
        self,
        prediction_id: str,
        load_arrays: bool = False,
    ) -> dict | None:
        """Retrieve a single prediction record.

        Args:
            prediction_id: Unique prediction identifier.
            load_arrays: If ``True``, the returned dictionary includes
                ``y_true``, ``y_pred``, ``y_proba``, optional replay
                ``X``/``spectra``, ``sample_indices`` and ``weights``
                as :class:`numpy.ndarray` objects
                (loaded from the Parquet array store).
                If ``False`` (default), arrays are omitted for speed.

        Returns:
            Prediction dictionary or ``None`` if not found.
        """
        row = self._fetch_one(GET_PREDICTION, [prediction_id])

        if row is None:
            return None

        for field in ("scores", "best_params"):
            row[field] = _from_json(row[field])

        if load_arrays:
            arrays = self._array_store.load_single(prediction_id, dataset_name=row.get("dataset_name"))
            if arrays:
                for field in (
                    "y_true",
                    "y_pred",
                    "y_proba",
                    "X",
                    "spectra",
                    "sample_indices",
                    "weights",
                    "sample_metadata",
                    "result_metadata",
                ):
                    row[field] = arrays.get(field)

        return row

    def query_predictions(
        self,
        dataset_name: str | None = None,
        model_class: str | None = None,
        partition: str | None = None,
        fold_id: str | None = None,
        branch_id: int | None = None,
        pipeline_id: str | None = None,
        run_id: str | None = None,
        task_type: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> pl.DataFrame:
        """Query predictions with flexible filtering.

        All filter arguments are optional.  When multiple filters are
        specified, they are combined with ``AND`` semantics.

        Args:
            dataset_name: Filter by dataset name.
            model_class: Filter by model class name (supports SQL ``LIKE``
                patterns, e.g. ``"PLS%"``).
            partition: Filter by partition (``"train"``, ``"val"``,
                ``"test"``).
            fold_id: Filter by fold identifier.
            branch_id: Filter by branch index.
            pipeline_id: Filter by parent pipeline.
            run_id: Filter by parent run (joins through pipelines).
            task_type: Filter by task type.  Supports aliases:
                ``"regression"``/``"reg"``, ``"classification"``/``"clf"``
                (matches both binary and multiclass), ``"binary"``,
                ``"multiclass"``.
            limit: Maximum number of rows.  ``None`` for unlimited.
            offset: Number of rows to skip.

        Returns:
            A :class:`polars.DataFrame` with one row per matching
            prediction (arrays are *not* included; use
            :meth:`get_prediction` with ``load_arrays=True`` for that).
        """
        sql, params = build_prediction_query(
            dataset_name=dataset_name,
            model_class=model_class,
            partition=partition,
            fold_id=fold_id,
            branch_id=branch_id,
            pipeline_id=pipeline_id,
            run_id=run_id,
            task_type=task_type,
            limit=limit,
            offset=offset,
        )
        return self._fetch_pl(sql, params)

    @_consistent_read
    def top_predictions(
        self,
        n: int,
        metric: str = "val_score",
        ascending: bool = True,
        partition: str = "val",
        dataset_name: str | None = None,
        task_type: str | None = None,
        group_by: str | None = None,
    ) -> pl.DataFrame:
        """Return the top-N predictions ranked by a score column.

        This is the primary ranking interface for finding the best
        models across a workspace.

        Args:
            n: Number of top predictions to return.  When ``group_by``
                is set, returns top *n* per group.
            metric: Column to rank by (``"val_score"``, ``"test_score"``,
                ``"train_score"``).
            ascending: If ``True`` (default), lower values rank higher
                (appropriate for error metrics like RMSE).  Set to
                ``False`` for higher-is-better metrics like R2.
            partition: Only consider predictions from this partition.
            dataset_name: Optional dataset filter.
            task_type: Filter by task type.  Supports aliases:
                ``"regression"``/``"reg"``, ``"classification"``/``"clf"``
                (matches both binary and multiclass), ``"binary"``,
                ``"multiclass"``.
            group_by: Optional grouping column (e.g. ``"model_class"``,
                ``"dataset_name"``).  When set, the result contains
                top *n* rows per distinct value of this column.

        Returns:
            A :class:`polars.DataFrame` with the top predictions.
        """
        from .target_domain_summary import TargetDomainComparisonError

        candidates = self.query_chain_summaries(dataset_name=dataset_name, task_type=task_type)
        if "target_domain_context" in candidates.columns and candidates.get_column("target_domain_context").is_not_null().any():
            raise TargetDomainComparisonError(
                "Cannot rank individual fold predictions across fitted target domains; use native macro chain summaries."
            )
        sql, params = build_top_predictions_query(
            n=n,
            metric=metric,
            ascending=ascending,
            partition=partition,
            dataset_name=dataset_name,
            task_type=task_type,
            group_by=group_by,
        )
        df = self._fetch_pl(sql, params)
        # Drop internal ranking column if present
        if "_rn" in df.columns:
            df = df.drop("_rn")
        return df

    # =====================================================================
    # Queries -- Aggregated Predictions
    # =====================================================================

    @_consistent_read
    def query_aggregated_predictions(
        self,
        run_id: str | list[str] | None = None,
        pipeline_id: str | list[str] | None = None,
        chain_id: str | list[str] | None = None,
        dataset_name: str | list[str] | None = None,
        model_class: str | list[str] | None = None,
        metric: str | None = None,
        score_scope: str = "cv",
    ) -> pl.DataFrame:
        """Query the aggregated predictions VIEW with optional filters.

        Returns one row per ``(chain_id, metric, dataset_name)``
        combination, with fold/partition counts, score aggregates
        (min/max/avg per partition type), and lists of prediction IDs
        and fold IDs.

        All filter arguments are optional and combined with ``AND``.

        Args:
            run_id: Filter by parent run(s) (single value or list).
            pipeline_id: Filter by parent pipeline(s).
            chain_id: Filter by chain(s).
            dataset_name: Filter by dataset name(s).
            model_class: Filter by model class (supports SQL ``LIKE``).
            metric: Filter by metric name.
            score_scope: Which predictions to include.
                ``'cv'`` (default) uses CV-only entries,
                ``'all'`` includes both CV and refit entries,
                ``'final'`` includes only refit entries.

        Returns:
            A :class:`polars.DataFrame` with one row per aggregated
            prediction entry.
        """
        from .target_domain_summary import TargetDomainComparisonError

        candidates = self.query_chain_summaries(run_id=run_id, pipeline_id=pipeline_id, chain_id=chain_id,
                                                dataset_name=dataset_name, model_class=model_class, metric=metric)
        if "target_domain_context" in candidates.columns and candidates.get_column("target_domain_context").is_not_null().any():
            raise TargetDomainComparisonError(
                "Cannot aggregate prediction arrays across fitted target domains; read native macro chain summaries."
            )
        sql, params = build_chain_summary_query(
            run_id=run_id,
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name=dataset_name,
            model_class=model_class,
            metric=metric,
            score_scope=score_scope,
        )
        return self._fetch_pl(sql, params)

    def get_chain_predictions(
        self,
        chain_id: str,
        partition: str | None = None,
        fold_id: str | None = None,
    ) -> pl.DataFrame:
        """Get individual prediction rows for a chain.

        Used for drill-down from the aggregated view to partition-level
        and fold-level prediction details.

        Args:
            chain_id: Chain identifier (required).
            partition: Optional partition filter (``"train"``, ``"val"``,
                ``"test"``).
            fold_id: Optional fold identifier filter.

        Returns:
            A :class:`polars.DataFrame` with one row per matching
            prediction, ordered by ``(partition, fold_id)``.
        """
        sql, params = build_chain_predictions_query(
            chain_id=chain_id,
            partition=partition,
            fold_id=fold_id,
        )
        return self._fetch_pl(sql, params)

    @_consistent_read
    def query_top_aggregated_predictions(
        self,
        metric: str,
        n: int = 10,
        offset: int = 0,
        score_column: str = "avg_val_score",
        ascending: bool | None = None,
        score_scope: str = "cv",
        **filters: Any,
    ) -> pl.DataFrame:
        """Query aggregated predictions ranked by best score for a metric.

        Uses metric-direction heuristics (lower-is-better for error
        metrics like RMSE, higher-is-better for score metrics like R2)
        when *ascending* is not explicitly provided.

        Args:
            metric: Metric name (e.g. ``"rmse"``, ``"r2"``).
            n: Number of top results to return.
            offset: Ranked rows to skip (pagination).
            score_column: Aggregation column to sort by (default
                ``"avg_val_score"``).
            ascending: Sort direction.  If ``None`` (default), inferred
                from *metric* using standard heuristics.
            score_scope: Which predictions to include.
                ``'cv'`` (default) uses CV-only entries,
                ``'all'`` includes both CV and refit entries,
                ``'final'`` includes only refit entries. Its default ranking uses test scores.
            **filters: Additional filters passed to the query builder
                (``run_id``, ``pipeline_id``, ``dataset_name``,
                ``model_class``).

        Returns:
            A :class:`polars.DataFrame` with the top *n* aggregated
            predictions.
        """
        from .target_domain_summary import TargetDomainComparisonError, validate_comparison

        candidates = self.query_chain_summaries(
            run_id=filters.get("run_id"), pipeline_id=filters.get("pipeline_id"), dataset_name=filters.get("dataset_name"),
            model_class=filters.get("model_class"), metric=metric,
        )
        contexts = self._stored_target_contexts(candidates)
        validate_comparison(contexts)
        native_scope = any(value is not None for value in contexts.values())
        if native_scope and score_scope != "cv":
            raise TargetDomainComparisonError("Native target domains require explicit macro CV summaries; no pooled scope is available")
        if ascending is None:
            ascending = _infer_metric_ascending(metric)

        sql, params = build_top_chains_query(
            metric=metric,
            n=n,
            offset=offset,
            score_column=score_column,
            ascending=ascending,
            run_id=filters.get("run_id"),
            pipeline_id=filters.get("pipeline_id"),
            dataset_name=filters.get("dataset_name"),
            model_class=filters.get("model_class"),
            score_scope=None if native_scope else score_scope,
        )
        return self._with_stored_target_contexts(self._fetch_pl(sql, params))

    def _stored_target_contexts(self, frame: pl.DataFrame) -> dict[str, dict[str, Any] | None]:
        from .target_domain_summary import chain_contexts

        if frame.is_empty() or "chain_id" not in frame.columns:
            return {}
        with self._lock:
            return chain_contexts(self._ensure_open(), frame.get_column("chain_id").to_list())

    def _with_stored_target_contexts(self, frame: pl.DataFrame) -> pl.DataFrame:
        contexts = self._stored_target_contexts(frame)
        if not contexts:
            return frame
        ids = frame.get_column("chain_id").to_list()
        return frame.with_columns(
            pl.Series("cv_summary_fold_id", [(contexts.get(key) or {}).get("cv_summary_fold_id") for key in ids], dtype=pl.String),
            pl.Series("target_domain_context", [(contexts.get(key) or {}).get("target_domain_context") for key in ids], dtype=pl.String),
        )

    # =====================================================================
    # Queries -- Chain Summaries (v_chain_summary VIEW)
    # =====================================================================

    @_consistent_read
    def query_chain_summaries(
        self,
        run_id: str | list[str] | None = None,
        pipeline_id: str | list[str] | None = None,
        chain_id: str | list[str] | None = None,
        dataset_name: str | list[str] | None = None,
        model_class: str | list[str] | None = None,
        metric: str | None = None,
        task_type: str | None = None,
    ) -> pl.DataFrame:
        """Query chain summaries with optional filters.

        Returns one row per chain with CV averages, final/refit scores,
        multi-metric JSON, and chain metadata from ``v_chain_summary``.

        All filter arguments are optional and combined with ``AND``.
        String filters accept a single value or a list of values (``IN``).

        Args:
            run_id: Filter by parent run(s).
            pipeline_id: Filter by parent pipeline(s).
            chain_id: Filter by chain(s).
            dataset_name: Filter by dataset name(s).
            model_class: Filter by model class(es) (supports SQL ``LIKE``).
            metric: Filter by metric name.
            task_type: Filter by task type (regression/classification).

        Returns:
            A :class:`polars.DataFrame` with one row per chain.
        """
        sql, params = build_chain_summary_query(
            run_id=run_id,
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name=dataset_name,
            model_class=model_class,
            metric=metric,
            task_type=task_type,
        )
        return self._with_stored_target_contexts(self._fetch_pl(sql, params))

    def count_chain_summaries(
        self,
        run_id: str | list[str] | None = None,
        pipeline_id: str | list[str] | None = None,
        chain_id: str | list[str] | None = None,
        dataset_name: str | list[str] | None = None,
        model_class: str | list[str] | None = None,
        metric: str | None = None,
        task_type: str | None = None,
    ) -> int:
        """Count chain summaries matching the same filters as
        :meth:`query_chain_summaries` without materializing rows.

        Enables paginated consumers (e.g. ranking endpoints) to report a
        total alongside an OFFSET/LIMIT page.

        Returns:
            The number of matching ``v_chain_summary`` rows.
        """
        sql, params = build_chain_summary_count_query(
            run_id=run_id,
            pipeline_id=pipeline_id,
            chain_id=chain_id,
            dataset_name=dataset_name,
            model_class=model_class,
            metric=metric,
            task_type=task_type,
        )
        df = self._fetch_pl(sql, params)
        if len(df) == 0:
            return 0
        return int(df.row(0)[0])

    @_consistent_read
    def query_top_chains(
        self,
        metric: str | None = None,
        n: int = 10,
        offset: int = 0,
        score_column: str = "cv_val_score",
        ascending: bool | None = None,
        **filters: Any,
    ) -> pl.DataFrame:
        """Query chain summaries ranked by score.

        Uses metric-direction heuristics (lower-is-better for error
        metrics like RMSE, higher-is-better for score metrics like R2)
        when *ascending* is not explicitly provided.

        Args:
            metric: Optional metric name filter.
            n: Number of top results.
            offset: Ranked rows to skip (pagination).
            score_column: Column to sort by (default ``"cv_val_score"``).
            ascending: Sort direction.  Inferred from *metric* if ``None``.
            **filters: Additional filters (``run_id``, ``pipeline_id``,
                ``dataset_name``, ``model_class``); each accepts a single
                value or a list (``IN``).

        Returns:
            A :class:`polars.DataFrame` with the top *n* chain summaries.
        """
        from .target_domain_summary import validate_comparison

        candidates = self.query_chain_summaries(
            run_id=filters.get("run_id"), pipeline_id=filters.get("pipeline_id"), dataset_name=filters.get("dataset_name"),
            model_class=filters.get("model_class"), metric=metric,
        )
        validate_comparison(self._stored_target_contexts(candidates))
        if ascending is None:
            ascending = _infer_metric_ascending(metric) if metric else True

        sql, params = build_top_chains_query(
            metric=metric,
            n=n,
            offset=offset,
            score_column=score_column,
            ascending=ascending,
            run_id=filters.get("run_id"),
            pipeline_id=filters.get("pipeline_id"),
            dataset_name=filters.get("dataset_name"),
            model_class=filters.get("model_class"),
        )
        return self._with_stored_target_contexts(self._fetch_pl(sql, params))

    # =====================================================================
    # Queries -- Logs
    # =====================================================================

    def get_pipeline_log(self, pipeline_id: str) -> pl.DataFrame:
        """Retrieve all log entries for a pipeline.

        Returns:
            A :class:`polars.DataFrame` ordered by ``(step_idx, timestamp)``
            with columns ``step_idx``, ``operator_class``, ``event``,
            ``duration_ms``, ``message``, ``details``, ``level``,
            ``timestamp``.
        """
        return self._fetch_pl(GET_PIPELINE_LOG, [pipeline_id])

    def get_run_log_summary(self, run_id: str) -> pl.DataFrame:
        """Aggregate log entries across all pipelines of a run.

        Produces a summary suitable for dashboard display: per-pipeline
        total duration, step counts, warning/error counts.

        Returns:
            A :class:`polars.DataFrame` with one row per pipeline in the
            run.
        """
        return self._fetch_pl(GET_RUN_LOG_SUMMARY, [run_id])

    # =====================================================================
    # Projects
    # =====================================================================

    def create_project(self, name: str, description: str = "", color: str = "#14b8a6") -> str:
        """Create a new project and return its ID."""
        with self._lock:
            conn = self._ensure_open()
            project_id = str(uuid4())
            conn.execute(INSERT_PROJECT, [project_id, name, description, color])
            return project_id

    def list_projects(self) -> pl.DataFrame:
        """List all projects ordered by creation date (newest first)."""
        return self._fetch_pl(LIST_PROJECTS, [])

    def get_project(self, project_id: str) -> dict | None:
        """Retrieve a single project by ID."""
        return self._fetch_one(GET_PROJECT, [project_id])

    def get_project_by_name(self, name: str) -> dict | None:
        """Retrieve a project by its unique name."""
        return self._fetch_one(GET_PROJECT_BY_NAME, [name])

    def update_project(self, project_id: str, name: str, description: str = "", color: str = "#14b8a6") -> None:
        """Update project attributes."""
        with self._lock:
            conn = self._ensure_open()
            # UPDATE_PROJECT param order: [name, description, color, project_id]
            conn.execute(UPDATE_PROJECT, [name, description, color, project_id])

    def delete_project(self, project_id: str) -> None:
        """Delete a project.  Runs referencing it will have ``project_id`` set to NULL."""
        with self._lock:
            conn = self._ensure_open()
            conn.execute("UPDATE runs SET project_id = NULL WHERE project_id = ?", [project_id])
            conn.execute(DELETE_PROJECT, [project_id])

    def set_run_project(self, run_id: str, project_id: str) -> None:
        """Assign a run to a project."""
        with self._lock:
            conn = self._ensure_open()
            # SET_RUN_PROJECT param order: [project_id, run_id]
            conn.execute(SET_RUN_PROJECT, [project_id, run_id])

    def get_or_create_project(self, name: str) -> str:
        """Get an existing project by name, or create one.

        Returns:
            The ``project_id`` of the existing or newly-created project.
        """
        existing = self.get_project_by_name(name)
        if existing is not None:
            return str(existing["project_id"])
        return self.create_project(name=name)

    # =====================================================================
    # Export operations (produce files on demand)
    # =====================================================================

    def get_raw_input_predictor(
        self, chain_id: str, *, model_artifact_id: str | None = None, fold_id: str | int | None = None,
    ) -> Any | None:
        """Load an exact, persisted model/fold Python-host dependency closure.

        A metadata claim is insufficient: the referenced artifact must contain
        the actual fitted predictor and identify this chain's numerical model.
        """
        from nirs4all.pipeline.execution.fitted import FittedPredictor

        chain = self.get_chain(chain_id)
        if chain is None:
            raise KeyError(f"Chain not found: {chain_id}")
        references = (chain.get("shared_artifacts") or {}).get("_raw_input_predictor")
        if not references:
            return None
        folds = chain.get("fold_artifacts") or {}
        if fold_id is not None:
            model_id = folds.get("fold_" + str(fold_id).removeprefix("fold_"))
            if model_id is None:
                return None  # An averaged CV row does not identify one fitted model.
        else:
            model_id = model_artifact_id or folds.get("fold_final") or folds.get("final")
            if model_id is None and len(folds) == 1:
                model_id = next(iter(folds.values()))
        if model_id is None:
            return None  # Multiple CV folds require an explicit fitted identity.
        if model_id not in folds.values() or (model_artifact_id is not None and model_id != model_artifact_id):
            label = "FINAL" if str(fold_id) == "final" else "selected"
            raise ValueError(f"Selected fitted artifact {model_artifact_id!r} does not match the {label} raw-input closure")
        if not isinstance(references, list):
            raise ValueError("Raw-input fitted closure requires declared predictor references")
        by_model = (chain.get("shared_artifacts") or {}).get("_raw_input_predictor_models")
        if by_model is not None:
            reference = by_model.get(model_id) if isinstance(by_model, dict) else None
            if not isinstance(reference, str) or reference not in references:
                raise ValueError("Raw-input fitted closure is missing the selected model dependency")
        elif len(references) == 1:
            reference = references[0]
        else:
            raise ValueError("Raw-input fitted closure requires one exact model and predictor")
        predictor = self.load_artifact(reference)
        if not isinstance(predictor, FittedPredictor) or predictor.root.artifact_id != model_id:
            raise ValueError("Raw-input fitted closure does not match the selected fitted model")
        return predictor

    def _validate_chain_export(self, chain_id: str) -> None:
        """Reject legacy stacking chains without an ordered raw-input closure."""
        from nirs4all.pipeline.analysis.topology import require_legacy_raw_input_closure

        chain = self.get_chain(chain_id)
        if chain is None:
            raise KeyError(f"Chain not found: {chain_id}")
        if self.get_raw_input_predictor(chain_id) is not None:
            return
        pipeline = self.get_pipeline(chain["pipeline_id"]) or {}
        expanded = pipeline.get("expanded_config") or []
        steps = expanded.get("steps", []) if isinstance(expanded, dict) else expanded
        rows = self.get_chain_predictions(chain_id)
        if rows.is_empty():
            require_legacy_raw_input_closure(steps, chain["model_step_idx"], chain)
        for row in rows.iter_rows(named=True):
            target = {**chain, **row}
            if row.get("refit_context") == "stacking" and str(row.get("fold_id")) == "final":
                # Persisted legacy refit rows do not carry the ordered closure
                # or per-model role; retain the existing explicit refusal.
                target["metadata"] = {"stacking_role": "meta_model"}
            require_legacy_raw_input_closure(steps, chain["model_step_idx"], target)

    def export_chain(
        self,
        chain_id: str,
        output_path: Path,
        format: str = "n4a",
        relation_replay_manifest: Any | None = None,
    ) -> Path:
        """Export a chain as a standalone prediction bundle.

        Builds a self-contained archive from the chain's steps and
        artifacts, suitable for deployment or sharing without the
        workspace.

        Supported formats:

        * ``"n4a"`` -- Core ``.n4a`` V1 host container holding
          ``host/bundle_manifest.json``, ``pipeline.json``, ``chain.json`` and
          all referenced artifact files (streamed from the store, never loaded).
        * ``"n4a.py"`` -- Portable Python script with embedded
          (base64-encoded) artifacts.

        Args:
            chain_id: Chain to export.
            output_path: Destination file path.
            format: Export format (``"n4a"`` or ``"n4a.py"``).
            relation_replay_manifest: Optional N9 relational replay manifest.
                When provided, it is written as ``relation_replay_manifest.json``
                and referenced from ``manifest.json``. Existing bundles are
                unchanged when omitted.

        Returns:
            The resolved output path (may have an extension appended if
            not already present).

        Raises:
            KeyError: If the chain does not exist.
            FileNotFoundError: If any referenced artifact file is missing.
        """
        from nirs4all.pipeline.bundle.generator import BundleGenerator, bundle_manifest_member, chain_artifact_names, json_member, model_artifact_member
        from nirs4all.pipeline.dagml.host_container import write_host_container

        self._validate_chain_export(chain_id)
        predictor = self.get_raw_input_predictor(chain_id)
        if predictor is not None:
            if format != "n4a":
                raise NotImplementedError("Captured FINAL Python-host dependency closures export as n4a bundles")
            if relation_replay_manifest is not None:
                raise NotImplementedError("Captured FINAL Python-host dependency closures do not support relational replay")
            from nirs4all.pipeline.bundle.generator import write_single_model_bundle

            chain = self.get_chain(chain_id)
            assert chain is not None
            pipeline = self.get_pipeline(chain["pipeline_id"]) or {}
            expanded = pipeline.get("expanded_config") or []
            train_steps = expanded.get("steps", []) if isinstance(expanded, dict) else expanded
            return write_single_model_bundle(
                predictor, output_path, model_label="FittedPredictor", pipeline_uid=chain["pipeline_id"],
                preprocessing_chain=chain.get("preprocessings", ""), train_steps=predictor.training_steps or train_steps,
                provenance={"execution_profile": predictor.profile, "origin_chain_id": chain_id},
            )
        if format == "n4a.py":
            if relation_replay_manifest is not None:
                raise ValueError("Relational replay manifests require the n4a archive format")
            return BundleGenerator(self.workspace_path, store=self).export_from_chain(chain_id, output_path, fmt=format)
        if format != "n4a":
            raise ValueError(f"Unsupported bundle format: {format}")

        chain = self.get_chain(chain_id)
        if chain is None:
            raise KeyError(f"Chain not found: {chain_id}")

        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".n4a")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        fold_artifacts = chain.get("fold_artifacts") or {}
        shared_artifacts = chain.get("shared_artifacts") or {}

        # Detect refit model using canonical fold key; keep legacy key fallback.
        refit_key = "fold_final" if "fold_final" in fold_artifacts else ("final" if "final" in fold_artifacts else None)
        has_refit = refit_key is not None
        export_fold_artifacts = {"fold_final": fold_artifacts[refit_key]} if refit_key is not None else fold_artifacts

        # Build manifest
        fold_strategy = "single_refit" if has_refit else chain["fold_strategy"]
        relation_manifest_payload = _relation_replay_manifest_payload(relation_replay_manifest)
        manifest = {
            "chain_id": chain_id,
            "branch_path": chain.get("branch_path") or [],
            "model_class": chain["model_class"],
            "model_step_index": chain["model_step_idx"],
            "preprocessings": chain["preprocessings"],
            "fold_strategy": fold_strategy,
            "has_refit": has_refit,
            "exported_at": datetime.now(UTC).isoformat(),
        }
        if relation_manifest_payload is not None:
            manifest["relation_replay_manifest"] = {
                "path": "relation_replay_manifest.json",
                "version": relation_manifest_payload.get("version"),
                "fingerprint": relation_manifest_payload.get("fingerprint"),
            }

        # Bundle replay addresses fitted state by step/fold, not by its content
        # filename. Preserve that mapping using the canonical bundle names.
        artifact_names = chain_artifact_names(chain["model_step_idx"], shared_artifacts, export_fold_artifacts)

        pipeline = self.get_pipeline(chain["pipeline_id"]) or {}
        expanded = pipeline.get("expanded_config") if pipeline else None
        pipeline_config = expanded if isinstance(expanded, dict) else {"steps": expanded or []}

        # Declared member order is the replay order; artifacts keep ``artifact_names`` order.
        members = [
            bundle_manifest_member(manifest),
            json_member("pipeline.json", pipeline_config, "recipe", default=str),
            json_member(
                "chain.json",
                {
                    "steps": chain["steps"],
                    "branch_path": chain.get("branch_path") or [],
                    "model_step_idx": chain["model_step_idx"],
                    "fold_artifacts": export_fold_artifacts,
                    "shared_artifacts": shared_artifacts,
                },
                "provenance",
            ),
        ]
        if relation_manifest_payload is not None:
            members.append(json_member("relation_replay_manifest.json", relation_manifest_payload, "provenance", sort_keys=True))
        for artifact_name, aid in artifact_names.items():
            path = self.get_artifact_path(aid)
            if not path.exists():
                raise FileNotFoundError(f"Artifact file missing: {path}")
            members.append(model_artifact_member(f"artifacts/{artifact_name}{path.suffix}", path, self._artifact_declared_fingerprint(aid)))
        write_host_container(output_path, members)

        return output_path

    def export_pipeline_config(
        self,
        pipeline_id: str,
        output_path: Path,
    ) -> Path:
        """Export a pipeline's expanded configuration as JSON.

        The exported file contains the fully resolved pipeline
        configuration (after generator expansion) and can be re-used
        with ``nirs4all.run()`` or ``nirs4all.session()``.

        Args:
            pipeline_id: Pipeline to export.
            output_path: Destination ``.json`` file path.

        Returns:
            The resolved output path.

        Raises:
            KeyError: If the pipeline does not exist.
        """
        pipeline = self.get_pipeline(pipeline_id)
        if pipeline is None:
            raise KeyError(f"Pipeline not found: {pipeline_id}")

        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".json")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(pipeline["expanded_config"], indent=2, default=str))
        return output_path

    def export_run(
        self,
        run_id: str,
        output_path: Path,
    ) -> Path:
        """Export full run metadata (run + pipelines + chains) as YAML.

        Produces an archival snapshot of the entire run, including all
        pipeline configs, chain descriptions, and summary metrics.
        Does *not* include binary artifacts or arrays.

        Args:
            run_id: Run to export.
            output_path: Destination ``.yaml`` file path.

        Returns:
            The resolved output path.

        Raises:
            KeyError: If the run does not exist.
        """
        run = self.get_run(run_id)
        if run is None:
            raise KeyError(f"Run not found: {run_id}")

        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".yaml")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Collect pipelines
        pipelines_df = self.list_pipelines(run_id=run_id)
        pipelines_list = []
        if len(pipelines_df) > 0:
            for row in pipelines_df.iter_rows(named=True):
                pid = row["pipeline_id"]
                p = self.get_pipeline(pid)
                chains_df = self.get_chains_for_pipeline(pid)
                chains_list = chains_df.to_dicts() if len(chains_df) > 0 else []
                pipelines_list.append(
                    {
                        "pipeline_id": pid,
                        "name": p["name"] if p else row.get("name"),
                        "status": p["status"] if p else row.get("status"),
                        "dataset_name": p["dataset_name"] if p else row.get("dataset_name"),
                        "best_val": p["best_val"] if p else None,
                        "best_test": p["best_test"] if p else None,
                        "metric": p["metric"] if p else None,
                        "duration_ms": p["duration_ms"] if p else None,
                        "chains": chains_list,
                    }
                )

        # Convert timestamps to strings for YAML
        created_at = run.get("created_at")
        if isinstance(created_at, datetime):
            created_at = created_at.isoformat()
        completed_at = run.get("completed_at")
        if isinstance(completed_at, datetime):
            completed_at = completed_at.isoformat()

        export_data = {
            "run_id": run_id,
            "name": run["name"],
            "status": run["status"],
            "created_at": str(created_at) if created_at else None,
            "completed_at": str(completed_at) if completed_at else None,
            "config": run["config"],
            "datasets": run["datasets"],
            "summary": run["summary"],
            "pipelines": pipelines_list,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(export_data, f, default_flow_style=False, sort_keys=False)

        return output_path

    def export_predictions_parquet(
        self,
        output_path: Path,
        **filters: Any,
    ) -> Path:
        """Export prediction records to a Parquet file.

        Writes a Polars-compatible Parquet file containing prediction
        metadata (no arrays).  Filters use the same keyword arguments
        as :meth:`query_predictions`.

        Args:
            output_path: Destination ``.parquet`` file path.
            **filters: Optional filters (``dataset_name``,
                ``model_class``, ``partition``, ``fold_id``,
                ``branch_id``, ``pipeline_id``, ``run_id``).

        Returns:
            The resolved output path.
        """
        output_path = Path(output_path)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".parquet")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        df = self.query_predictions(**filters)
        df.write_parquet(output_path)
        return output_path

    # =====================================================================
    # Deletion and cleanup
    # =====================================================================

    def delete_run(self, run_id: str, delete_artifacts: bool = True) -> int:
        """Delete a run and all its descendant data.

        Cascades to pipelines, chains, predictions, prediction arrays,
        and log entries.  If ``delete_artifacts`` is ``True``, artifact
        reference counts are decremented and files with zero references
        are removed from disk.

        Args:
            run_id: Run to delete.
            delete_artifacts: Whether to remove orphaned artifact files.

        Returns:
            Total number of database rows deleted across all tables.
        """
        with self._lock:
            conn = self._ensure_open()

            # Collect prediction_ids for Parquet array deletion
            pred_ids_result = conn.execute(
                "SELECT prediction_id FROM predictions WHERE pipeline_id IN (SELECT pipeline_id FROM pipelines WHERE run_id = ?)",
                [run_id],
            ).fetchall()
            pred_ids = {row[0] for row in pred_ids_result}

            # Count rows that will be deleted
            total = 0
            for table, column in [
                ("logs", "pipeline_id"),
                ("predictions", "pipeline_id"),
                ("chains", "pipeline_id"),
                ("pipelines", "run_id"),
            ]:
                if table in ("logs", "predictions", "chains"):
                    sql = f"SELECT COUNT(*) AS cnt FROM {table} WHERE pipeline_id IN (SELECT pipeline_id FROM pipelines WHERE run_id = ?)"
                else:
                    sql = f"SELECT COUNT(*) AS cnt FROM {table} WHERE {column} = ?"
                result = conn.execute(sql, [run_id]).fetchone()
                total += result[0] if result else 0

            # Count the run itself
            run_exists = conn.execute("SELECT COUNT(*) FROM runs WHERE run_id = ?", [run_id]).fetchone()
            if run_exists and run_exists[0] > 0:
                total += 1

            with self.transaction():
                total += self._delete_auxiliary_results(conn, run_id=run_id)
                if delete_artifacts:
                    self._decrement_artifact_refs_for_run(run_id)
                conn.execute(CASCADE_DELETE_RUN_LOGS, [run_id])
                conn.execute(CASCADE_DELETE_RUN_PREDICTIONS, [run_id])
                conn.execute(CASCADE_DELETE_RUN_CHAINS, [run_id])
                conn.execute(CASCADE_DELETE_RUN_PIPELINES, [run_id])
                conn.execute(DELETE_RUN, [run_id])

            # Tombstone arrays in the Parquet store (physical removal at compaction)
            if pred_ids:
                self._array_store.delete_batch(pred_ids)

            if delete_artifacts:
                self.gc_artifacts()

            self._auto_compact_if_needed()
            return total

    def delete_prediction(self, prediction_id: str) -> bool:
        """Delete a single prediction and its associated arrays.

        Args:
            prediction_id: Prediction to delete.

        Returns:
            ``True`` if the prediction existed and was deleted,
            ``False`` otherwise.
        """
        summary = self._delete_predictions_matching(prediction_ids=[prediction_id])
        return bool(summary["deleted_predictions"])

    def _delete_prediction_group(self, chain_id: str, fold_id: str) -> int:
        """Delete all prediction rows for one chain/fold group.

        This matches the UI notion of a single prediction row, where one
        displayed item may contain multiple partition rows (train/val/test)
        for the same ``(chain_id, fold_id)`` pair.

        Args:
            chain_id: Chain identifier.
            fold_id: Fold identifier (canonical or legacy form).

        Returns:
            Number of prediction rows deleted.
        """
        summary = self._delete_predictions_matching(chain_id=chain_id, fold_id=fold_id)
        return int(summary["deleted_predictions"])

    def _delete_chain_predictions(self, chain_id: str) -> int:
        """Delete all prediction rows belonging to a chain.

        Args:
            chain_id: Chain identifier.

        Returns:
            Number of prediction rows deleted.
        """
        summary = self._delete_predictions_matching(chain_id=chain_id)
        return int(summary["deleted_predictions"])

    def delete_dataset_predictions(self, dataset_name: str) -> int:
        """Delete all predictions for a dataset and their arrays.

        Args:
            dataset_name: Dataset whose predictions should be removed.

        Returns:
            Number of predictions deleted.
        """
        summary = self._delete_predictions_matching(dataset_name=dataset_name)
        return int(summary["deleted_predictions"])

    def _delete_predictions_matching(
        self,
        *,
        prediction_ids: list[str] | None = None,
        chain_id: str | None = None,
        fold_id: str | None = None,
        dataset_name: str | None = None,
    ) -> dict[str, int | bool]:
        """Delete predictions matching a scoped filter and prune empty parents.

        Supported scopes:

        - single prediction row via ``prediction_ids=[...]``
        - displayed prediction group via ``chain_id`` + ``fold_id``
        - full chain via ``chain_id``
        - full dataset via ``dataset_name``

        For chains that still have remaining prediction rows, the stored chain
        summary is recomputed. Chains that become empty are deleted and their
        artifact references decremented. Pipelines that lose all predictions and
        chains are also removed, but parent runs are preserved unless the caller
        explicitly deletes the run through :meth:`delete_run`.

        Returns:
            Summary dict with deleted row/file counts.
        """
        if not prediction_ids and chain_id is None and fold_id is None and dataset_name is None:
            raise ValueError("At least one prediction deletion filter must be provided")

        conditions: list[str] = []
        params: list[Any] = []

        if prediction_ids is not None:
            if not prediction_ids:
                return {
                    "success": True,
                    "deleted_predictions": 0,
                    "deleted_arrays": 0,
                    "deleted_chains": 0,
                    "deleted_pipelines": 0,
                    "deleted_artifacts": 0,
                    "updated_chains": 0,
                }
            placeholders = ", ".join("?" for _ in prediction_ids)
            conditions.append(f"prediction_id IN ({placeholders})")
            params.extend(prediction_ids)

        if chain_id is not None:
            conditions.append("chain_id = ?")
            params.append(chain_id)

        if fold_id is not None:
            candidates = fold_key_candidates(fold_id)
            placeholders = ", ".join("?" for _ in candidates)
            conditions.append(f"fold_id IN ({placeholders})")
            params.extend(candidates)

        if dataset_name is not None:
            conditions.append("dataset_name = ?")
            params.append(dataset_name)

        where_sql = " AND ".join(conditions) if conditions else "1 = 1"

        with self._lock:
            conn = self._ensure_open()
            rows_result = conn.execute(
                f"SELECT prediction_id, chain_id, pipeline_id FROM predictions WHERE {where_sql}",
                params,
            )
            rows = rows_result.fetchall()
            pred_ids = {str(row[0]) for row in rows if row[0]}
            affected_chain_ids = {str(row[1]) for row in rows if row[1]}
            affected_pipeline_ids = {str(row[2]) for row in rows if row[2]}
            if not pred_ids:
                return {
                    "success": True,
                    "deleted_predictions": 0,
                    "deleted_arrays": 0,
                    "deleted_chains": 0,
                    "deleted_pipelines": 0,
                    "deleted_artifacts": 0,
                    "updated_chains": 0,
                }

            # SQLite delete first, then tombstone — a crash in between can only
            # orphan arrays, never leave live rows pointing at removable arrays.
            with self.transaction():
                self._delete_auxiliary_results(conn, prediction_ids=pred_ids)
                conn.execute(f"DELETE FROM predictions WHERE {where_sql}", params)
                deleted_chains, updated_chains, pruned_pipeline_ids = self._prune_empty_chains(
                    conn,
                    affected_chain_ids,
                )
                deleted_pipelines = self._prune_empty_pipelines(
                    conn,
                    affected_pipeline_ids | pruned_pipeline_ids,
                )
            self._array_store.delete_batch(pred_ids)
            deleted_artifacts = self.gc_artifacts() if deleted_chains > 0 else 0

            self._auto_compact_if_needed()
            return {
                "success": True,
                "deleted_predictions": len(pred_ids),
                "deleted_arrays": len(pred_ids),
                "deleted_chains": deleted_chains,
                "deleted_pipelines": deleted_pipelines,
                "deleted_artifacts": deleted_artifacts,
                "updated_chains": updated_chains,
            }

    def cleanup_transient_artifacts(
        self,
        run_id: str,
        dataset_name: str,
        winning_pipeline_ids: list[str],
    ) -> int:
        """Clean up transient fold artifacts after successful refit.

        After a refit pass produces ``fold_id="final"`` artifacts, the
        per-fold model artifacts from the CV pass become redundant.  This
        method decrements reference counts on those transient artifacts
        and garbage-collects any that become orphaned.

        Specifically, for every pipeline in the run that targets the
        given dataset:

        1. **Losing pipelines** (not in *winning_pipeline_ids*): all
           fold *and* shared artifacts have their ref counts decremented.
        2. **Winning pipeline**: only fold-specific model artifacts
           (fold keys that are NOT ``"final"``/``"avg"``/``"w_avg"``)
           have their ref counts decremented.  Shared (preprocessing)
           artifacts are kept because they are needed by the refit chain.
        3. **Prediction safety**: artifacts still needed to replay an
           existing prediction entry are preserved, even if they are
           otherwise transient.

        Prediction records are **never** deleted -- they are
        lightweight metadata useful for analysis.

        Chain records are **never** deleted -- only the binary files
        behind the decremented artifact IDs may be garbage-collected.

        Content-addressed deduplication is respected: if the same binary
        file backs both a transient and a permanent artifact record,
        its ``ref_count`` will still be positive after cleanup.

        Args:
            run_id: Run identifier.
            dataset_name: Dataset name to scope the cleanup to.
            winning_pipeline_ids: Pipeline IDs that produced the refit
                model(s).  Artifacts from these pipelines' shared
                preprocessing chains are preserved.

        Returns:
            Number of artifact files removed from disk.
        """
        with self._lock:
            conn = self._ensure_open()

            # Permanent fold IDs whose model artifacts should never be cleaned
            permanent_fold_ids = frozenset(
                {
                    "final",
                    "avg",
                    "w_avg",
                    "fold_final",
                    "fold_avg",
                    "fold_w_avg",
                }
            )

            # Get all pipelines for this run and dataset
            all_pipelines = conn.execute(
                "SELECT pipeline_id FROM pipelines WHERE run_id = ? AND dataset_name = ?",
                [run_id, dataset_name],
            ).fetchall()

            winning_set = set(winning_pipeline_ids)

            all_pipeline_ids = [pid for (pid,) in all_pipelines]
            chains_by_pipeline, chain_lookup = self._cleanup_load_chains(conn, run_id, dataset_name, all_pipeline_ids)

            protected_folds_by_chain = self._cleanup_build_protected_folds(conn, run_id, dataset_name, chain_lookup)

            artifacts_to_decrement = self._cleanup_collect_decrements(
                all_pipelines,
                chains_by_pipeline,
                winning_set,
                protected_folds_by_chain,
                permanent_fold_ids,
            )

            self._ensure_chain_artifact_refcounts(conn)
            self._cleanup_apply_decrements(conn, artifacts_to_decrement)

        # Run garbage collection to remove orphaned files
        return self.gc_artifacts()

    @staticmethod
    def _cleanup_iter_shared_artifact_refs(shared_artifacts: dict | None):
        """Yield concrete shared artifact IDs (skip metadata keys)."""
        if not isinstance(shared_artifacts, dict):
            return
        for key, value in shared_artifacts.items():
            if str(key).startswith("_") and key != "_raw_input_predictor":
                # Metadata key, e.g. "_source_map"
                continue
            if isinstance(value, list):
                for artifact_id in value:
                    if artifact_id:
                        yield artifact_id
            elif isinstance(value, str) and value:
                yield value

    @staticmethod
    def _cleanup_fold_is_protected(
        fold_key: str,
        protected_fold_ids: set[str],
    ) -> bool:
        """Check whether a fold key is required for prediction replay."""
        if "__all_folds__" in protected_fold_ids:
            return True

        if fold_key in protected_fold_ids:
            return True

        # Accept both "0"/"final" and "fold_0"/"fold_final" styles.
        if fold_key.startswith("fold_"):
            return fold_key[5:] in protected_fold_ids
        return f"fold_{fold_key}" in protected_fold_ids

    def _cleanup_load_chains(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        dataset_name: str,
        all_pipeline_ids: list[str],
    ) -> tuple[dict[str, list[tuple[str, Any, Any]]], dict[str, tuple[dict, dict]]]:
        """Bulk-load all chains for *all_pipeline_ids* in a single query.

        Returns ``(chains_by_pipeline, chain_lookup)``.  Runs on the
        caller-provided connection inside the caller's lock; does not open a
        new connection.
        """
        # Bulk-load ALL chains for these pipelines in a single query
        # instead of one query per pipeline.
        chains_by_pipeline: dict[str, list[tuple[str, Any, Any]]] = {pid: [] for pid in all_pipeline_ids}
        chain_lookup: dict[str, tuple[dict, dict]] = {}

        if all_pipeline_ids:
            all_chain_rows = conn.execute(
                "SELECT pipeline_id, chain_id, fold_artifacts, shared_artifacts FROM chains WHERE pipeline_id IN (  SELECT pipeline_id FROM pipelines WHERE run_id = ? AND dataset_name = ?)",
                [run_id, dataset_name],
            ).fetchall()

            for pipeline_id, chain_id, fold_artifacts_raw, shared_artifacts_raw in all_chain_rows:
                row_tuple = (chain_id, fold_artifacts_raw, shared_artifacts_raw)
                chains_by_pipeline.setdefault(pipeline_id, []).append(row_tuple)

                fold_artifacts = (_from_json(fold_artifacts_raw) if isinstance(fold_artifacts_raw, str) else fold_artifacts_raw) or {}
                shared_artifacts = (_from_json(shared_artifacts_raw) if isinstance(shared_artifacts_raw, str) else shared_artifacts_raw) or {}
                chain_lookup[chain_id] = (fold_artifacts, shared_artifacts)

        return chains_by_pipeline, chain_lookup

    def _cleanup_build_protected_folds(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        dataset_name: str,
        chain_lookup: dict[str, tuple[dict, dict]],
    ) -> dict[str, set[str]]:
        """Build the replay-protection map ``chain_id -> required fold ids``.

        Runs on the caller-provided connection inside the caller's lock; does
        not open a new connection.
        """
        # Build replay-protection map from persisted predictions:
        # chain_id -> set of fold identifiers required for replay.
        protected_folds_by_chain: dict[str, set[str]] = {}
        prediction_refs = conn.execute(
            """
            SELECT p.chain_id, p.fold_id
            FROM predictions p
            JOIN pipelines pl ON p.pipeline_id = pl.pipeline_id
            WHERE pl.run_id = ?
              AND p.dataset_name = ?
              AND p.chain_id IS NOT NULL
            """,
            [run_id, dataset_name],
        ).fetchall()

        for chain_id, fold_id in prediction_refs:
            if chain_id not in chain_lookup:
                continue

            requested = protected_folds_by_chain.setdefault(chain_id, set())
            fold_value = "" if fold_id is None else str(fold_id)

            # Averaged/empty fold IDs depend on CV fold artifacts.
            if fold_value in {"", "None", "avg", "w_avg"}:
                requested.add("__all_folds__")
            else:
                requested.add(fold_value)

        return protected_folds_by_chain

    def _cleanup_collect_decrements(
        self,
        all_pipelines: list,
        chains_by_pipeline: dict[str, list[tuple[str, Any, Any]]],
        winning_set: set[str],
        protected_folds_by_chain: dict[str, set[str]],
        permanent_fold_ids: frozenset[str],
    ) -> list[str]:
        """Collect every artifact ID whose ref count must be decremented.

        Pure in-memory traversal; performs no DB access.
        """
        # Collect all artifact IDs to decrement, then batch-update once.
        artifacts_to_decrement: list[str] = []

        for (pipeline_id,) in all_pipelines:
            chains = chains_by_pipeline.get(pipeline_id, [])

            is_winner = pipeline_id in winning_set

            for chain_id, fold_artifacts_raw, shared_artifacts_raw in chains:
                fold_artifacts = (_from_json(fold_artifacts_raw) if isinstance(fold_artifacts_raw, str) else fold_artifacts_raw) or {}
                shared_artifacts = (_from_json(shared_artifacts_raw) if isinstance(shared_artifacts_raw, str) else shared_artifacts_raw) or {}

                protected_fold_ids = protected_folds_by_chain.get(chain_id, set())
                protect_shared = chain_id in protected_folds_by_chain

                if is_winner:
                    # Winning pipeline: only decrement CV fold model artifacts
                    if fold_artifacts:
                        for fold_key, artifact_id in fold_artifacts.items():
                            if not artifact_id:
                                continue
                            if fold_key in permanent_fold_ids:
                                continue
                            if self._cleanup_fold_is_protected(str(fold_key), protected_fold_ids):
                                continue
                            artifacts_to_decrement.append(artifact_id)
                    # Keep shared artifacts (preprocessing) -- needed by refit chain
                else:
                    # Losing pipeline: decrement artifacts unless replay-protected
                    if fold_artifacts:
                        for fold_key, artifact_id in fold_artifacts.items():
                            if not artifact_id:
                                continue
                            if self._cleanup_fold_is_protected(str(fold_key), protected_fold_ids):
                                continue
                            artifacts_to_decrement.append(artifact_id)

                    if shared_artifacts:
                        for artifact_id in self._cleanup_iter_shared_artifact_refs(shared_artifacts):
                            if protect_shared:
                                continue
                            artifacts_to_decrement.append(artifact_id)

        return artifacts_to_decrement

    def _cleanup_apply_decrements(
        self,
        conn: sqlite3.Connection,
        artifacts_to_decrement: list[str],
    ) -> None:
        """Batch-decrement ref counts for the collected artifact IDs.

        Runs on the caller-provided connection inside the caller's lock; does
        not open a new connection.
        """
        # Batch decrement: count how many times each artifact should be
        # decremented, then issue one UPDATE per distinct decrement count.
        if artifacts_to_decrement:
            from collections import Counter

            decrement_counts: dict[int, list[str]] = {}
            for aid, cnt in Counter(artifacts_to_decrement).items():
                decrement_counts.setdefault(cnt, []).append(aid)
            for delta, ids in decrement_counts.items():
                placeholders = ", ".join("?" for _ in ids)
                conn.execute(
                    f"UPDATE artifacts SET ref_count = ref_count - ? WHERE artifact_id IN ({placeholders})",
                    [delta, *ids],
                )

    def gc_artifacts(self) -> int:
        """Garbage-collect unreferenced artifacts.

        Removes artifact files from disk whose reference count has
        dropped to zero (i.e. no chain references them).  Also removes
        the corresponding rows from the ``artifacts`` table.

        Returns:
            Number of artifact files removed.
        """
        self._require_writable()
        with self._lock:
            conn = self._ensure_open()
            if conn.in_transaction:
                # A rollback could resurrect references; physical deletion must wait.
                return 0
            orphans = conn.execute(GC_ARTIFACTS).fetchall()

            # Keep files that are still referenced by at least one live row.
            live_paths = {row[0] for row in conn.execute("SELECT DISTINCT artifact_path FROM artifacts WHERE ref_count > 0").fetchall()}
            from .artifacts.artifact_registry import ArtifactRegistry

            manifest_paths = ArtifactRegistry(self._workspace_path, "")._scan_all_manifest_references(include_memory=False, include_store=False)
            live_paths.update(manifest_paths)

            removed_paths: set[str] = set()
            count = 0
            for _artifact_id, artifact_path in orphans:
                if artifact_path in live_paths:
                    # Same content-addressed file still used by another artifact row.
                    continue
                if artifact_path in removed_paths:
                    continue

                path = self._artifacts_dir / artifact_path
                if path.exists():
                    path.unlink()
                    # Remove empty parent directory
                    with contextlib.suppress(OSError):
                        path.parent.rmdir()
                removed_paths.add(artifact_path)
                count += 1

            conn.executemany(
                "DELETE FROM artifacts WHERE artifact_id = ? AND ref_count <= 0",
                [(_artifact_id,) for _artifact_id, artifact_path in orphans if artifact_path not in manifest_paths],
            )
            return count

    def vacuum(self) -> None:
        """Reclaim unused space in the database file.

        Equivalent to ``VACUUM`` in SQL.  Call after large deletions
        to reduce the on-disk size of ``store.sqlite``.
        """
        with self._lock:
            conn = self._ensure_open()
            conn.execute("VACUUM")

    def compact_arrays(self, dataset_name: str | None = None) -> dict[str, dict[str, Any]]:
        """Compact Parquet array files, validated against committed SQLite metadata.

        Applies pending ArrayStore tombstones with a safety guard: a tombstoned
        ``prediction_id`` that is still LIVE in SQLite is never removed — its stale
        tombstone is dropped instead. Stale tombstones arise from a crash or
        rollback between a SQLite write and the matching tombstone write (e.g. the
        ``save_prediction`` upsert window inside a ``transaction()`` block).

        Must run on committed state: raises ``RuntimeError`` when called inside an
        open ``transaction()`` block, because a rollback after compaction would
        resurrect SQLite rows whose arrays were already physically removed.

        Args:
            dataset_name: If given, compact only that dataset's Parquet file.
                The live-id validation is always computed across ALL datasets.

        Returns:
            Per-dataset compaction stats (see :meth:`ArrayStore.compact`).
        """
        with self._lock:
            conn = self._ensure_open()
            if conn.in_transaction:
                raise RuntimeError("compact_arrays() must not run inside an open transaction(); call it after the transaction commits.")
            # Snapshot the live ids UNDER the array-store process lock: otherwise a
            # concurrent process could delete a row (SQLite-first) and tombstone it
            # between our snapshot and the compaction — the fresh tombstone would
            # look stale, get cleared, and the arrays would leak as orphans.
            with self._array_store._process_lock():
                rows = conn.execute("SELECT prediction_id FROM predictions").fetchall()
                live_ids = {str(row[0]) for row in rows}
                stats = self._array_store._compact_unlocked(dataset_name=dataset_name, live_ids=live_ids)
                return cast(dict[str, dict[str, Any]], stats)

    def _auto_compact_if_needed(self) -> None:
        """Threshold-gated auto-compaction after a committed delete.

        Runs :meth:`compact_arrays` once ``AUTO_COMPACT_TOMBSTONE_THRESHOLD``
        tombstones are pending. Skipped silently inside an open ``transaction()``
        (compaction must only act on committed state — a rollback after it would
        resurrect rows whose arrays are gone). Failures are logged, never
        propagated: the delete that triggered the maintenance already succeeded.

        Deliberately NOT triggered by ``flush()`` (it always runs inside a
        transaction, so the guard would skip it). Metadata-only upserts there can
        leave stale tombstones pending — those count toward this threshold and are
        resolved safely by the next delete-triggered compaction (validated: the
        live row's arrays are kept, the stale tombstone dropped) or by the startup
        reconciliation on the next open.
        """
        with self._lock:
            conn = self._ensure_open()
            if conn.in_transaction:
                return
            if self._array_store.pending_tombstone_count() < self.AUTO_COMPACT_TOMBSTONE_THRESHOLD:
                return
            try:
                self.compact_arrays()
            except Exception as exc:
                logger.warning("Auto-compaction failed (tombstones remain pending): %s", exc)

    # =====================================================================
    # Chain replay
    # =====================================================================

    def replay_chain(
        self,
        chain_id: str,
        X: np.ndarray,
        wavelengths: np.ndarray | None = None,
    ) -> np.ndarray:
        """Replay a stored chain on new data to produce predictions.

        Loads each step's artifact, applies the transformation in order,
        and for the model step loads all fold models and returns the
        averaged prediction.

        This is the primary in-workspace prediction path.  For
        out-of-workspace prediction, export to ``.n4a`` first.

        Args:
            chain_id: Chain to replay.
            X: Input feature matrix (``n_samples x n_features``).
            wavelengths: Optional wavelength array for wavelength-aware
                operators.  Required if any step in the chain uses
                ``SpectraTransformerMixin``.

        Returns:
            Predicted values as a 1-D :class:`numpy.ndarray` of shape
            ``(n_samples,)``.

        Raises:
            KeyError: If the chain does not exist.
            RuntimeError: If the chain has no model step.
        """
        self._validate_chain_export(chain_id)
        predictor = self.get_raw_input_predictor(chain_id)
        if predictor is not None:
            return cast(np.ndarray, predictor.predict(X))
        chain = self.get_chain(chain_id)
        assert chain is not None

        steps = chain["steps"]
        model_step_idx = chain["model_step_idx"]
        fold_artifacts = chain.get("fold_artifacts") or {}
        shared_artifacts = chain.get("shared_artifacts") or {}

        pipeline = self.get_pipeline(chain["pipeline_id"]) or {}
        expanded = pipeline.get("expanded_config") if pipeline else None
        configured_steps = expanded.get("steps", []) if isinstance(expanded, dict) else (expanded or [])
        target_steps = {idx + 1 for idx, config in enumerate(configured_steps)
                        if isinstance(config, dict) and "y_processing" in config}
        target_transformers: list[Any] = []
        X_current = X.copy()

        from nirs4all.pipeline.execution.preprocessing import FoldPreprocessedModel

        models = {key: self.load_artifact(artifact_id) for key, artifact_id in fold_artifacts.items()}
        model_ids = set(fold_artifacts.values())
        model_positions = [position for position, step in enumerate(steps)
                           if model_ids.intersection(step.get("artifact_ids") or [step.get("artifact_id")])]
        if not model_positions:
            # Direct save_chain callers may declare a simple step index without
            # per-step artifact IDs. That declaration must be unambiguous.
            model_positions = [position for position, step in enumerate(steps) if step["step_idx"] == model_step_idx]
        if len(model_positions) != 1:
            raise RuntimeError("Chain must identify exactly one fitted model step")
        model_position = model_positions[0]
        cv_start = next((model.preprocessing.start_step for model in models.values()
                         if isinstance(model, FoldPreprocessedModel)), None)

        def _restore_targets(prediction: Any) -> np.ndarray:
            values = np.asarray(prediction)
            original_shape = values.shape
            for transformer in reversed(target_transformers):
                values = np.asarray(transformer.inverse_transform(values.reshape(-1, 1) if values.ndim == 1 else values))
            return cast(np.ndarray, values.reshape(original_shape))

        def _transform_with_optional_wavelengths(transformer: Any, X_in: np.ndarray) -> np.ndarray:
            """Use the same numeric output contract as training, including sparse outputs."""
            from nirs4all.utils.transform_output import normalize_transform_output

            def normalize(output: Any) -> np.ndarray:
                return cast(np.ndarray, np.asarray(normalize_transform_output(output, type(transformer).__name__)))

            if wavelengths is None:
                return normalize(transformer.transform(X_in))

            supports_wavelengths = False
            try:
                params = inspect.signature(transformer.transform).parameters
                supports_wavelengths = "wavelengths" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            except (TypeError, ValueError):
                supports_wavelengths = False

            if supports_wavelengths or hasattr(transformer, "_requires_wavelengths"):
                return normalize(transformer.transform(X_in, wavelengths=wavelengths))

            return normalize(transformer.transform(X_in))

        for position, step in enumerate(steps):
            idx = step["step_idx"]

            if position == model_position:
                # Refit model: single canonical refit artifact, direct prediction
                refit_artifact_id = fold_artifacts.get("fold_final") or fold_artifacts.get("final")
                if refit_artifact_id:
                    model = models["fold_final"] if "fold_final" in models else models["final"]
                    return _restore_targets(model.predict(X_current))

                # Legacy: load all fold models, predict, average
                fold_preds = []
                for model in models.values():
                    fold_preds.append(model.predict(X_current))
                if not fold_preds:
                    raise RuntimeError("Chain has no fold model artifacts")
                if isinstance(getattr(model, "classes_", None), (list, tuple)):
                    from nirs4all.data.ensemble_utils import EnsembleUtils
                    return _restore_targets(EnsembleUtils.compute_hard_voting(fold_preds))
                return _restore_targets(np.mean(fold_preds, axis=0))

            if cv_start is not None and cv_start <= idx <= model_step_idx and idx not in target_steps:
                # The fitted fold model owns these stages and expects their raw input.
                continue

            str_idx = str(idx)
            if str_idx in shared_artifacts:
                artifact_ids = shared_artifacts[str_idx]
                # shared_artifacts values are lists of artifact IDs
                if isinstance(artifact_ids, str):
                    artifact_ids = [artifact_ids]
                if "artifact_ids" in step:
                    artifact_ids = [artifact_id for artifact_id in step["artifact_ids"] if artifact_id in artifact_ids]
                elif step.get("artifact_id"):
                    artifact_ids = [artifact_id for artifact_id in artifact_ids if artifact_id == step["artifact_id"]]
                for artifact_id in artifact_ids:
                    transformer = self.load_artifact(artifact_id)
                    if idx in target_steps:
                        target_transformers.append(transformer)
                    else:
                        from nirs4all.pipeline.execution.executor import _StepArtifactValue
                        if isinstance(transformer, _StepArtifactValue) and transformer.replay is not None:
                            X_current = transformer.replay.transform(X_current)
                            break
                        X_current = _transform_with_optional_wavelengths(transformer, X_current)
            elif step.get("stateless", False):
                # Stateless step -- skip (no artifact needed)
                pass

        raise RuntimeError("Chain has no model step")

    # =====================================================================
    # Private helpers for artifact reference management
    # =====================================================================

    def _delete_auxiliary_results(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str | None = None,
        pipeline_ids: set[str] | None = None,
        chain_ids: set[str] | None = None,
        prediction_ids: set[str] | None = None,
    ) -> int:
        """Cascade linked analysis results before removing their referenced rows."""
        conditions = []
        params: list[str] = []
        if run_id is not None:
            conditions.extend([
                "run_id = ?",
                "pipeline_id IN (SELECT pipeline_id FROM pipelines WHERE run_id = ?)",
                "chain_id IN (SELECT chain_id FROM chains WHERE pipeline_id IN (SELECT pipeline_id FROM pipelines WHERE run_id = ?))",
            ])
            params.extend([run_id] * 3)
            prediction_ids = {row[0] for row in conn.execute(
                "SELECT prediction_id FROM predictions WHERE pipeline_id IN (SELECT pipeline_id FROM pipelines WHERE run_id = ?)", [run_id],
            )}
        for column, ids in (("pipeline_id", pipeline_ids), ("chain_id", chain_ids)):
            if ids:
                conditions.append(f"{column} IN ({', '.join('?' for _ in ids)})")
                params.extend(sorted(ids))
        common_where = " OR ".join(conditions) or "0"
        if prediction_ids:
            conditions.append(f"prediction_id IN ({', '.join('?' for _ in prediction_ids)})")
        where = " OR ".join(conditions) or "0"
        all_params = [*params, *sorted(prediction_ids or ())]
        total = conn.execute(
            f"DELETE FROM robustness_results WHERE {where} OR conformal_id IN (SELECT conformal_id FROM conformal_results WHERE {where})",
            all_params * 2,
        ).rowcount
        total += conn.execute(f"DELETE FROM conformal_results WHERE {where}", all_params).rowcount
        total += conn.execute(f"DELETE FROM tuning_results WHERE {common_where}", params).rowcount
        return total

    def _ensure_chain_artifact_refcounts(self, conn: sqlite3.Connection) -> None:
        """Repair historical registration undercounts before releasing chain references."""
        from collections import Counter

        counts: Counter[str] = Counter()
        for row in conn.execute("SELECT fold_artifacts, shared_artifacts FROM chains"):
            counts.update(self._collect_artifact_ids_from_chain_row(dict(row)))
        conn.executemany(
            "UPDATE artifacts SET ref_count = MAX(ref_count, ?) WHERE artifact_id = ?",
            [(count, aid) for aid, count in counts.items()],
        )

    def _collect_artifact_ids_from_chain_row(self, row: dict) -> set[str]:
        """Extract all artifact IDs referenced by a chain row."""
        ids: set[str] = set()
        fold_artifacts = _from_json(row.get("fold_artifacts")) if isinstance(row.get("fold_artifacts"), str) else row.get("fold_artifacts")
        shared_artifacts = _from_json(row.get("shared_artifacts")) if isinstance(row.get("shared_artifacts"), str) else row.get("shared_artifacts")
        if isinstance(fold_artifacts, dict):
            for v in fold_artifacts.values():
                if isinstance(v, str) and v:
                    ids.add(v)
        if isinstance(shared_artifacts, dict):
            for key, v in shared_artifacts.items():
                # Metadata keys (e.g. "_source_map") carry dict payloads, not artifact IDs.
                if str(key).startswith("_") and key != "_raw_input_predictor":
                    continue
                if isinstance(v, list):
                    for aid in v:
                        if isinstance(aid, str) and aid:
                            ids.add(aid)
                elif isinstance(v, str) and v:
                    ids.add(v)
        return ids

    def _prune_empty_chains(
        self,
        conn: Any,
        chain_ids: set[str],
    ) -> tuple[int, int, set[str]]:
        """Delete chains that no longer have predictions and refresh survivors."""
        deleted = 0
        updated = 0
        affected_pipeline_ids: set[str] = set()
        self._ensure_chain_artifact_refcounts(conn)

        for chain_id in chain_ids:
            remaining = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE chain_id = ?",
                [chain_id],
            ).fetchone()
            remaining_count = int(remaining[0]) if remaining else 0

            if remaining_count > 0:
                self.update_chain_summary(chain_id)
                updated += 1
                continue

            result = conn.execute(
                "SELECT pipeline_id, fold_artifacts, shared_artifacts FROM chains WHERE chain_id = ?",
                [chain_id],
            )
            row = result.fetchone()
            desc = result.description
            if row is None or not desc:
                continue

            columns = [d[0] for d in desc]
            row_dict = dict(zip(columns, row, strict=False))
            pipeline_id = row_dict.get("pipeline_id")
            if pipeline_id:
                affected_pipeline_ids.add(str(pipeline_id))

            self._delete_auxiliary_results(conn, chain_ids={chain_id})
            for aid in self._collect_artifact_ids_from_chain_row(row_dict):
                conn.execute(DECREMENT_ARTIFACT_REF, [aid])

            conn.execute(DELETE_CHAIN, [chain_id])
            deleted += 1

        return deleted, updated, affected_pipeline_ids

    def _prune_empty_pipelines(self, conn: Any, pipeline_ids: set[str]) -> int:
        """Delete pipelines that no longer have chains or predictions."""
        deleted = 0

        for pipeline_id in pipeline_ids:
            pred_row = conn.execute(
                "SELECT COUNT(*) FROM predictions WHERE pipeline_id = ?",
                [pipeline_id],
            ).fetchone()
            chain_row = conn.execute(
                "SELECT COUNT(*) FROM chains WHERE pipeline_id = ?",
                [pipeline_id],
            ).fetchone()
            pred_count = int(pred_row[0]) if pred_row else 0
            chain_count = int(chain_row[0]) if chain_row else 0
            if pred_count > 0 or chain_count > 0:
                continue

            self._delete_auxiliary_results(conn, pipeline_ids={pipeline_id})
            conn.execute(CASCADE_DELETE_PIPELINE_LOGS, [pipeline_id])
            conn.execute(DELETE_PIPELINE, [pipeline_id])
            deleted += 1

        return deleted

    def _decrement_artifact_refs_for_pipeline(self, pipeline_id: str) -> None:
        """Decrement ref counts for all artifacts referenced by chains in a pipeline."""
        with self._lock:
            conn = self._ensure_open()
            self._ensure_chain_artifact_refcounts(conn)
            result = conn.execute("SELECT fold_artifacts, shared_artifacts FROM chains WHERE pipeline_id = ?", [pipeline_id])
            desc = result.description
            chains = result.fetchall()
            if not chains or not desc:
                return
            columns = [d[0] for d in desc]
            for chain_row in chains:
                row_dict = dict(zip(columns, chain_row, strict=False))
                for aid in self._collect_artifact_ids_from_chain_row(row_dict):
                    conn.execute(DECREMENT_ARTIFACT_REF, [aid])

    def _decrement_artifact_refs_for_run(self, run_id: str) -> None:
        """Decrement ref counts for all artifacts referenced by chains in a run."""
        with self._lock:
            conn = self._ensure_open()
            self._ensure_chain_artifact_refcounts(conn)
            sql = "SELECT fold_artifacts, shared_artifacts FROM chains WHERE pipeline_id IN (SELECT pipeline_id FROM pipelines WHERE run_id = ?)"
            result = conn.execute(sql, [run_id])
            desc = result.description
            chains = result.fetchall()
            if not chains or not desc:
                return
            columns = [d[0] for d in desc]
            for chain_row in chains:
                row_dict = dict(zip(columns, chain_row, strict=False))
                for aid in self._collect_artifact_ids_from_chain_row(row_dict):
                    conn.execute(DECREMENT_ARTIFACT_REF, [aid])
