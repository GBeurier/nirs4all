"""SQLite-backed workspace storage of nirs4all 1.10.0, reduced to what the private engine and its tests call."""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import inspect
import io
import json
import logging
import random
import sqlite3
import sys
import threading
import time
import weakref
from collections.abc import Callable, Generator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np
import polars as pl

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


from .array_store import ArrayStore
from .store_queries import (
    COMPLETE_PIPELINE,
    COMPLETE_RUN,
    DECREMENT_ARTIFACT_REF,
    DELETE_PREDICTION,
    FAIL_PIPELINE,
    FAIL_RUN,
    GC_ARTIFACTS,
    GET_ARTIFACT,
    GET_ARTIFACT_BY_HASH,
    GET_CHAIN,
    GET_CHAINS_FOR_PIPELINE,
    GET_PIPELINE,
    GET_PREDICTION,
    INCREMENT_ARTIFACT_REF,
    INSERT_ARTIFACT,
    INSERT_CHAIN,
    INSERT_LOG,
    INSERT_PIPELINE,
    INSERT_PREDICTION,
    INSERT_RUN,
    UPDATE_CHAIN_SUMMARY,
    build_chain_predictions_query,
    build_chain_summary_query,
    build_prediction_query,
)
from .store_schema import SCHEMA_VERSION, create_schema

_MAX_RETRIES = 8
_BASE_DELAY = 0.15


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


def _canonical_optional_id(value: Any, label: str) -> str | None:
    """Return a caller-provided workspace id without stringification."""

    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a canonical non-empty string")
    return value


def _from_json(val: str | None) -> Any:
    """Deserialize a JSON string back to a Python object."""
    if val is None:
        return None
    return json.loads(val)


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


    def __init__(self, workspace_path: Path, *, read_only: bool = False) -> None:
        self._read_only = read_only
        self._workspace_path = Path(workspace_path)
        if not read_only:
            self._workspace_path.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._atexit_callback: Callable[[], None] | None = None

        sqlite_path = self._workspace_path / "store.sqlite"

        # The current SDK owns native projects. Never write next to one.
        if (self._workspace_path / "catalog.sqlite").exists():
            raise RuntimeError(f"The private 1.10.0 store cannot open the native workspace {self._workspace_path}")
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
        self._execute_with_retry(COMPLETE_RUN, [_to_json(summary), run_id])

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


    # =====================================================================
    # Robustness report management
    # =====================================================================


    # =====================================================================
    # Native tuning result management
    # =====================================================================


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
            self._bulk_chain_setup_temp_table(conn, chain_ids)
            self._bulk_chain_update_scalar_fields(conn)
            self._bulk_chain_update_cv_scores(conn)
            conn.execute("DROP TABLE IF EXISTS _bulk_chain_ids")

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
        return self._fetch_pl(sql, params)


    # =====================================================================
    # Queries -- Logs
    # =====================================================================


    # =====================================================================
    # Projects
    # =====================================================================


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


    # =====================================================================
    # Deletion and cleanup
    # =====================================================================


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
            from nirs4all.pipeline.storage.artifacts.artifact_registry import ArtifactRegistry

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

        from nirs4all.data.fitted_folds import combine_fitted_folds, fitted_transform, restore_targets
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

        def _transform_with_optional_wavelengths(transformer: Any, X_in: np.ndarray) -> np.ndarray:
            """Use the same numeric output contract as training, including sparse outputs."""
            from nirs4all.utils.transform_output import normalize_transform_output

            def normalize(output: Any) -> np.ndarray:
                return cast(np.ndarray, np.asarray(normalize_transform_output(output, type(transformer).__name__)))

            transform = fitted_transform(transformer)
            if wavelengths is None:
                return normalize(transform(X_in))

            supports_wavelengths = False
            try:
                params = inspect.signature(transform).parameters
                supports_wavelengths = "wavelengths" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            except (TypeError, ValueError):
                supports_wavelengths = False

            if supports_wavelengths or hasattr(transformer, "_requires_wavelengths"):
                return normalize(transform(X_in, wavelengths=wavelengths))

            return normalize(transform(X_in))

        for position, step in enumerate(steps):
            idx = step["step_idx"]

            if position == model_position:
                # Refit model: single canonical refit artifact, direct prediction
                refit_artifact_id = fold_artifacts.get("fold_final") or fold_artifacts.get("final")
                if refit_artifact_id:
                    model = models["fold_final"] if "fold_final" in models else models["final"]
                    return restore_targets(model.predict(X_current), target_transformers)

                if not models:
                    raise RuntimeError("Chain has no fold model artifacts")
                fitted = list(models.values())
                return restore_targets(combine_fitted_folds(fitted, [model.predict(X_current) for model in fitted]), target_transformers)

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

