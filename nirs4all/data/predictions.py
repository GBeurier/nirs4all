"""Store-backed predictions management.

This module provides the ``Predictions`` facade for accumulating, ranking,
filtering, and exporting prediction records.  After the SQLite storage migration the class was rewritten to work exclusively with
:class:`~nirs4all.pipeline.storage.workspace_store.WorkspaceStore`.

When a *store* is supplied (normal execution path), every call to
:meth:`add_prediction` buffers the record in memory and
:meth:`flush` writes the buffer to the database.  Query methods
(``top``, ``filter_predictions``, ``get_best``, ...) delegate to the
store's columnar query engine.

When *no store* is supplied (lightweight / test usage), the class
operates in a purely in-memory mode backed by a Polars DataFrame,
preserving backward compatibility for code that creates
``Predictions()`` without a workspace.
"""

from __future__ import annotations

import contextlib
import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, cast
from uuid import uuid4

import numpy as np
import polars as pl

from nirs4all.core import metrics as evaluator
from nirs4all.core.logging import get_logger
from nirs4all.core.task_type import matches_task_type

from ._predictions.result import PredictionResult, PredictionResultsList
from ._predictions.target_codec import decode_target_array

if TYPE_CHECKING:
    from nirs4all.api.result import PredictResult
    from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

logger = get_logger(__name__)

__all__ = ["MergeReport", "Predictions", "PredictionResult", "PredictionResultsList"]

_PREDICTION_ARRAY_KEYS = {"y_true", "y_pred", "y_proba", "X", "spectra"}

# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MergeReport:
    """Report returned by :meth:`Predictions.merge_stores`."""

    total_sources: int = 0
    predictions_merged: int = 0
    conflicts_resolved: int = 0
    datasets_merged: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    """Handle numpy scalars for json.dumps."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


from nirs4all.core.metrics import infer_ascending as _infer_ascending

_CASE_INSENSITIVE_COLS = {"model_name", "model_classname", "preprocessings", "dataset_name", "config_name"}


def _make_group_key(row: dict[str, Any], group_by: list[str]) -> tuple:
    """Create a hashable group key from row values.

    String columns in :data:`_CASE_INSENSITIVE_COLS` are lowered for
    case-insensitive grouping.  List values are converted to tuples.
    """
    parts: list[Any] = []
    for col in group_by:
        val = row.get(col)
        if val is None:
            parts.append(None)
        elif isinstance(val, str) and col in _CASE_INSENSITIVE_COLS:
            parts.append(val.lower())
        elif isinstance(val, list):
            parts.append(tuple(val))
        else:
            parts.append(val)
    return tuple(parts)


def _build_prediction_row(
    *,
    dataset_name: str,
    dataset_path: str = "",
    config_name: str = "",
    config_path: str = "",
    pipeline_uid: str | None = None,
    step_idx: int = 0,
    op_counter: int = 0,
    model_name: str = "",
    model_classname: str = "",
    model_path: str = "",
    fold_id: str | int | None = None,
    sample_indices: list[int] | np.ndarray | None = None,
    weights: list[float] | np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
    partition: str = "",
    y_true: np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
    y_proba: np.ndarray | None = None,
    X: np.ndarray | None = None,
    spectra: np.ndarray | None = None,
    result_metadata: dict[str, Any] | None = None,
    val_score: float | None = None,
    test_score: float | None = None,
    train_score: float | None = None,
    metric: str = "mse",
    task_type: str = "regression",
    n_samples: int = 0,
    n_features: int = 0,
    preprocessings: str = "",
    best_params: dict[str, Any] | None = None,
    scores: dict[str, dict[str, float]] | None = None,
    branch_id: int | None = None,
    branch_path: list[int] | None = None,
    branch_name: str | None = None,
    exclusion_count: int | None = None,
    exclusion_rate: float | None = None,
    model_artifact_id: str | None = None,
    trace_id: str | None = None,
    refit_context: str | None = None,
    target_processing: str = "",
) -> dict[str, Any]:
    """Normalise add_prediction kwargs into a flat dict with a generated id."""
    pred_id = str(uuid4())[:16]
    return {
        "id": pred_id,
        "dataset_name": dataset_name,
        "dataset_path": dataset_path,
        "config_name": config_name,
        "config_path": config_path,
        "pipeline_uid": pipeline_uid or "",
        "step_idx": step_idx,
        "op_counter": op_counter,
        "model_name": model_name,
        "model_classname": model_classname,
        "model_path": model_path,
        "fold_id": str(fold_id) if fold_id is not None else "",
        "sample_indices": (sample_indices.tolist() if isinstance(sample_indices, np.ndarray) else sample_indices) if sample_indices is not None else [],
        "weights": (weights.tolist() if isinstance(weights, np.ndarray) else weights) if weights is not None else [],
        "metadata": metadata if metadata is not None else {},
        "partition": partition,
        "y_true": y_true if y_true is not None else np.array([]),
        "y_pred": y_pred if y_pred is not None else np.array([]),
        "y_proba": y_proba if y_proba is not None else np.array([]),
        "X": X if X is not None else np.array([]),
        "spectra": spectra if spectra is not None else np.array([]),
        "result_metadata": result_metadata if result_metadata is not None else {},
        "val_score": val_score,
        "test_score": test_score,
        "train_score": train_score,
        "metric": metric,
        "task_type": task_type,
        "n_samples": n_samples,
        "n_features": n_features,
        "preprocessings": preprocessings,
        "best_params": best_params if best_params is not None else {},
        "scores": scores if scores is not None else {},
        "branch_id": branch_id,
        "branch_path": branch_path,
        "branch_name": branch_name or "",
        "exclusion_count": exclusion_count,
        "exclusion_rate": exclusion_rate,
        "model_artifact_id": model_artifact_id or "",
        "trace_id": trace_id or "",
        "refit_context": refit_context,
        "target_processing": target_processing or "",
        "created_at": datetime.now().isoformat(),
    }


# ---------------------------------------------------------------------------
# Predictions facade
# ---------------------------------------------------------------------------


class Predictions:
    """Facade for prediction management.

    When constructed with a :class:`WorkspaceStore`, prediction records are
    buffered in memory during pipeline execution and flushed to SQLite at
    the end of each pipeline via :meth:`flush`.  Queries delegate to the
    store's columnar engine.

    When constructed *without* a store (``Predictions()``), the class
    operates in a lightweight in-memory mode backed by a list of dicts.
    This preserves backward compatibility for code that creates bare
    ``Predictions`` instances (tests, visualisation adapters, the webapp).

    Args:
        db_path: Path to a workspace directory, ``.sqlite`` or ``.duckdb``
            file, or ``.parquet`` file.  Auto-detects the mode:

            - Directory or ``.sqlite``/``.duckdb`` file → opens a
              :class:`WorkspaceStore`, loads predictions, keeps store ref.
            - ``.parquet`` file → portable mode: loads arrays into the
              in-memory buffer without a store.
        dataset_name: Optional dataset filter when loading from store.
        load_arrays: If ``True``, load y_true/y_pred arrays when opening
            a store or parquet file.
        store: Optional :class:`WorkspaceStore` for pipeline execution.

    Examples:
        >>> # In-memory mode (lightweight)
        >>> pred = Predictions()
        >>> pred.add_prediction(dataset_name="wheat", model_name="PLS", ...)

        >>> # Open from workspace path
        >>> pred = Predictions("workspace/")

        >>> # Open from .parquet file (portable mode)
        >>> pred = Predictions("wheat.parquet")

        >>> # Store-backed mode (pipeline execution)
        >>> from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
        >>> store = WorkspaceStore(Path("workspace"))
        >>> pred = Predictions(store=store)
        >>> pred.add_prediction(...)
        >>> pred.flush(pipeline_id="abc")
    """

    # Concrete store class (WorkspaceStore) injected by the pipeline layer at import
    # time via register_store_backend(). Lets the data layer open a store from a path
    # without importing pipeline, so the data -> pipeline runtime dependency is gone.
    _store_backend: ClassVar[type[WorkspaceStore] | None] = None

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        dataset_name: str | None = None,
        load_arrays: bool = True,
        store: WorkspaceStore | None = None,
    ) -> None:
        self._store = store
        self._owns_store = False
        self._workspace_path: Path | None = None
        # In-memory buffer for predictions accumulated during a pipeline run.
        self._buffer: list[dict[str, Any]] = []
        # Dataset repetition column for by_repetition=True resolution
        self._dataset_repetition: str | None = None
        # Dataset-level aggregation defaults for visualization helpers
        self._dataset_aggregate: str | None = None
        self._dataset_aggregate_method: str | None = None
        self._dataset_aggregate_exclude_outliers: bool = False

        if db_path is not None:
            self._open_from_path(Path(db_path), dataset_name=dataset_name, load_arrays=load_arrays)

    # ------------------------------------------------------------------
    # Path auto-detection
    # ------------------------------------------------------------------

    def _open_from_path(
        self,
        path: Path,
        *,
        dataset_name: str | None = None,
        load_arrays: bool = True,
    ) -> None:
        """Open a workspace or parquet file from *path*."""
        if path.suffix == ".parquet":
            self._load_portable_parquet(path)
        elif path.suffix in (".duckdb", ".sqlite"):
            # Derive workspace dir from the DB file location
            self._open_store(path.parent, dataset_name=dataset_name, load_arrays=load_arrays)
        else:
            # Assume it's a workspace directory
            self._open_store(path, dataset_name=dataset_name, load_arrays=load_arrays)

    def _open_store(
        self,
        workspace_path: Path,
        *,
        dataset_name: str | None = None,
        load_arrays: bool = True,
    ) -> None:
        """Open a WorkspaceStore, load predictions into the buffer, then close.

        The store is closed immediately after loading so that the DB
        connection is not held open for the lifetime of this object.
        The workspace path is stored for operations that need to
        re-open the store (e.g. ``store_stats``).
        """
        backend = self._require_store_backend()
        store = backend(workspace_path)
        self._workspace_path = workspace_path
        try:
            df = store.query_predictions(dataset_name=dataset_name)
            if not df.is_empty():
                self._populate_buffer_from_store(store, df, load_arrays=load_arrays)
                self._restore_workspace_context(store, df)
        finally:
            store.close()

    def _load_portable_parquet(self, path: Path) -> None:
        """Load a standalone .parquet file into the in-memory buffer."""
        df = pl.read_parquet(path)
        if df.is_empty():
            return

        for row in df.iter_rows(named=True):
            y_true = decode_target_array(row, "y_true")
            y_pred = decode_target_array(row, "y_pred")
            y_proba = None
            if row.get("y_proba") is not None:
                y_proba = np.array(row["y_proba"], dtype=np.float64)
                shape = row.get("y_proba_shape")
                if shape is not None and len(shape) > 1:
                    with contextlib.suppress(ValueError):
                        y_proba = y_proba.reshape(shape)

            sample_indices = None
            if row.get("sample_indices") is not None:
                sample_indices = np.array(row["sample_indices"], dtype=np.int64)

            # Restore per-sample metadata from JSON
            metadata: dict[str, Any] = {}
            raw_meta = row.get("sample_metadata")
            if raw_meta is not None and isinstance(raw_meta, str):
                with contextlib.suppress(json.JSONDecodeError, TypeError):
                    metadata = json.loads(raw_meta)

            result_metadata: dict[str, Any] = {}
            raw_result_metadata = row.get("result_metadata")
            if raw_result_metadata is not None:
                result_metadata = json.loads(raw_result_metadata)
                if not isinstance(result_metadata, dict):
                    raise ValueError("portable result_metadata must be a JSON object")

            self.add_prediction(
                dataset_name=row.get("dataset_name", ""),
                model_name=row.get("model_name", ""),
                fold_id=row.get("fold_id", ""),
                partition=row.get("partition", ""),
                metric=row.get("metric", ""),
                val_score=row.get("val_score"),
                task_type=row.get("task_type", "regression"),
                y_true=y_true,
                y_pred=y_pred,
                y_proba=y_proba,
                sample_indices=sample_indices,
                metadata=metadata,
                result_metadata=result_metadata,
            )

    def _populate_buffer_from_store(
        self,
        store: WorkspaceStore,
        df: pl.DataFrame,
        *,
        load_arrays: bool = True,
    ) -> None:
        """Populate the in-memory buffer from a query result DataFrame.

        When *load_arrays* is ``True``, prediction arrays are loaded in
        batch (one ``load_batch`` call per dataset) instead of one
        ``load_single`` call per prediction row.
        """
        import json as _json

        # Batch-load all arrays grouped by dataset_name
        arrays_by_id: dict[str, dict[str, Any]] = {}
        if load_arrays:
            # Group prediction IDs by dataset name for efficient Parquet reads
            groups: dict[str, list[str]] = {}
            for row in df.iter_rows(named=True):
                ds = row.get("dataset_name", "")
                groups.setdefault(ds, []).append(row["prediction_id"])
            for ds_name, pred_ids in groups.items():
                batch = store.array_store.load_batch(pred_ids, dataset_name=ds_name)
                arrays_by_id.update(batch)

        # Reload chain-level metadata that is not persisted on prediction rows,
        # such as model_step_idx used for variant-specific lookups after reload.
        chain_context_by_id: dict[str, dict[str, Any]] = {}
        config_name_by_pipeline: dict[str, str] = {}
        refit_selection_by_chain = {
            str(row["chain_id"]): row["val_score"]
            for row in df.iter_rows(named=True)
            if str(row.get("fold_id")) == "final_agg"
            and row.get("chain_id") is not None
            and row.get("val_score") is not None
        }
        if "pipeline_id" in df.columns and "chain_id" in df.columns:
            pipeline_ids = {str(pipeline_id) for pipeline_id in df["pipeline_id"].to_list() if pipeline_id is not None and str(pipeline_id)}
            for pipeline_id in pipeline_ids:
                pipeline = store.get_pipeline(pipeline_id)
                if pipeline is not None and isinstance(pipeline.get("name"), str):
                    config_name_by_pipeline[pipeline_id] = pipeline["name"]
                chains_df = store.get_chains_for_pipeline(pipeline_id)
                if chains_df.is_empty():
                    continue
                for chain_row in chains_df.iter_rows(named=True):
                    chain_id = chain_row.get("chain_id")
                    if chain_id is None or not str(chain_id):
                        continue

                    branch_path = chain_row.get("branch_path")
                    if isinstance(branch_path, str):
                        try:
                            branch_path = _json.loads(branch_path)
                        except (json.JSONDecodeError, TypeError):
                            branch_path = None

                    chain_context_by_id[str(chain_id)] = {
                        "step_idx": chain_row.get("model_step_idx"),
                        "branch_path": branch_path if isinstance(branch_path, list) else None,
                    }

        for row in df.iter_rows(named=True):
            pred_id = row["prediction_id"]
            chain_id = row.get("chain_id")
            chain_context = chain_context_by_id.get(str(chain_id), {}) if chain_id is not None else {}

            y_true = y_pred = y_proba = sample_indices = None
            X = spectra = None
            result_metadata: dict[str, Any] = {}
            metadata: dict[str, Any] = {}
            if load_arrays:
                arrays = arrays_by_id.get(pred_id)
                if arrays:
                    y_true = arrays.get("y_true")
                    y_pred = arrays.get("y_pred")
                    y_proba = arrays.get("y_proba")
                    X = arrays.get("X")
                    spectra = arrays.get("spectra")
                    sample_indices = arrays.get("sample_indices")
                    raw_meta = arrays.get("sample_metadata")
                    metadata = raw_meta if isinstance(raw_meta, dict) else {}
                    raw_result_metadata = arrays.get("result_metadata")
                    result_metadata = raw_result_metadata if isinstance(raw_result_metadata, dict) else {}
                    if result_metadata:
                        metadata["result_metadata"] = result_metadata
                    for replay_key in (
                        "conformal_guarantee_status",
                        "calibration_replay_source",
                        "tuning_calibration_source",
                        "robustness_evidence",
                    ):
                        replay_value = arrays.get(replay_key)
                        if replay_value is not None:
                            metadata[replay_key] = replay_value
                    if X is not None:
                        metadata["X"] = X
                    if spectra is not None:
                        metadata["spectra"] = spectra

            scores = row.get("scores")
            if isinstance(scores, str):
                try:
                    scores = _json.loads(scores)
                except (json.JSONDecodeError, TypeError):
                    scores = None

            best_params = row.get("best_params")
            if isinstance(best_params, str):
                try:
                    best_params = _json.loads(best_params)
                except (json.JSONDecodeError, TypeError):
                    best_params = None

            step_idx = chain_context.get("step_idx")
            projection = result_metadata.get("dagml_projection")
            if step_idx == -1 and isinstance(projection, dict):
                step_idx = projection.get("step_idx", step_idx)
            if isinstance(step_idx, str):
                step_idx = int(step_idx) if step_idx.isdigit() else 0
            elif step_idx is None:
                step_idx = 0

            val_score = row.get("val_score")
            if str(row.get("fold_id")) == "final" and val_score is None and chain_id is not None:
                val_score = refit_selection_by_chain.get(str(chain_id))

            self.add_prediction(
                dataset_name=row.get("dataset_name", ""),
                config_name=config_name_by_pipeline.get(str(row.get("pipeline_id") or ""), ""),
                pipeline_uid=row.get("pipeline_id", ""),
                step_idx=step_idx,
                model_name=row.get("model_name", ""),
                model_classname=row.get("model_class", ""),
                fold_id=row.get("fold_id", ""),
                partition=row.get("partition", ""),
                val_score=val_score,
                test_score=row.get("test_score"),
                train_score=row.get("train_score"),
                metric=row.get("metric", "rmse"),
                task_type=row.get("task_type", "regression"),
                n_samples=row.get("n_samples") or 0,
                n_features=row.get("n_features") or 0,
                preprocessings=row.get("preprocessings", ""),
                scores=scores,
                best_params=best_params,
                branch_id=row.get("branch_id"),
                branch_path=chain_context.get("branch_path"),
                branch_name=row.get("branch_name"),
                refit_context=row.get("refit_context"),
                y_true=y_true,
                y_pred=y_pred,
                y_proba=y_proba,
                sample_indices=sample_indices,
                metadata=metadata,
            )
            loaded_row = self._buffer[-1]
            loaded_row["id"] = pred_id
            loaded_row["prediction_id"] = pred_id
            loaded_row["pipeline_id"] = row.get("pipeline_id", "")
            loaded_row["chain_id"] = chain_id or ""
            if result_metadata:
                loaded_row["result_metadata"] = result_metadata
            for replay_key in (
                "conformal_guarantee_status",
                "calibration_replay_source",
                "tuning_calibration_source",
                "robustness_evidence",
            ):
                replay_value = metadata.get(replay_key)
                if replay_value is not None:
                    loaded_row[replay_key] = replay_value
            if X is not None:
                loaded_row["X"] = X
            if spectra is not None:
                loaded_row["spectra"] = spectra

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying store if this instance owns it."""
        if self._owns_store and self._store is not None:
            self._store.close()
            self._store = None
            self._owns_store = False

    def __enter__(self) -> Predictions:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _require_store(self) -> WorkspaceStore:
        """Return the store or raise RuntimeError."""
        if self._store is None:
            raise RuntimeError("This operation requires a workspace store (not available in portable/in-memory mode).")
        return self._store

    @classmethod
    def register_store_backend(cls, backend: type[WorkspaceStore]) -> None:
        """Register the concrete WorkspaceStore class used to open stores from a path.

        Called by the pipeline storage layer at import time. This inverts the
        data -> pipeline dependency: the data layer never imports WorkspaceStore at
        runtime; the pipeline layer (which legitimately sits above data) injects it.
        """
        cls._store_backend = backend

    @classmethod
    def _require_store_backend(cls) -> type[WorkspaceStore]:
        """Return the registered WorkspaceStore class, or raise if it is unavailable."""
        if cls._store_backend is None:
            raise RuntimeError("WorkspaceStore backend is not registered. Import nirs4all (or nirs4all.pipeline) before opening a store from a path.")
        return cls._store_backend

    # =========================================================================
    # LOADING FROM WORKSPACE
    # =========================================================================

    @classmethod
    def from_workspace(
        cls,
        workspace_path: str | Path,
        *,
        dataset_name: str | None = None,
        load_arrays: bool = True,
    ) -> Predictions:
        """Load predictions from a workspace store.

        Opens the workspace store, queries all predictions (with optional
        dataset filter), loads associated arrays (y_true, y_pred), closes
        the store, and returns a pure in-memory ``Predictions`` instance.

        Args:
            workspace_path: Path to the workspace directory containing
                the metadata store (``store.sqlite``).
            dataset_name: Optional dataset name filter.
            load_arrays: If ``True`` (default), load y_true/y_pred arrays
                for each prediction.  Set to ``False`` for metadata-only
                queries (faster, but no scatter/residual plots).

        Returns:
            A ``Predictions`` instance with the buffer populated from
            the store.  The store is closed; the instance is purely
            in-memory.

        Example:
            >>> predictions = Predictions.from_workspace("workspace")
            >>> predictions.top(5)
        """
        return cls(workspace_path, dataset_name=dataset_name, load_arrays=load_arrays)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> Predictions:
        """Open predictions from a file with auto-detection.

        Accepts a workspace directory, ``.sqlite`` or ``.duckdb`` file,
        or ``.parquet`` file and delegates to the constructor.

        Args:
            path: Path to workspace dir, ``.sqlite``, ``.duckdb``,
                or ``.parquet``.
            **kwargs: Forwarded to ``__init__`` (``dataset_name``,
                ``load_arrays``).

        Returns:
            A ``Predictions`` instance.
        """
        return cls(path, **kwargs)

    @classmethod
    def from_parquet(cls, parquet_path: str | Path) -> Predictions:
        """Load predictions from a standalone Parquet file.

        The Parquet file must contain the portable columns written by
        :class:`~nirs4all.pipeline.storage.array_store.ArrayStore`
        (prediction_id, dataset_name, model_name, fold_id, partition,
        metric, val_score, task_type, y_true, y_pred, etc.).

        The returned instance operates in portable mode (no store).
        Maintenance methods that require a store will raise
        ``RuntimeError``.

        Args:
            parquet_path: Path to the ``.parquet`` file.

        Returns:
            A ``Predictions`` instance in portable mode.
        """
        return cls(parquet_path)

    @classmethod
    def _load_from_store(
        cls,
        store: WorkspaceStore,
        *,
        dataset_name: str | None = None,
        load_arrays: bool = True,
    ) -> Predictions:
        """Load predictions from an open WorkspaceStore.

        Args:
            store: An open WorkspaceStore instance.
            dataset_name: Optional dataset name filter.
            load_arrays: If True, load y_true/y_pred arrays.

        Returns:
            A Predictions instance with buffer populated.
        """
        predictions = cls()

        df = store.query_predictions(dataset_name=dataset_name)
        if df.is_empty():
            return predictions

        predictions._populate_buffer_from_store(store, df, load_arrays=load_arrays)
        predictions._restore_workspace_context(store, df)
        return predictions

    # =========================================================================
    # DATASET CONTEXT
    # =========================================================================

    def set_repetition_column(self, column: str | None) -> None:
        """Set the dataset repetition column for by_repetition=True resolution.

        This is typically called automatically when a SpectroDataset with a
        defined repetition column is used in pipeline execution.

        Args:
            column: Metadata column name identifying repetitions, or None.

        Example:
            >>> predictions.set_repetition_column("Sample_ID")
            >>> # Now by_repetition=True will use "Sample_ID" column
            >>> predictions.top(5, by_repetition=True)
        """
        self._dataset_repetition = column

    @property
    def repetition_column(self) -> str | None:
        """Get the dataset repetition column if set.

        Returns:
            The repetition column name from dataset context, or None.
        """
        return self._dataset_repetition

    def set_aggregate_context(
        self,
        column: str | None,
        method: str | None = None,
        exclude_outliers: bool = False,
    ) -> None:
        """Set dataset-level aggregation defaults for visualization.

        Args:
            column: Default aggregation column or ``"y"``.
            method: Aggregation method (``"mean"``, ``"median"``, ``"vote"``).
            exclude_outliers: Whether aggregated views exclude outliers.
        """
        self._dataset_aggregate = column
        self._dataset_aggregate_method = method
        self._dataset_aggregate_exclude_outliers = bool(exclude_outliers)

    @property
    def aggregate_column(self) -> str | None:
        """Get the dataset-level default aggregation column, if available."""
        return self._dataset_aggregate

    @property
    def aggregate_method(self) -> str | None:
        """Get the dataset-level default aggregation method, if available."""
        return self._dataset_aggregate_method

    @property
    def aggregate_exclude_outliers(self) -> bool:
        """Get the dataset-level default outlier exclusion flag."""
        return self._dataset_aggregate_exclude_outliers

    @staticmethod
    def _normalize_workspace_context(
        context: dict[str, Any],
    ) -> tuple[str | None, str | None, str | None, bool]:
        """Normalize run-stored aggregation context for one dataset entry."""
        repetition = context.get("repetition")
        repetition_value = repetition if isinstance(repetition, str) and repetition else None

        aggregate = context.get("aggregate")
        if aggregate is True:
            aggregate_value = "y"
        elif isinstance(aggregate, str) and aggregate:
            aggregate_value = aggregate
        else:
            aggregate_value = None

        if repetition_value is None and aggregate_value not in (None, "y"):
            repetition_value = aggregate_value
        if aggregate_value is None and repetition_value is not None:
            aggregate_value = repetition_value

        method = context.get("aggregate_method")
        method_value = method if isinstance(method, str) and method else None
        exclude_outliers = bool(context.get("aggregate_exclude_outliers", False))
        return repetition_value, aggregate_value, method_value, exclude_outliers

    def _restore_workspace_context(
        self,
        store: WorkspaceStore,
        df: pl.DataFrame,
    ) -> None:
        """Restore dataset-level aggregation context from workspace run metadata."""
        if df.is_empty() or "pipeline_id" not in df.columns:
            return

        pipeline_ids = {str(pipeline_id) for pipeline_id in df["pipeline_id"].to_list() if pipeline_id is not None and str(pipeline_id)}
        if not pipeline_ids:
            return

        dataset_names = {str(dataset_name) for dataset_name in df["dataset_name"].to_list() if dataset_name is not None and str(dataset_name)}
        if not dataset_names:
            return

        contexts: list[dict[str, Any]] = []
        seen_run_ids: set[str] = set()

        for pipeline_id in pipeline_ids:
            pipeline = store.get_pipeline(pipeline_id)
            if not pipeline:
                continue

            run_id = pipeline.get("run_id")
            if not isinstance(run_id, str) or not run_id or run_id in seen_run_ids:
                continue
            seen_run_ids.add(run_id)

            run = store.get_run(run_id)
            if not run:
                continue

            datasets = run.get("datasets")
            if not isinstance(datasets, list):
                continue

            for dataset_entry in datasets:
                if not isinstance(dataset_entry, dict):
                    continue
                dataset_name = dataset_entry.get("name")
                if isinstance(dataset_name, str) and dataset_name in dataset_names:
                    contexts.append(dataset_entry)

        if not contexts:
            return

        repetition_values: set[str] = set()
        aggregate_values: set[str] = set()
        method_values: set[str] = set()
        exclude_outliers_values: set[bool] = set()

        for context in contexts:
            repetition, aggregate, method, exclude_outliers = self._normalize_workspace_context(context)
            if repetition is not None:
                repetition_values.add(repetition)
            if aggregate is not None:
                aggregate_values.add(aggregate)
            if method is not None:
                method_values.add(method)
            exclude_outliers_values.add(exclude_outliers)

        if len(repetition_values) == 1:
            self._dataset_repetition = next(iter(repetition_values))
        if len(aggregate_values) == 1:
            self._dataset_aggregate = next(iter(aggregate_values))
        if len(method_values) == 1:
            self._dataset_aggregate_method = next(iter(method_values))
        if len(exclude_outliers_values) == 1:
            self._dataset_aggregate_exclude_outliers = next(iter(exclude_outliers_values))

    # =========================================================================
    # CORE CRUD OPERATIONS
    # =========================================================================

    def add_prediction(
        self,
        dataset_name: str,
        dataset_path: str = "",
        config_name: str = "",
        config_path: str = "",
        pipeline_uid: str | None = None,
        step_idx: int = 0,
        op_counter: int = 0,
        model_name: str = "",
        model_classname: str = "",
        model_path: str = "",
        fold_id: str | int | None = None,
        sample_indices: list[int] | np.ndarray | None = None,
        weights: list[float] | np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
        partition: str = "",
        y_true: np.ndarray | None = None,
        y_pred: np.ndarray | None = None,
        y_proba: np.ndarray | None = None,
        X: np.ndarray | None = None,
        spectra: np.ndarray | None = None,
        result_metadata: dict[str, Any] | None = None,
        val_score: float | None = None,
        test_score: float | None = None,
        train_score: float | None = None,
        metric: str = "mse",
        task_type: str = "regression",
        n_samples: int = 0,
        n_features: int = 0,
        preprocessings: str = "",
        best_params: dict[str, Any] | None = None,
        scores: dict[str, dict[str, float]] | None = None,
        branch_id: int | None = None,
        branch_path: list[int] | None = None,
        branch_name: str | None = None,
        exclusion_count: int | None = None,
        exclusion_rate: float | None = None,
        model_artifact_id: str | None = None,
        trace_id: str | None = None,
        refit_context: str | None = None,
        target_processing: str = "",
    ) -> str:
        """Add a single prediction to the in-memory buffer.

        The record is buffered locally.  Call :meth:`flush` to persist
        buffered predictions to the workspace store.

        Args:
            dataset_name: Dataset name.
            dataset_path: Path to dataset file.
            config_name: Configuration name.
            config_path: Path to config file.
            pipeline_uid: Unique pipeline identifier.
            step_idx: Pipeline step index.
            op_counter: Operation counter.
            model_name: Model name.
            model_classname: Model class name.
            model_path: Path to saved model.
            fold_id: Cross-validation fold ID (e.g. ``0``, ``"avg"``,
                ``"final"`` for refit).
            sample_indices: Indices of samples used.
            weights: Sample weights.
            metadata: Additional metadata.
            partition: Data partition (train/val/test).
            y_true: True labels.
            y_pred: Predicted labels.
            y_proba: Class probabilities (n_samples x n_classes).
            X: Row-aligned feature matrix to persist for spectral/OOD replay.
            spectra: Row-aligned spectra matrix to persist for spectral/OOD replay.
            result_metadata: Result-level metadata persisted alongside arrays
                (for example ``robustness_evidence`` with a predictor bundle).
            val_score: Validation score.
            test_score: Test score.
            train_score: Training score.
            metric: Metric name.
            task_type: Task type (classification/regression).
            n_samples: Number of samples.
            n_features: Number of features.
            preprocessings: Preprocessing steps applied.
            best_params: Best hyperparameters.
            scores: Dictionary of pre-computed scores per partition.
            branch_id: Branch identifier for pipeline branching.
            branch_path: List of branch indices for nested branching.
            branch_name: Human-readable branch name.
            exclusion_count: Number of excluded samples.
            exclusion_rate: Rate of excluded samples (0.0-1.0).
            model_artifact_id: Deterministic artifact ID.
            trace_id: Execution trace ID.
            refit_context: Refit context label. ``None`` for CV entries,
                ``"standalone"`` for standalone refit,
                ``"stacking"`` for stacking-context refit.
            target_processing: Target (y) processing chain name.

        Returns:
            Prediction ID (short UUID string).
        """
        row = _build_prediction_row(
            dataset_name=dataset_name,
            dataset_path=dataset_path,
            config_name=config_name,
            config_path=config_path,
            pipeline_uid=pipeline_uid,
            step_idx=step_idx,
            op_counter=op_counter,
            model_name=model_name,
            model_classname=model_classname,
            model_path=model_path,
            fold_id=fold_id,
            sample_indices=sample_indices,
            weights=weights,
            metadata=metadata,
            partition=partition,
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
            X=X,
            spectra=spectra,
            result_metadata=result_metadata,
            val_score=val_score,
            test_score=test_score,
            train_score=train_score,
            metric=metric,
            task_type=task_type,
            n_samples=n_samples,
            n_features=n_features,
            preprocessings=preprocessings,
            best_params=best_params,
            scores=scores,
            branch_id=branch_id,
            branch_path=branch_path,
            branch_name=branch_name,
            exclusion_count=exclusion_count,
            exclusion_rate=exclusion_rate,
            model_artifact_id=model_artifact_id,
            trace_id=trace_id,
            refit_context=refit_context,
            target_processing=target_processing,
        )
        self._buffer.append(row)
        return str(row["id"])

    # =========================================================================
    # FLUSH (store-backed mode)
    # =========================================================================

    def flush(
        self,
        pipeline_id: str | None = None,
        chain_id: str | None = None,
        *,
        store: WorkspaceStore | None = None,
        chain_id_resolver: Callable[[dict[str, Any]], str] | None = None,
        fold_id_override: str | None = None,
        refit_context_override: str | None = None,
    ) -> None:
        """Persist buffered predictions to the workspace store.

        Metadata is written row-by-row to SQLite via
        :meth:`WorkspaceStore.save_prediction`; arrays are accumulated and written
        in a single Parquet batch via :meth:`ArrayStore.save_batch`. Both happen
        inside one :meth:`WorkspaceStore.transaction` (joining an enclosing one when
        open), so a crash mid-flush rolls the SQLite metadata back and at worst
        leaves orphan Parquet arrays — never committed rows without arrays.

        Args:
            pipeline_id: Pipeline ID to associate predictions with.
            chain_id: Chain ID to associate predictions with.
            store: Optional store override. If omitted, uses the instance
                store passed at construction.
            chain_id_resolver: Optional callback that maps each buffered row
                to a chain ID. Used when predictions from multiple chains are
                persisted in one flush.
            fold_id_override: Optional fold-id override applied to all rows
                (used by refit persistence).
            refit_context_override: Optional refit-context override applied to
                all rows.
        """
        target_store = store or self._store
        if target_store is None or not self._buffer:
            return

        # Accumulate array records for batch Parquet write
        array_records: list[dict] = []

        # One transaction covers the row-by-row SQLite writes AND the Parquet batch:
        # a crash anywhere before COMMIT rolls the metadata back, so at worst the
        # Parquet write leaves orphan arrays (harmless: reads resolve through
        # SQLite) — never committed rows without arrays. Joins the orchestrator's
        # enclosing transaction when one is open.
        with target_store.transaction():
            for row in self._buffer:
                resolved_chain_id = chain_id or ""
                if chain_id_resolver is not None:
                    resolved = chain_id_resolver(row)
                    resolved_chain_id = "" if resolved is None else str(resolved)

                # Write chain_id back into the buffer row for downstream lookups
                row["chain_id"] = resolved_chain_id

                fold_id = fold_id_override if fold_id_override is not None else row["fold_id"]
                refit_context = refit_context_override if refit_context_override is not None else row.get("refit_context")

                pred_id = target_store.save_prediction(
                    pipeline_id=pipeline_id or "",
                    chain_id=resolved_chain_id,
                    dataset_name=row["dataset_name"],
                    model_name=row["model_name"],
                    model_class=row["model_classname"],
                    fold_id=str(fold_id),
                    partition=row["partition"],
                    val_score=row.get("val_score"),
                    test_score=row.get("test_score"),
                    train_score=row.get("train_score"),
                    metric=row["metric"],
                    task_type=row["task_type"],
                    n_samples=row["n_samples"],
                    n_features=row["n_features"],
                    scores=row.get("scores", {}),
                    best_params=row.get("best_params", {}),
                    branch_id=row.get("branch_id"),
                    branch_name=row.get("branch_name") or None,
                    exclusion_count=row.get("exclusion_count") or 0,
                    exclusion_rate=row.get("exclusion_rate") or 0.0,
                    preprocessings=row.get("preprocessings", ""),
                    prediction_id=row.get("id"),
                    refit_context=refit_context,
                )

                # Accumulate arrays for batch write
                y_true = row.get("y_true")
                y_pred = row.get("y_pred")
                y_proba = row.get("y_proba")
                X = row.get("X")
                spectra = row.get("spectra")
                sample_indices = row.get("sample_indices")
                weights = row.get("weights")
                result_metadata = row.get("result_metadata")

                has_y_true = y_true is not None and (isinstance(y_true, np.ndarray) and y_true.size > 0)
                has_y_pred = y_pred is not None and (isinstance(y_pred, np.ndarray) and y_pred.size > 0)
                has_X = X is not None and isinstance(X, np.ndarray) and X.size > 0
                has_spectra = spectra is not None and isinstance(spectra, np.ndarray) and spectra.size > 0
                has_sample_indices = sample_indices is not None and len(sample_indices) > 0
                has_weights = weights is not None and len(weights) > 0

                if has_y_true or has_y_pred or has_X or has_spectra:
                    array_records.append(
                        {
                            "prediction_id": pred_id,
                            "dataset_name": row["dataset_name"],
                            "model_name": row["model_name"],
                            "fold_id": str(fold_id),
                            "partition": row["partition"],
                            "metric": row["metric"],
                            "val_score": row.get("val_score"),
                            "task_type": row["task_type"],
                            "y_true": y_true if has_y_true else None,
                            "y_pred": y_pred if has_y_pred else None,
                            "y_proba": y_proba if (y_proba is not None and isinstance(y_proba, np.ndarray) and y_proba.size > 0) else None,
                            "X": X if has_X else None,
                            "spectra": spectra if has_spectra else None,
                            "sample_indices": np.array(sample_indices, dtype=np.int64) if has_sample_indices else None,
                            "weights": np.array(weights, dtype=np.float64) if has_weights else None,
                            "sample_metadata": row.get("metadata") or None,
                            "result_metadata": result_metadata if isinstance(result_metadata, dict) and result_metadata else None,
                        }
                    )

            # Batch write all arrays to Parquet (one write per dataset)
            if array_records:
                target_store.array_store.save_batch(array_records)

    # =========================================================================
    # RANKING OPERATIONS
    # =========================================================================

    def top(
        self,
        n: int,
        rank_metric: str = "",
        rank_partition: str = "val",
        score_scope: str = "all",
        display_metrics: list[str] | None = None,
        display_partition: str = "test",
        aggregate_partitions: bool = False,
        ascending: bool | None = None,
        group_by_fold: bool = False,
        by_repetition: bool | str | None = None,
        repetition_method: str | None = None,
        repetition_exclude_outliers: bool = False,
        group_by: str | list[str] | None = None,
        return_grouped: bool = False,
        task_type: str | None = None,
        evaluation_scope: str | None = None,
        reduction_plan: Any | None = None,
        **filters: Any,
    ) -> PredictionResultsList | dict[tuple, PredictionResultsList]:
        """Get top *n* predictions ranked by a metric.

        Operates on the in-memory buffer.  If a store is available *and*
        the buffer has been flushed, store results are merged, but the
        primary source is always the buffer (for in-pipeline queries the
        data has not been flushed yet).

        Args:
            n: Number of top models to return.  When ``group_by`` is set,
               this means top *n* **per group**.
            rank_metric: Metric to rank by.  Empty string uses the stored
               metric from the prediction record.
            rank_partition: Partition to rank on (default ``"val"``).
            score_scope: Controls how refit (final) entries interact with
               CV entries in ranking.  One of:

               - ``"refit"``: Only refit entries (``fold_id="final"``),
                 ranked by their selection score (``selection_score``).
                 ``"final"`` is an alias for ``"refit"``.
               - ``"folds"``: Only CV fold entries (exclude refit entries).
                 ``"cv"`` is an alias for ``"folds"``.
               - ``"all"``: All entries (refit + CV) ranked together
                 by score.  No special ordering — best score wins.
                 ``"mix"`` and ``"auto"`` are aliases for ``"all"``.
               - ``"flat"``: All entries ranked equally, no special
                 treatment for refit entries.

               Default is ``"all"``.  Simple pipelines without a refit
               phase have no ``fold_id="final"`` entries, so ``"all"``
               is the only default that returns something for them.
            display_metrics: Metrics to compute for display.
            display_partition: Partition to display results from.
            aggregate_partitions: If ``True``, add train/val/test dicts.
            ascending: Sort order.  ``None`` infers from metric.
            group_by_fold: If ``True``, select top *n* per fold, adding
                ``fold_id`` to any explicit ``group_by`` identity.
            by_repetition: Aggregate predictions by repetition column.
                - ``True``: Uses ``dataset.repetition`` from context
                  (requires :meth:`set_repetition_column` to be called).
                - ``str``: Explicit column name or ``"y"`` for target grouping.
                - ``False``/``None`` (default): No aggregation.
            repetition_method: Aggregation method for repetitions.
                ``"mean"`` (default), ``"median"``, or ``"vote"``.
            repetition_exclude_outliers: If ``True``, exclude outlier
                measurements before aggregating within each group.
            group_by: Group predictions by column(s) for ranking.
            return_grouped: Return dict of group->results.
            task_type: Filter by task type.  Supports aliases:
                ``"regression"``/``"reg"``, ``"classification"``/``"clf"``
                (matches both binary and multiclass), ``"binary"``,
                ``"multiclass"``.  ``None`` disables filtering.
            evaluation_scope: Optional unit level for ranking. ``"sample"``
                recomputes rank/display scores after aggregating rows by
                metadata column ``physical_sample_id`` when present. ``"row"``,
                ``"observation"`` and ``"combo"`` keep row-level ranking for now.
                ``None`` keeps legacy behaviour.
            reduction_plan: Optional explicit
                :class:`~nirs4all.data.reduction.ReductionPlan` (roadmap N4).
                When supplied **together with** ``by_repetition`` aggregation, the
                plan drives the repetition/sample aggregation ``method`` /
                ``exclude_outliers`` (``mean`` / ``median`` / ``vote`` / ``robust``).
                Ignored when no aggregation is active (legacy behaviour).
            **filters: Additional filter criteria.

        Returns:
            ``PredictionResultsList`` or grouped dict.
        """
        # Phase 1: resolve repetition options from caller args + dataset context.
        effective_by_repetition, effective_repetition_method, effective_repetition_exclude_outliers = self._resolve_repetition_options(by_repetition, repetition_method, repetition_exclude_outliers)

        # Phase 2: strip non-filter kwargs and normalise the score_scope alias.
        self._strip_non_filter_kwargs(filters)
        _scope_aliases = {"auto": "all", "mix": "all", "final": "refit", "cv": "folds"}
        effective_scope = _scope_aliases.get(score_scope, score_scope)

        # Phase 3: filter the in-memory buffer into matching candidate copies.
        candidates = self._collect_candidates(filters, effective_scope, rank_partition, task_type)

        # Phase 4: deduplicate refit (final) entries by model identity.
        candidates = self._dedupe_final_candidates(candidates, display_partition)
        if effective_scope == "refit" and any(row.get("stacking_role") == "meta" for row in candidates):
            candidates = [row for row in candidates if row.get("stacking_role") == "meta"]

        if not candidates:
            if return_grouped:
                return {}
            return PredictionResultsList([])

        effective_by_repetition = self._resolve_evaluation_scope_grouping(
            candidates,
            evaluation_scope=evaluation_scope,
            effective_by_repetition=effective_by_repetition,
        )
        if reduction_plan is not None and effective_by_repetition:
            from nirs4all.data.reduction import ReductionPlan

            if isinstance(reduction_plan, ReductionPlan):
                effective_repetition_method, effective_repetition_exclude_outliers = reduction_plan.as_repetition_aggregation()

        # Phase 5: warn on mixed task types and resolve the effective metric.
        self._warn_on_mixed_task_types(candidates, task_type, rank_metric)
        effective_metric = self._resolve_effective_metric(candidates, rank_metric)
        if effective_scope == "refit" and not rank_metric:
            effective_metric = candidates[0].get("selection_metric") or candidates[0].get("metric") or effective_metric

        # Determine sort direction
        if ascending is None:
            ascending = _infer_ascending(effective_metric)

        # Phase 6: compute rank scores, drop invalid ones, sort by score.
        candidates = self._rank_candidates(
            candidates,
            effective_metric,
            rank_partition,
            effective_scope,
            ascending,
            effective_by_repetition,
            effective_repetition_method,
            effective_repetition_exclude_outliers,
        )

        # Phase 7: apply group-by (top N per group) or plain top-N truncation.
        effective_group_by: list[str] | None = None
        if group_by is not None:
            effective_group_by = [group_by] if isinstance(group_by, str) else list(group_by)
        if group_by_fold and "fold_id" not in (effective_group_by or []):
            effective_group_by = [*(effective_group_by or []), "fold_id"]
        candidates = self._select_top_n(candidates, n, effective_group_by)

        # Phase 8: enrich the selected candidates into PredictionResult objects.
        by_rep_enrich = effective_by_repetition if isinstance(effective_by_repetition, str) else None
        enriched_results = [
            PredictionResult(
                self._enrich_result(
                    r,
                    display_metrics,
                    display_partition,
                    aggregate_partitions,
                    by_rep_enrich,
                    effective_repetition_method,
                    effective_repetition_exclude_outliers,
                )
            )
            for r in candidates
        ]

        # Preserve selection order: display scores must not select models.
        # Phase 9: return grouped dict or flat results list.
        if return_grouped and effective_group_by:
            grouped_out: dict[tuple[Any, ...], PredictionResultsList] = {}
            for res in enriched_results:
                group_key: tuple[Any, ...] | None = res.get("group_key")
                if group_key is not None:
                    if group_key not in grouped_out:
                        grouped_out[group_key] = PredictionResultsList([])
                    grouped_out[group_key].append(res)
            return grouped_out

        return PredictionResultsList(enriched_results)

    def _resolve_repetition_options(
        self,
        by_repetition: bool | str | None,
        repetition_method: str | None,
        repetition_exclude_outliers: bool,
    ) -> tuple[bool | str | None, str | None, bool]:
        """Resolve ``by_repetition=True`` against the dataset context.

        Returns the effective ``(by_repetition, repetition_method,
        repetition_exclude_outliers)`` triple.  ``by_repetition=True`` resolves
        to the dataset's repetition column, or to ``None`` (with a warning) when
        no column is available.  The other two are passed through unchanged.
        """
        effective_by_repetition: bool | str | None = by_repetition
        if effective_by_repetition is True:
            if self._dataset_repetition is None:
                warnings.warn(
                    "by_repetition=True specified but no repetition column available from dataset context. Use set_repetition_column() or pass an explicit column name. Skipping aggregation.",
                    UserWarning,
                    stacklevel=3,  # +1 frame: warning emitted from this helper, attribute to top()'s caller
                )
                effective_by_repetition = None
            else:
                effective_by_repetition = self._dataset_repetition
        return effective_by_repetition, repetition_method, repetition_exclude_outliers

    def _resolve_evaluation_scope_grouping(
        self,
        candidates: list[dict[str, Any]],
        *,
        evaluation_scope: str | None,
        effective_by_repetition: bool | str | None,
    ) -> bool | str | None:
        """Map ``evaluation_scope='sample'`` to canonical sample grouping.

        Existing explicit repetition/grouping settings win. This makes the N6
        sample-level path active for relation-aware predictions while preserving
        row-level legacy behaviour for records that do not carry
        ``physical_sample_id`` metadata.
        """
        from nirs4all.data.reduction import EvaluationScope, normalize_evaluation_scope

        scope = normalize_evaluation_scope(evaluation_scope)
        if scope is not EvaluationScope.SAMPLE or effective_by_repetition:
            return effective_by_repetition
        for row in candidates:
            metadata = row.get("metadata", {})
            if isinstance(metadata, dict) and "physical_sample_id" in metadata:
                return "physical_sample_id"
        return effective_by_repetition

    @staticmethod
    def _strip_non_filter_kwargs(filters: dict[str, Any]) -> None:
        """Remove known non-filter kwargs from ``filters`` in place."""
        _ = filters.pop("partition", None)
        _ = filters.pop("load_arrays", None)
        _ = filters.pop("higher_is_better", None)
        _ = filters.pop("rank_metric", None)
        _ = filters.pop("rank_partition", None)
        _ = filters.pop("aggregate_partitions", None)
        _ = filters.pop("ascending", None)
        _ = filters.pop("group_by_fold", None)
        _ = filters.pop("score_scope", None)
        _ = filters.pop("aggregate", None)
        _ = filters.pop("aggregate_method", None)
        _ = filters.pop("aggregate_exclude_outliers", None)

    def _collect_candidates(
        self,
        filters: dict[str, Any],
        effective_scope: str,
        rank_partition: str,
        task_type: str | None,
    ) -> list[dict[str, Any]]:
        """Filter the in-memory buffer into matching candidate copies.

        Each surviving buffer row is shallow-copied and tagged with
        ``is_final``.  Filtering covers ``_agg`` twins, score_scope,
        rank_partition, task_type, and the custom ``filters`` dict.
        """
        # Filter the in-memory buffer first, then copy only matching entries.
        # This avoids creating ~N shallow dict copies when only a fraction
        # of the buffer matches the filters.
        filter_items = list(filters.items())
        candidates: list[dict[str, Any]] = []
        for r in self._buffer:
            fold_id_str = str(r.get("fold_id", ""))
            # Persisted repetition-aggregated twins (suffix "_agg") are a
            # display-only companion for the webapp; library ranking uses
            # raw entries and computes aggregation on demand via by_repetition.
            if fold_id_str.endswith("_agg"):
                continue
            is_final = fold_id_str == "final"
            refit_context = r.get("refit_context")

            # Apply score_scope filtering
            if effective_scope == "refit" and not is_final:
                continue
            if effective_scope == "folds" and (is_final or refit_context is not None):
                continue

            # Apply rank_partition filtering
            if rank_partition and not is_final and r.get("partition") != rank_partition:
                continue

            # Apply task_type filter
            if task_type is not None and not matches_task_type(r.get("task_type"), task_type):
                continue

            # Apply custom filters
            if filter_items and not all(r.get(k) == v for k, v in filter_items):
                continue

            # Only copy entries that pass all filters
            c = dict(r)
            c["is_final"] = is_final
            candidates.append(c)
        return candidates

    @staticmethod
    def _dedupe_final_candidates(
        candidates: list[dict[str, Any]],
        display_partition: str,
    ) -> list[dict[str, Any]]:
        """Deduplicate refit (final) entries by model identity.

        Finals store separate train/test records; keep one per
        dataset/pipeline/model/branch identity, preferring the
        one whose partition matches ``display_partition``.  Non-final
        candidates pass through unchanged.  Returns ``deduped_finals +
        non_final_candidates`` (finals first), preserving the original order.
        """
        final_groups: dict[tuple, list[dict[str, Any]]] = {}
        non_final_candidates: list[dict[str, Any]] = []
        for c in candidates:
            if c["is_final"]:
                identity = (
                    c.get("dataset_name"), c.get("config_name"), c.get("pipeline_id"), c.get("pipeline_uid"), c.get("chain_id"),
                    c.get("model_name"), c.get("model_classname"), c.get("preprocessings"), c.get("step_idx"),
                    c.get("branch_id"), tuple(c.get("branch_path") or []), c.get("target_processing"), c.get("refit_context"),
                )
                final_groups.setdefault(identity, []).append(c)
            else:
                non_final_candidates.append(c)
        deduped_finals: list[dict[str, Any]] = []
        for entries in final_groups.values():
            preferred = next(
                (e for e in entries if e.get("partition") == display_partition),
                entries[0],
            )
            deduped_finals.append(preferred)
        return deduped_finals + non_final_candidates

    @staticmethod
    def _warn_on_mixed_task_types(
        candidates: list[dict[str, Any]],
        task_type: str | None,
        rank_metric: str,
    ) -> None:
        """Warn when candidates mix classification and regression task types.

        Only fires when neither ``task_type`` nor ``rank_metric`` was given,
        so the implicit metric default would otherwise compare across tasks.
        """
        if task_type is None and not rank_metric:
            task_types_in_candidates = {c.get("task_type") for c in candidates} - {None}
            has_clf = any("classification" in str(t) for t in task_types_in_candidates)
            has_reg = "regression" in task_types_in_candidates
            if has_clf and has_reg:
                warnings.warn(
                    f"Mixed task types found ({task_types_in_candidates}). Specify task_type or rank_metric to avoid cross-task comparison.",
                    UserWarning,
                    stacklevel=3,  # +1 frame: warning emitted from this helper, attribute to top()'s caller
                )

    @staticmethod
    def _resolve_effective_metric(
        candidates: list[dict[str, Any]],
        rank_metric: str,
    ) -> str:
        """Resolve the ranking metric, task-type-aware when not explicit.

        Uses ``rank_metric`` verbatim when provided.  Otherwise defaults to
        ``balanced_accuracy`` for a classification first candidate, else the
        first candidate's stored ``metric`` (falling back to ``rmse``).
        ``candidates`` must be non-empty.
        """
        if rank_metric:
            return rank_metric
        first_task = str(candidates[0].get("task_type", "regression"))
        if "classification" in first_task:
            return "balanced_accuracy"
        return cast(str, candidates[0].get("metric", "rmse"))

    def _rank_candidates(
        self,
        candidates: list[dict[str, Any]],
        effective_metric: str,
        rank_partition: str,
        effective_scope: str,
        ascending: bool,
        effective_by_repetition: bool | str | None,
        effective_repetition_method: str | None,
        effective_repetition_exclude_outliers: bool,
    ) -> list[dict[str, Any]]:
        """Compute ``rank_score`` per candidate, drop invalid, sort by score.

        Refit-scope finals rank on ``selection_score``/``val_score`` so held-out
        test targets cannot select an artifact. Finals in mixed scopes keep the
        historical own-partition display ranking; non-finals use ``rank_partition``.
        Candidates with ``None``/``NaN`` scores are dropped, then the survivors
        are sorted by ``rank_score`` (descending when ``not ascending``).
        Returns the filtered, sorted list.
        """
        partition_key = f"{rank_partition}_score" if rank_partition in ("val", "test", "train") else "val_score"
        by_rep_str = effective_by_repetition if isinstance(effective_by_repetition, str) else None
        for r in candidates:
            if r["is_final"]:
                # Selecting among refit artifacts must use evidence produced
                # before the held-out test target is observed. Native rows use
                # ``val_score`` as the selection-score compatibility field.
                if effective_scope == "refit":
                    score = r.get("selection_score")
                    if score is None:
                        score = r.get("val_score")
                    selection_metric = r.get("selection_metric") or r.get("metric") or effective_metric
                    if score is not None and selection_metric != effective_metric:
                        raise ValueError(
                            f"Refit selection evidence uses '{selection_metric}', not requested rank metric '{effective_metric}'. "
                            "Use the selection metric or score_scope='cv' to rank CV evidence in another metric."
                        )
                    r["rank_score"] = score
                    continue
                # Mixed display ranking retains the historical final-vs-CV
                # comparison on each entry's own partition.
                entry_part = r.get("partition", "test")
                entry_part_key = f"{entry_part}_score" if entry_part in ("val", "test", "train") else "test_score"
                score = self._get_rank_score(r, effective_metric, entry_part, entry_part_key, by_rep_str, effective_repetition_method, effective_repetition_exclude_outliers)
                r["rank_score"] = score if score is not None else r.get("selection_score")
            else:
                score = self._get_rank_score(r, effective_metric, rank_partition, partition_key, by_rep_str, effective_repetition_method, effective_repetition_exclude_outliers)
                r["rank_score"] = score

        # Filter out None / NaN scores
        def _is_valid(score: Any) -> bool:
            if score is None:
                return False
            try:
                return not np.isnan(score)
            except (TypeError, ValueError):
                return True

        candidates = [r for r in candidates if _is_valid(r["rank_score"])]

        # Sort by rank_score (uniform sort for all scopes)
        candidates.sort(key=lambda r: r["rank_score"], reverse=not ascending)
        return candidates

    @staticmethod
    def _select_top_n(
        candidates: list[dict[str, Any]],
        n: int,
        effective_group_by: list[str] | None,
    ) -> list[dict[str, Any]]:
        """Truncate to top *n* overall, or top *n* per group when grouping.

        When ``effective_group_by`` is set, keeps the first ``n`` candidates per
        group key (tagging each kept row with ``group_key``); the input order
        (already rank-sorted) is preserved.  Otherwise returns ``candidates[:n]``.
        """
        if effective_group_by:
            group_counts: dict[tuple, int] = {}
            filtered_candidates: list[dict[str, Any]] = []
            for r in candidates:
                gk = _make_group_key(r, effective_group_by)
                cnt = group_counts.get(gk, 0)
                if cnt < n:
                    r["group_key"] = gk
                    filtered_candidates.append(r)
                    group_counts[gk] = cnt + 1
            return filtered_candidates
        return candidates[:n]

    def _get_rank_score(
        self,
        row: dict[str, Any],
        metric: str,
        partition: str,
        partition_key: str,
        by_repetition: str | None = None,
        repetition_method: str | None = None,
        repetition_exclude_outliers: bool = False,
    ) -> float | None:
        """Compute the ranking score for a single buffer row.

        Priority:
        1. If *by_repetition* is set, apply aggregation and recompute.
        2. Pre-computed scores dict (``scores[partition][metric]``).
        3. Legacy ``{partition}_score`` if metric matches the stored metric.
        4. Fall back to computing from arrays.
        """
        # Aggregated path: must compute from arrays after aggregation
        if by_repetition:
            y_true, y_pred = row.get("y_true"), row.get("y_pred")
            if y_true is not None and isinstance(y_true, np.ndarray) and y_true.size > 0 and y_pred is not None and isinstance(y_pred, np.ndarray) and y_pred.size > 0:
                metadata = self._grouping_metadata(row, by_repetition)
                agg_y_true, agg_y_pred, _, was_agg = self._apply_aggregation(
                    y_true,
                    y_pred,
                    row.get("y_proba"),
                    metadata,
                    by_repetition,
                    row.get("model_name", ""),
                    repetition_method,
                    repetition_exclude_outliers,
                )
                if was_agg and agg_y_true is not None and agg_y_pred is not None:
                    try:
                        result = evaluator.eval(agg_y_true, agg_y_pred, metric)
                        return float(result) if isinstance(result, (int, float)) else None
                    except Exception:
                        return None
            # Fall through to non-aggregated path if aggregation fails

        # Pre-computed scores dict
        scores_dict = row.get("scores")
        if isinstance(scores_dict, dict) and partition in scores_dict and metric in scores_dict[partition]:
            return float(scores_dict[partition][metric])
        if isinstance(scores_dict, str):
            try:
                parsed = json.loads(scores_dict)
                if partition in parsed and metric in parsed[partition]:
                    return float(parsed[partition][metric])
            except (json.JSONDecodeError, TypeError):
                pass

        # Legacy field
        if metric == row.get("metric") or metric == "":
            val = row.get(partition_key)
            if val is not None:
                return float(val)

        # Compute from arrays
        y_true, y_pred = row.get("y_true"), row.get("y_pred")
        if y_true is not None and isinstance(y_true, np.ndarray) and y_true.size > 0 and y_pred is not None and isinstance(y_pred, np.ndarray) and y_pred.size > 0:
            try:
                result = evaluator.eval(y_true, y_pred, metric)
                return float(result) if isinstance(result, (int, float)) else None
            except Exception:
                return None

        val = row.get(partition_key)
        return float(val) if val is not None else None

    @staticmethod
    def _grouping_metadata(row: dict[str, Any], column: str) -> dict[str, Any]:
        """Resolve an explicit group without replacing homonymous native identities."""
        projection = (row.get("result_metadata") or {}).get("dagml_projection")
        if isinstance(projection, dict):
            labels = projection.get("group_labels")
            if isinstance(labels, dict) and column in labels:
                return labels
        metadata: dict[str, Any] = row.get("metadata", {})
        return metadata

    @staticmethod
    def _apply_aggregation(
        y_true: np.ndarray | None,
        y_pred: np.ndarray | None,
        y_proba: np.ndarray | None,
        metadata: dict[str, Any],
        by_repetition: str,
        model_name: str = "",
        repetition_method: str | None = None,
        repetition_exclude_outliers: bool = False,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
        """Apply aggregation to predictions by a group column.

        Args:
            y_true: True values array.
            y_pred: Predicted values array.
            y_proba: Optional class probabilities.
            metadata: Metadata dict containing group column.
            by_repetition: Group column name or ``"y"``.
            model_name: Model name for warning messages.
            repetition_method: ``"mean"``, ``"median"``, or ``"vote"``.
            repetition_exclude_outliers: Exclude outliers before aggregation.

        Returns:
            Tuple ``(y_true, y_pred, y_proba, was_aggregated)``.
        """
        if y_pred is None:
            return y_true, y_pred, y_proba, False

        if y_true is not None and y_true.dtype.kind == "f" and np.isnan(y_true).any():
            raise ValueError("Repetition aggregation is unsupported for partial targets")
        if by_repetition == "y":
            if y_true is None:
                return y_true, y_pred, y_proba, False
            group_ids = y_true
        else:
            if by_repetition not in metadata:
                if model_name:
                    warnings.warn(
                        f"Aggregation column '{by_repetition}' not found in metadata for model '{model_name}'. Available columns: {list(metadata.keys())}. Skipping aggregation.",
                        UserWarning,
                        stacklevel=2,
                    )
                return y_true, y_pred, y_proba, False
            group_ids = np.asarray(metadata[by_repetition])

        if len(group_ids) != len(y_pred):
            if model_name:
                warnings.warn(
                    f"Aggregation column '{by_repetition}' length ({len(group_ids)}) doesn't match predictions length ({len(y_pred)}) for model '{model_name}'. Skipping aggregation.",
                    UserWarning,
                    stacklevel=2,
                )
            return y_true, y_pred, y_proba, False

        result = Predictions.aggregate(
            y_pred=y_pred,
            group_ids=group_ids,
            y_proba=y_proba,
            y_true=y_true,
            method=repetition_method or "mean",
            exclude_outliers=repetition_exclude_outliers,
        )
        return result.get("y_true"), result.get("y_pred"), result.get("y_proba"), True

    def get_best(
        self,
        metric: str = "",
        ascending: bool | None = None,
        score_scope: str = "all",
        aggregate_partitions: bool = False,
        by_repetition: bool | str | None = None,
        repetition_method: str | None = None,
        repetition_exclude_outliers: bool = False,
        task_type: str | None = None,
        evaluation_scope: str | None = None,
        reduction_plan: Any | None = None,
        **filters: Any,
    ) -> PredictionResult | None:
        """Get the best prediction for a specific metric.

        Tries ranking by ``"val"`` partition first; falls back to
        ``"test"`` if no val-partition data exists.

        Args:
            metric: Metric to optimise.
            ascending: Sort order.  ``None`` infers from metric.
            score_scope: Controls how refit (final) entries interact with
               CV entries.  See :meth:`top` for details.  Default ``"all"``.
            aggregate_partitions: If ``True``, add partition data.
            by_repetition: Aggregate predictions by repetition column.
                - ``True``: Uses ``dataset.repetition`` from context.
                - ``str``: Explicit column name or ``"y"`` for target grouping.
                - ``False``/``None`` (default): No aggregation.
            repetition_method: Aggregation method (``"mean"``, ``"median"``, ``"vote"``).
            repetition_exclude_outliers: Exclude outliers before aggregation.
            task_type: Filter by task type.  See :meth:`top` for aliases.
            evaluation_scope: Optional unit level forwarded to :meth:`top`.
                ``"sample"`` activates canonical sample-level ranking when
                ``physical_sample_id`` metadata is present.
            reduction_plan: Optional :class:`~nirs4all.data.reduction.ReductionPlan`
                (roadmap N4) forwarded to :meth:`top`; meaningful only with
                active repetition/sample aggregation, otherwise ignored.
            **filters: Additional filter criteria.

        Returns:
            Best :class:`PredictionResult` or ``None``.
        """
        results_list = self.top(
            n=1,
            rank_metric=metric,
            rank_partition="val",
            score_scope=score_scope,
            ascending=ascending,
            aggregate_partitions=aggregate_partitions,
            by_repetition=by_repetition,
            repetition_method=repetition_method,
            repetition_exclude_outliers=repetition_exclude_outliers,
            task_type=task_type,
            evaluation_scope=evaluation_scope,
            reduction_plan=reduction_plan,
            **filters,
        )
        # Fallback to test partition
        if not results_list:
            results_list = self.top(
                n=1,
                rank_metric=metric,
                rank_partition="test",
                score_scope=score_scope,
                ascending=ascending,
                aggregate_partitions=aggregate_partitions,
                by_repetition=by_repetition,
                repetition_method=repetition_method,
                repetition_exclude_outliers=repetition_exclude_outliers,
                task_type=task_type,
                evaluation_scope=evaluation_scope,
                reduction_plan=reduction_plan,
                **filters,
            )
        if isinstance(results_list, dict):
            return None
        return results_list[0] if results_list else None

    # =========================================================================
    # FILTERING OPERATIONS
    # =========================================================================

    def filter_predictions(
        self,
        dataset_name: str | None = None,
        partition: str | None = None,
        config_name: str | None = None,
        model_name: str | None = None,
        fold_id: str | None = None,
        step_idx: int | None = None,
        branch_id: int | None = None,
        branch_name: str | None = None,
        task_type: str | None = None,
        load_arrays: bool = True,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Filter predictions and return as list of dicts.

        Args:
            dataset_name: Filter by dataset name.
            partition: Filter by partition.
            config_name: Filter by config name.
            model_name: Filter by model name.
            fold_id: Filter by fold ID.
            step_idx: Filter by step index.
            branch_id: Filter by branch ID.
            branch_name: Filter by branch name.
            task_type: Filter by task type.  Supports aliases:
                ``"regression"``/``"reg"``, ``"classification"``/``"clf"``
                (matches both binary and multiclass), ``"binary"``,
                ``"multiclass"``.
            load_arrays: If ``True``, include arrays (y_true, y_pred).
            **kwargs: Additional filter criteria.

        Returns:
            List of matching prediction dicts.
        """
        filter_map: dict[str, Any] = {}
        if dataset_name is not None:
            filter_map["dataset_name"] = dataset_name
        if partition is not None:
            filter_map["partition"] = partition
        if config_name is not None:
            filter_map["config_name"] = config_name
        if model_name is not None:
            filter_map["model_name"] = model_name
        if fold_id is not None:
            filter_map["fold_id"] = str(fold_id)
        if step_idx is not None:
            filter_map["step_idx"] = step_idx
        if branch_id is not None:
            # Accept both int and string since get_unique_values returns strings
            filter_map["branch_id"] = int(branch_id) if isinstance(branch_id, str) and branch_id.isdigit() else branch_id
        if branch_name is not None:
            filter_map["branch_name"] = branch_name
        filter_map.update(kwargs)

        # Single-pass filter instead of sequential list comprehensions
        filter_items = list(filter_map.items())
        results: list[dict[str, Any]] = []
        for row in self._buffer:
            if all(row.get(k) == v for k, v in filter_items):
                if task_type is not None and not matches_task_type(row.get("task_type"), task_type):
                    continue
                if not load_arrays:
                    results.append({k: v for k, v in row.items() if k not in _PREDICTION_ARRAY_KEYS})
                else:
                    results.append(row)

        return results

    def get_similar(self, **filter_kwargs: Any) -> dict[str, Any] | None:
        """Get the first prediction matching filter criteria.

        Args:
            **filter_kwargs: Filter criteria.

        Returns:
            First matching prediction or ``None``.
        """
        results = self.filter_predictions(**filter_kwargs)
        return results[0] if results else None

    def get_prediction_by_id(self, prediction_id: str, load_arrays: bool = True) -> dict[str, Any] | None:
        """Get a single prediction by its ID.

        Args:
            prediction_id: Unique prediction identifier.
            load_arrays: If ``True``, include arrays.

        Returns:
            Prediction dict or ``None``.
        """
        for row in self._buffer:
            if row.get("id") == prediction_id:
                if not load_arrays:
                    return {k: v for k, v in row.items() if k not in _PREDICTION_ARRAY_KEYS}
                return dict(row)
        return None

    def get_predict_result_by_id(self, prediction_id: str) -> PredictResult | None:
        """Get a buffered prediction as a native ``PredictResult``.

        The prediction record must have been loaded with arrays, for example
        via ``Predictions.from_workspace(..., load_arrays=True)``. Records
        loaded without arrays fail through ``PredictResult.from_prediction_record``
        instead of creating a partial result.

        Args:
            prediction_id: Unique prediction identifier.

        Returns:
            A native ``PredictResult`` or ``None`` when the id is absent.
        """

        record = self.get_prediction_by_id(prediction_id, load_arrays=True)
        if record is None:
            return None
        from nirs4all.api.result import PredictResult

        return PredictResult.from_prediction_record(record)

    # =========================================================================
    # METADATA / UTILITY
    # =========================================================================

    @property
    def num_predictions(self) -> int:
        """Number of predictions currently buffered."""
        return len(self._buffer)

    def get_unique_values(self, column: str) -> list[str]:
        """Get unique values for a column across buffered predictions.

        Args:
            column: Column name.

        Returns:
            List of unique values (as strings).
        """
        seen: set[str] = set()
        for row in self._buffer:
            val = row.get(column)
            if val is not None and str(val):
                seen.add(str(val))
        return sorted(seen)

    def get_datasets(self) -> list[str]:
        """Get list of unique dataset names."""
        return self.get_unique_values("dataset_name")

    def get_partitions(self) -> list[str]:
        """Get list of unique partitions."""
        return self.get_unique_values("partition")

    def get_configs(self) -> list[str]:
        """Get list of unique config names."""
        return self.get_unique_values("config_name")

    def get_models(self) -> list[str]:
        """Get list of unique model names."""
        return self.get_unique_values("model_name")

    def get_folds(self) -> list[str]:
        """Get list of unique fold IDs."""
        return self.get_unique_values("fold_id")

    # =========================================================================
    # MERGE / CLEAR
    # =========================================================================

    def merge_predictions(self, other: Predictions) -> None:
        """Merge predictions from another instance into this one.

        Also inherits the repetition column from the other instance if
        this instance doesn't have one set.

        Args:
            other: Another :class:`Predictions` instance.
        """
        self._buffer.extend(other._buffer)
        # Inherit repetition column if not already set
        if self._dataset_repetition is None and other._dataset_repetition is not None:
            self._dataset_repetition = other._dataset_repetition
        if self._dataset_aggregate is None and other._dataset_aggregate is not None:
            self._dataset_aggregate = other._dataset_aggregate
        if self._dataset_aggregate_method is None and other._dataset_aggregate_method is not None:
            self._dataset_aggregate_method = other._dataset_aggregate_method
        if not self._dataset_aggregate_exclude_outliers and other._dataset_aggregate_exclude_outliers:
            self._dataset_aggregate_exclude_outliers = other._dataset_aggregate_exclude_outliers

    def clear(self) -> None:
        """Clear all buffered predictions."""
        self._buffer.clear()

    def slice_after(self, n: int) -> Predictions:
        """Return a new Predictions containing only entries after index *n*.

        Used to extract newly appended entries (e.g. refit predictions)
        from a buffer that was at length *n* before the append.

        Args:
            n: Start index (exclusive of entries before this index).

        Returns:
            A new ``Predictions`` instance with entries from index *n* onward.
        """
        result = Predictions()
        result._buffer = self._buffer[n:]
        if self._dataset_repetition is not None:
            result._dataset_repetition = self._dataset_repetition
        if self._dataset_aggregate is not None:
            result._dataset_aggregate = self._dataset_aggregate
        if self._dataset_aggregate_method is not None:
            result._dataset_aggregate_method = self._dataset_aggregate_method
        result._dataset_aggregate_exclude_outliers = self._dataset_aggregate_exclude_outliers
        return result

    def iter_entries(self, fold_id: str | None = None) -> list[dict[str, Any]]:
        """Return buffered entries, optionally filtered by fold_id.

        Args:
            fold_id: If provided, only return entries whose ``fold_id``
                matches (string comparison).

        Returns:
            List of matching entry dicts.
        """
        if fold_id is None:
            return list(self._buffer)
        return [e for e in self._buffer if str(e.get("fold_id")) == fold_id]

    def extend_from_list(self, entries: list[dict[str, Any]]) -> None:
        """Append raw dict entries to the buffer.

        Used by branch controller merge paths where prediction entries
        are collected as plain dicts from parallel workers.

        Args:
            entries: List of prediction entry dicts to append.
        """
        self._buffer.extend(entries)

    def mutate_entries(self, updates: dict[str, Any], fold_id: str | None = None) -> None:
        """Apply *updates* to all buffered entries, optionally filtered by fold_id.

        This mutates entries in place and is used by refit label
        helpers that need to set ``fold_id``, ``refit_context``, etc.

        Args:
            updates: Key-value pairs to set on each matching entry.
            fold_id: If provided, only mutate entries whose ``fold_id``
                matches (string comparison).  ``None`` mutates all entries.
        """
        for entry in self._buffer:
            if fold_id is not None and str(entry.get("fold_id")) != fold_id:
                continue
            entry.update(updates)

    # =========================================================================
    # PARTITION HELPERS
    # =========================================================================

    def get_entry_partitions(self, entry: dict[str, Any]) -> dict[str, dict[str, Any] | None]:
        """Get all partition data for an entry.

        Finds train, val, and test partitions in a single pass over
        the buffer instead of three separate ``filter_predictions`` calls.

        Args:
            entry: Prediction entry dict.

        Returns:
            Dict with ``train``, ``val``, ``test`` keys.
        """
        target_dataset = entry["dataset_name"]
        target_config = entry.get("config_name", "")
        target_model = entry["model_name"]
        target_fold = entry.get("fold_id", "")
        target_step = entry.get("step_idx", 0)

        res: dict[str, dict[str, Any] | None] = {"train": None, "val": None, "test": None}
        found = 0
        for row in self._buffer:
            part = row.get("partition")
            if part not in res or res[part] is not None:
                continue
            if (
                row.get("dataset_name") == target_dataset
                and row.get("config_name", "") == target_config
                and row.get("model_name") == target_model
                and row.get("fold_id", "") == target_fold
                and row.get("step_idx", 0) == target_step
                and all(
                    row.get(key) == entry.get(key)
                    for key in ("pipeline_id", "pipeline_uid", "chain_id", "preprocessings", "branch_id", "branch_path", "target_processing")
                )
            ):
                res[part] = row
                found += 1
                if found == 3:
                    break

        return res

    # =========================================================================
    # STACKING HELPERS
    # =========================================================================

    def get_predictions_by_step(self, step_idx: int, partition: str | None = None, branch_id: int | None = None, load_arrays: bool = True, **kwargs: Any) -> list[dict[str, Any]]:
        """Get predictions from a specific pipeline step.

        Args:
            step_idx: Pipeline step index.
            partition: Optional partition filter.
            branch_id: Optional branch ID filter.
            load_arrays: If ``True``, load arrays.
            **kwargs: Additional filters.

        Returns:
            List of prediction dicts from the specified step.
        """
        return self.filter_predictions(step_idx=step_idx, partition=partition, branch_id=branch_id, load_arrays=load_arrays, **kwargs)

    def get_oof_predictions(
        self,
        model_name: str | None = None,
        step_idx: int | None = None,
        branch_id: int | None = None,
        exclude_averaged: bool = True,
        load_arrays: bool = True,
    ) -> list[dict[str, Any]]:
        """Get out-of-fold (validation) predictions.

        Args:
            model_name: Optional model name filter.
            step_idx: Optional step index filter.
            branch_id: Optional branch ID filter.
            exclude_averaged: If ``True``, exclude avg/w_avg folds.
            load_arrays: If ``True``, load arrays.

        Returns:
            List of validation partition predictions.
        """
        preds = self.filter_predictions(model_name=model_name, step_idx=step_idx, branch_id=branch_id, partition="val", load_arrays=load_arrays)
        if exclude_averaged:
            preds = [p for p in preds if p.get("fold_id") not in ("avg", "w_avg")]
        return preds

    def filter_by_branch(self, branch_id: int | None = None, branch_name: str | None = None, include_no_branch: bool = False, load_arrays: bool = True) -> list[dict[str, Any]]:
        """Filter predictions by branch context.

        Args:
            branch_id: Branch ID to filter by.
            branch_name: Branch name to filter by.
            include_no_branch: If ``True``, include branchless predictions.
            load_arrays: If ``True``, load arrays.

        Returns:
            List of branch-filtered predictions.
        """
        if branch_id is not None:
            preds = self.filter_predictions(branch_id=branch_id, load_arrays=load_arrays)
        elif branch_name is not None:
            preds = self.filter_predictions(branch_name=branch_name, load_arrays=load_arrays)
        else:
            preds = self.filter_predictions(load_arrays=load_arrays)

        if not include_no_branch:
            preds = [p for p in preds if p.get("branch_id") is not None or p.get("branch_name")]
        return preds

    def get_models_before_step(self, step_idx: int, branch_id: int | None = None, unique_names: bool = True) -> list[str]:
        """Get model names from steps before a given step index.

        Args:
            step_idx: Current step index.
            branch_id: Optional branch ID filter.
            unique_names: If ``True``, return unique names only.

        Returns:
            List of model names.
        """
        candidates = [r for r in self._buffer if r.get("step_idx", 0) < step_idx]
        if branch_id is not None:
            candidates = [r for r in candidates if r.get("branch_id") == branch_id]
        names = [r.get("model_name", "") for r in candidates]
        if unique_names:
            return sorted(set(names))
        return names

    # =========================================================================
    # CONVERSION
    # =========================================================================

    def to_dataframe(self) -> pl.DataFrame:
        """Get predictions as Polars DataFrame (metadata only, no arrays)."""
        if not self._buffer:
            return pl.DataFrame()
        # Filter out array columns for DataFrame representation
        safe_rows = []
        for row in self._buffer:
            safe = {}
            for k, v in row.items():
                if isinstance(v, np.ndarray):
                    continue  # Skip arrays
                if isinstance(v, (dict, list)):
                    safe[k] = json.dumps(v, default=_json_default)
                else:
                    safe[k] = v
            safe_rows.append(safe)
        return pl.DataFrame(safe_rows, infer_schema_length=None)

    def to_dicts(self, load_arrays: bool = True) -> list[dict[str, Any]]:
        """Get predictions as list of dicts.

        Args:
            load_arrays: If ``True``, include arrays.

        Returns:
            List of prediction dicts.
        """
        if load_arrays:
            return [dict(r) for r in self._buffer]
        return [{k: v for k, v in r.items() if k not in _PREDICTION_ARRAY_KEYS} for r in self._buffer]

    def to_predict_results(self) -> list[PredictResult]:
        """Convert all buffered predictions to native ``PredictResult`` objects.

        This is the bulk equivalent of :meth:`get_predict_result_by_id`. It
        requires records with loaded arrays and preserves native conformal and
        robustness replay metadata through
        ``PredictResult.from_prediction_record``.

        Returns:
            List of native ``PredictResult`` objects in buffer order.
        """

        from nirs4all.api.result import PredictResult

        return [PredictResult.from_prediction_record(record) for record in self.to_dicts(load_arrays=True)]

    def to_pandas(self) -> Any:
        """Get predictions as pandas DataFrame (metadata only)."""
        return self.to_dataframe().to_pandas()

    # =========================================================================
    # STATIC UTILITY METHODS
    # =========================================================================

    @staticmethod
    def save_predictions_to_csv(
        y_true: np.ndarray | list[float] | None = None,
        y_pred: np.ndarray | list[float] | None = None,
        filepath: str = "",
        prefix: str = "",
        suffix: str = "",
    ) -> None:
        """Save y_true and y_pred arrays to a CSV file.

        Args:
            y_true: True values array.
            y_pred: Predicted values array.
            filepath: Output CSV file path.
            prefix: Optional prefix for column names.
            suffix: Optional suffix for column names.
        """
        if y_pred is None:
            raise ValueError("y_pred is required")

        y_pred_arr = np.array(y_pred) if not isinstance(y_pred, np.ndarray) else y_pred
        y_pred_flat = y_pred_arr.flatten()
        data_dict: dict[str, list[float]] = {f"{prefix}y_pred{suffix}": y_pred_flat.tolist()}

        if y_true is not None:
            y_true_arr = np.array(y_true) if not isinstance(y_true, np.ndarray) else y_true
            y_true_flat = y_true_arr.flatten()
            if len(y_true_flat) != len(y_pred_flat):
                raise ValueError(f"Length mismatch: y_true ({len(y_true_flat)}) != y_pred ({len(y_pred_flat)})")
            data_dict[f"{prefix}y_true{suffix}"] = y_true_flat.tolist()

        df_csv = pl.DataFrame(data_dict)
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df_csv.write_csv(filepath)
        logger.info(f"Saved predictions to {filepath}")

    @classmethod
    def pred_short_string(cls, entry: dict, metrics: list[str] | None = None, partition: str | list[str] = "test") -> str:
        """Generate short string representation of a prediction.

        Args:
            entry: Prediction dict.
            metrics: Optional list of metrics to display.
            partition: Partition(s) for score computation.

        Returns:
            Short description string.
        """
        scores_str = ""
        if metrics:
            metrics = metrics.copy()
            if isinstance(partition, str):
                partition = [partition]
            for p in partition:
                if "partitions" in entry and p in entry["partitions"]:
                    y_true = entry["partitions"][p].get("y_true")
                    y_pred = entry["partitions"][p].get("y_pred")
                else:
                    y_true = entry.get("y_true")
                    y_pred = entry.get("y_pred")
                if y_true is not None and y_pred is not None:
                    computed = evaluator.eval_list(y_true, y_pred, metrics=metrics)
                    scores_str += f" [{p}]: "
                    scores_str += ", ".join(f"[{k}:{v:.4f}]" for k, v in zip(metrics, computed, strict=False))

        metric_str = entry.get("metric", "N/A")
        test_score = entry.get("test_score")
        val_score = entry.get("val_score")
        fold_id = entry.get("fold_id", "")
        op_counter = entry.get("op_counter", entry.get("id", "unknown"))
        step_idx = entry.get("step_idx", 0)
        entry_id = entry.get("id", "unknown")

        desc = f"{entry.get('model_name', 'unknown')}"
        if metric_str != "N/A":
            desc += f" - {metric_str} "
            if test_score is not None and val_score is not None:
                desc += f"[test: {test_score:.4f}], [val: {val_score:.4f}]"
            elif test_score is not None:
                desc += f"[test: {test_score:.4f}]"
        if scores_str:
            desc += f", {scores_str}"
        desc += f", (fold: {fold_id}, id: {op_counter}, step: {step_idx}) - [{entry_id}]"
        return desc

    @classmethod
    def pred_long_string(cls, entry: dict, metrics: list[str] | None = None) -> str:
        """Generate long string representation of a prediction.

        Args:
            entry: Prediction dict.
            metrics: Optional list of metrics to display.

        Returns:
            Long description string with config.
        """
        return cls.pred_short_string(entry, metrics=metrics) + f" | [{entry.get('config_name', '')}]"

    @staticmethod
    def aggregate(
        y_pred: np.ndarray,
        group_ids: np.ndarray,
        y_proba: np.ndarray | None = None,
        y_true: np.ndarray | None = None,
        method: str = "mean",
        exclude_outliers: bool = False,
        outlier_threshold: float = 0.95,
    ) -> dict[str, Any]:
        """Aggregate predictions by group.

        For datasets with multiple samples per target (e.g., 4 measurements
        per sample ID), averages predictions within each group.

        Args:
            y_pred: Predicted values (n_samples,).
            group_ids: Group identifiers (n_samples,).
            y_proba: Optional class probabilities (n_samples, n_classes).
            y_true: Optional true values (n_samples,).
            method: ``"mean"``, ``"median"``, or ``"vote"``.
            exclude_outliers: If ``True``, exclude outliers per group.
            outlier_threshold: Confidence level for outlier detection.

        Returns:
            Dict with ``y_pred``, ``group_ids``, ``group_sizes`` and
            optional ``y_proba``, ``y_true``, ``outliers_excluded``.
        """
        y_pred = np.asarray(y_pred).flatten()
        group_ids = np.asarray(group_ids).flatten()
        if len(y_pred) != len(group_ids):
            raise ValueError(f"Length mismatch: y_pred ({len(y_pred)}) != group_ids ({len(group_ids)})")

        unique_groups, inverse_indices = np.unique(group_ids, return_inverse=True)
        n_groups = len(unique_groups)

        aggregated_pred = np.zeros(n_groups)
        group_sizes = np.zeros(n_groups, dtype=int)
        outliers_excluded = np.zeros(n_groups, dtype=int) if exclude_outliers else None

        if exclude_outliers:
            valid_mask = Predictions._compute_outlier_mask(y_pred, inverse_indices, n_groups, outlier_threshold)
            assert outliers_excluded is not None
            for g in range(n_groups):
                group_mask = inverse_indices == g
                outliers_excluded[g] = int(np.sum(group_mask)) - int(np.sum(group_mask & valid_mask))
        else:
            valid_mask = np.ones(len(y_pred), dtype=bool)

        for _i, (idx, valid) in enumerate(zip(inverse_indices, valid_mask, strict=False)):
            if valid:
                group_sizes[idx] += 1

        is_classification = y_proba is not None and y_proba.size > 0

        if is_classification:
            y_proba = np.asarray(y_proba)
            if y_proba.ndim == 1:
                y_proba = np.column_stack([1 - y_proba, y_proba])
            n_classes = y_proba.shape[1]
            aggregated_proba = np.zeros((n_groups, n_classes))
            for _i, (group_idx, proba, valid) in enumerate(zip(inverse_indices, y_proba, valid_mask, strict=False)):
                if valid:
                    aggregated_proba[group_idx] += proba
            for g in range(n_groups):
                if group_sizes[g] > 0:
                    aggregated_proba[g] /= group_sizes[g]
            aggregated_pred = np.argmax(aggregated_proba, axis=1).astype(float)
        else:
            unique_preds = np.unique(y_pred[valid_mask])
            is_likely_classification = len(unique_preds) <= 20 and np.allclose(y_pred[valid_mask], np.round(y_pred[valid_mask]))
            effective_method = method
            if is_likely_classification and method == "mean":
                effective_method = "vote"

            if effective_method == "vote":
                from scipy import stats

                for g in range(n_groups):
                    mask = (inverse_indices == g) & valid_mask
                    if np.any(mask):
                        mode_result = stats.mode(y_pred[mask], keepdims=True)
                        aggregated_pred[g] = mode_result.mode[0]
            elif effective_method == "median":
                for g in range(n_groups):
                    mask = (inverse_indices == g) & valid_mask
                    if np.any(mask):
                        aggregated_pred[g] = np.median(y_pred[mask])
            else:
                for _i, (group_idx, pred, valid) in enumerate(zip(inverse_indices, y_pred, valid_mask, strict=False)):
                    if valid:
                        aggregated_pred[group_idx] += pred
                for g in range(n_groups):
                    if group_sizes[g] > 0:
                        aggregated_pred[g] /= group_sizes[g]

            is_classification = is_likely_classification
            aggregated_proba = None

        aggregated_true = None
        if y_true is not None:
            y_true = np.asarray(y_true).flatten()
            aggregated_true = np.zeros(n_groups)
            if is_classification:
                from scipy import stats

                for g in range(n_groups):
                    mask = (inverse_indices == g) & valid_mask
                    if np.any(mask):
                        mode_result = stats.mode(y_true[mask], keepdims=True)
                        aggregated_true[g] = mode_result.mode[0]
            else:
                if method == "median":
                    for g in range(n_groups):
                        mask = (inverse_indices == g) & valid_mask
                        if np.any(mask):
                            aggregated_true[g] = np.median(y_true[mask])
                else:
                    for _i, (group_idx, true_val, valid) in enumerate(zip(inverse_indices, y_true, valid_mask, strict=False)):
                        if valid:
                            aggregated_true[group_idx] += true_val
                    for g in range(n_groups):
                        if group_sizes[g] > 0:
                            aggregated_true[g] /= group_sizes[g]

        result: dict[str, Any] = {"y_pred": aggregated_pred, "group_ids": unique_groups, "group_sizes": group_sizes}
        if aggregated_proba is not None:
            result["y_proba"] = aggregated_proba
        if aggregated_true is not None:
            result["y_true"] = aggregated_true
        if outliers_excluded is not None:
            result["outliers_excluded"] = outliers_excluded
        return result

    @staticmethod
    def _compute_outlier_mask(y_pred: np.ndarray, inverse_indices: np.ndarray, n_groups: int, threshold: float = 0.95) -> np.ndarray:
        """Compute outlier mask using robust modified Z-score within each group.

        Args:
            y_pred: Predictions array.
            inverse_indices: Group assignment per sample.
            n_groups: Number of unique groups.
            threshold: Confidence level.

        Returns:
            Boolean mask where ``True`` = valid (non-outlier).
        """
        valid_mask: np.ndarray = np.ones(len(y_pred), dtype=bool)
        if threshold >= 0.99:
            z_threshold = 4.5
        elif threshold >= 0.95:
            z_threshold = 3.5
        elif threshold >= 0.90:
            z_threshold = 3.0
        else:
            z_threshold = 2.5

        for g in range(n_groups):
            group_mask = inverse_indices == g
            group_preds = y_pred[group_mask]
            if len(group_preds) <= 2:
                continue
            median = np.median(group_preds)
            mad = np.median(np.abs(group_preds - median))
            if mad < 1e-10:
                continue
            modified_z = 0.6745 * (group_preds - median) / mad
            group_indices = np.where(group_mask)[0]
            for idx, mz in zip(group_indices, modified_z, strict=False):
                if abs(mz) > z_threshold:
                    valid_mask[idx] = False
        return valid_mask

    # =========================================================================
    # INTERNAL ENRICHMENT
    # =========================================================================

    def _enrich_apply_aggregation(
        self,
        row: dict[str, Any],
        enriched: dict[str, Any],
        y_true: Any,
        y_pred: Any,
        y_proba: Any,
        by_repetition: str,
        repetition_method: str | None,
        repetition_exclude_outliers: bool,
    ) -> tuple[Any, Any, bool]:
        """Aggregate repetition arrays for the entry partition and patch *enriched*.

        Mirrors the in-place mutation of *enriched* (``y_true``/``y_pred``/
        ``y_proba``/``aggregated`` keys, the ``<partition>_score`` key, and the
        ``scores`` dict) performed by the original inline block. Returns the
        possibly-aggregated ``(y_true, y_pred, was_aggregated)`` so the caller
        can thread them into the display-metrics computation.
        """
        metadata = self._grouping_metadata(row, by_repetition)
        agg_y_true, agg_y_pred, agg_y_proba, was_aggregated = self._apply_aggregation(
            y_true,
            y_pred,
            y_proba,
            metadata,
            by_repetition,
            row.get("model_name", ""),
            repetition_method,
            repetition_exclude_outliers,
        )
        if was_aggregated:
            enriched["y_true"] = agg_y_true
            enriched["y_pred"] = agg_y_pred
            enriched["y_proba"] = agg_y_proba
            enriched["aggregated"] = True
            y_true, y_pred = agg_y_true, agg_y_pred

            # Recompute partition score from aggregated arrays
            entry_partition = row.get("partition", "")
            stored_metric = row.get("metric", "")
            if stored_metric and agg_y_true is not None and agg_y_pred is not None:
                try:
                    raw_score = evaluator.eval(agg_y_true, agg_y_pred, stored_metric)
                    agg_score = raw_score if isinstance(raw_score, float) else float(next(iter(raw_score.values())))
                    score_key = f"{entry_partition}_score"
                    if score_key in enriched:
                        enriched[score_key] = agg_score
                    # Update scores dict so display metrics also read aggregated values
                    sc = enriched.get("scores")
                    if isinstance(sc, str):
                        try:
                            sc = json.loads(sc)
                        except (json.JSONDecodeError, TypeError):
                            sc = {}
                    if isinstance(sc, dict):
                        if entry_partition not in sc:
                            sc[entry_partition] = {}
                        sc[entry_partition][stored_metric] = agg_score
                        enriched["scores"] = sc
                except Exception:
                    pass

        return y_true, y_pred, was_aggregated

    def _enrich_display_metrics(
        self,
        row: dict[str, Any],
        enriched: dict[str, Any],
        display_metrics: list[str],
        display_partition: str,
        y_true: Any,
        y_pred: Any,
        was_aggregated: bool,
        by_repetition: str | None,
        repetition_method: str | None,
        repetition_exclude_outliers: bool,
    ) -> None:
        """Compute each display metric and write it into *enriched* in place.

        Reads the entry-partition arrays threaded in via *y_true*/*y_pred*/
        *was_aggregated*; when the entry partition differs from
        *display_partition* it fetches and (if requested) re-aggregates the
        display partition's arrays, exactly as the original inline block did.
        Mutates *enriched* only (one key per requested metric).
        """
        scores_dict = row.get("scores", {})
        if isinstance(scores_dict, str):
            try:
                scores_dict = json.loads(scores_dict)
            except (json.JSONDecodeError, TypeError):
                scores_dict = {}

        # When the entry's partition differs from display_partition and we
        # need to fall back to array computation, fetch the correct
        # partition's arrays so we don't compute metrics on the wrong data.
        entry_partition = row.get("partition", "")
        display_y_true = y_true
        display_y_pred = y_pred
        display_was_aggregated = was_aggregated
        if entry_partition != display_partition:
            display_y_true = display_y_pred = None
            display_was_aggregated = False
            display_part = self.get_entry_partitions(row).get(display_partition)
            if display_part is not None:
                display_y_true = display_part.get("y_true")
                display_y_pred = display_part.get("y_pred")
                display_y_proba = display_part.get("y_proba")
                if by_repetition and display_y_pred is not None and isinstance(display_y_pred, np.ndarray) and display_y_pred.size > 0:
                    display_metadata = self._grouping_metadata(display_part, by_repetition)
                    display_y_true, display_y_pred, display_y_proba, display_was_aggregated = self._apply_aggregation(
                        display_y_true,
                        display_y_pred,
                        display_y_proba,
                        display_metadata,
                        by_repetition,
                        row.get("model_name", ""),
                        repetition_method,
                        repetition_exclude_outliers,
                    )

        for m in display_metrics:
            # If aggregation changed the display arrays, always recalculate.
            if (
                display_was_aggregated
                and display_y_true is not None
                and isinstance(display_y_true, np.ndarray)
                and display_y_true.size > 0
                and display_y_pred is not None
                and isinstance(display_y_pred, np.ndarray)
                and display_y_pred.size > 0
            ):
                try:
                    enriched[m] = evaluator.eval(display_y_true, display_y_pred, m)
                except Exception:
                    enriched[m] = None
            # Try pre-computed scores
            elif isinstance(scores_dict, dict) and display_partition in scores_dict and m in scores_dict[display_partition]:
                enriched[m] = scores_dict[display_partition][m]
            # Compute from arrays (use display_partition arrays)
            elif display_y_true is not None and isinstance(display_y_true, np.ndarray) and display_y_true.size > 0 and display_y_pred is not None and isinstance(display_y_pred, np.ndarray) and display_y_pred.size > 0:
                try:
                    enriched[m] = evaluator.eval(display_y_true, display_y_pred, m)
                except Exception:
                    enriched[m] = None
            else:
                enriched[m] = None

    def _enrich_result(
        self,
        row: dict[str, Any],
        display_metrics: list[str] | None = None,
        display_partition: str = "test",
        aggregate_partitions: bool = False,
        by_repetition: str | None = None,
        repetition_method: str | None = None,
        repetition_exclude_outliers: bool = False,
    ) -> dict[str, Any]:
        """Enrich a raw buffer row into a user-facing result dict.

        Computes display metrics on-the-fly, applies aggregation when
        requested, and adds partition sub-dicts when
        ``aggregate_partitions`` is ``True``.
        """
        enriched = dict(row)

        # Apply aggregation to display arrays if requested
        y_true = row.get("y_true")
        y_pred = row.get("y_pred")
        y_proba = row.get("y_proba")
        was_aggregated = False

        if by_repetition and y_pred is not None and isinstance(y_pred, np.ndarray) and y_pred.size > 0:
            y_true, y_pred, was_aggregated = self._enrich_apply_aggregation(
                row,
                enriched,
                y_true,
                y_pred,
                y_proba,
                by_repetition,
                repetition_method,
                repetition_exclude_outliers,
            )

        # Compute display metrics on the fly
        if display_metrics:
            self._enrich_display_metrics(
                row,
                enriched,
                display_metrics,
                display_partition,
                y_true,
                y_pred,
                was_aggregated,
                by_repetition,
                repetition_method,
                repetition_exclude_outliers,
            )

        # Aggregate partitions if requested
        if aggregate_partitions:
            partitions_data = self.get_entry_partitions(row)
            enriched["partitions"] = {}
            for part_name, part_data in partitions_data.items():
                if part_data is not None:
                    enriched["partitions"][part_name] = self._enrich_result(
                        part_data,
                        display_metrics=display_metrics,
                        display_partition=part_name,
                        aggregate_partitions=False,
                        by_repetition=by_repetition,
                        repetition_method=repetition_method,
                        repetition_exclude_outliers=repetition_exclude_outliers,
                    )

        return enriched

    # =========================================================================
    # STORE-BACKED OPERATIONS (maintenance, merge, query)
    # =========================================================================

    @staticmethod
    def _merge_ensure_target_context(
        target_store: WorkspaceStore,
        merge_pipelines: dict[str, tuple[str, str]],
        src_key: str,
        source_path: str | Path,
        relevant_datasets: set[str],
        source_store: WorkspaceStore,
        row: dict[str, Any],
    ) -> tuple[str, str]:
        """Return the target ``(pipeline_id, chain_id)`` for *src_key*.

        Cache a metadata-only merge context per source pipeline/chain/dataset,
        preserving the source specification for future conflict comparisons.
        Fitted artifacts are not copied by this prediction-maintenance operation.
        """
        context_key = json.dumps([src_key, row.get("pipeline_id"), row.get("chain_id"), row.get("dataset_name")])
        if context_key not in merge_pipelines:
            source_pipeline = source_store.get_pipeline(row["pipeline_id"]) or {}
            source_chain = source_store.get_chain(row["chain_id"]) or {}
            merge_run_id = target_store.begin_run(
                f"merge_{Path(source_path).name}",
                config={"source": src_key},
                datasets=[{"name": ds} for ds in sorted(relevant_datasets)],
            )
            merge_pipeline_id = target_store.begin_pipeline(
                run_id=merge_run_id,
                name=source_pipeline.get("name") or f"merge_{Path(source_path).name}",
                expanded_config=source_pipeline.get("expanded_config") or [],
                generator_choices=source_pipeline.get("generator_choices") or [],
                dataset_name=row["dataset_name"],
                dataset_hash="merged",
            )
            merge_chain_id = target_store.save_chain(
                pipeline_id=merge_pipeline_id,
                steps=[],
                model_step_idx=source_chain.get("model_step_idx") or 0,
                model_class=row.get("model_class") or "merged",
                preprocessings=row.get("preprocessings") or "",
                fold_strategy="merged",
                fold_artifacts={},
                shared_artifacts={},
                branch_path=source_chain.get("branch_path"),
                source_index=source_chain.get("source_index"),
            )
            merge_pipelines[context_key] = (merge_pipeline_id, merge_chain_id)

        return merge_pipelines[context_key]

    @staticmethod
    def _merge_conflict_key(store: WorkspaceStore, row: dict[str, Any]) -> tuple[Any, ...]:
        """Compare model specifications across stores without using store-local IDs."""
        pipeline = store.get_pipeline(row["pipeline_id"]) or {}
        chain = store.get_chain(row["chain_id"]) or {}
        params = row.get("best_params")
        if isinstance(params, str):
            params = json.loads(params)
        specification = json.dumps(
            [pipeline.get("expanded_config") or [], pipeline.get("generator_choices") or [], params or {}, chain.get("model_step_idx"),
             chain.get("branch_path"), chain.get("source_index")],
            sort_keys=True,
        )
        return (
            *(row.get(key) for key in ("dataset_name", "model_name", "model_class", "fold_id", "partition", "preprocessings", "branch_id", "metric", "refit_context")),
            specification,
        )

    @staticmethod
    def _merge_resolve_conflict(
        target_store: WorkspaceStore,
        report: MergeReport,
        row: dict[str, Any],
        existing: list[dict[str, Any]],
        conflict_key: tuple[Any, ...],
        on_conflict: str,
    ) -> bool:
        """Resolve a natural-key conflict for *row* in *target_store*.

        Compare only the snapshot of prior-source rows. Return ``True`` to
        skip a source row; otherwise delete replaced rows from the store and
        snapshot before creating the incoming row's target context.
        """
        conflicts = [ex_row for ex_row in existing if ex_row["_conflict_key"] == conflict_key]
        if not conflicts:
            return False
        report.conflicts_resolved += 1
        if on_conflict == "keep_existing":
            return True
        if on_conflict == "keep_best":
            src_score = row.get("val_score")
            if src_score is None or np.isnan(src_score):
                return True
            ascending = _infer_ascending(row.get("metric") or "rmse")
            for ex_row in conflicts:
                ex_score = ex_row.get("val_score")
                if ex_score is not None and not np.isnan(ex_score) and (ex_score <= src_score if ascending else ex_score >= src_score):
                    return True
        for ex_row in conflicts:
            target_store.delete_prediction(ex_row["prediction_id"])
            existing.remove(ex_row)
        return False

    @staticmethod
    def _merge_save_row(
        target_store: WorkspaceStore,
        source_store: WorkspaceStore,
        row: dict[str, Any],
        ds: str,
        pred_id: Any,
        target_pipeline_id: str,
        target_chain_id: str,
    ) -> None:
        """Save *row* into *target_store* and copy its arrays from *source_store*.

        Performs the JSON normalisation of ``scores``/``best_params``, the
        ``save_prediction`` call, and the conditional ``save_batch`` of arrays
        exactly as the original inline block, in the same order and with the
        same side effects.
        """
        scores = row.get("scores")
        if isinstance(scores, str):
            try:
                scores = json.loads(scores)
            except (json.JSONDecodeError, TypeError):
                scores = {}
        best_params = row.get("best_params")
        if isinstance(best_params, str):
            try:
                best_params = json.loads(best_params)
            except (json.JSONDecodeError, TypeError):
                best_params = {}

        new_pred_id = target_store.save_prediction(
            pipeline_id=target_pipeline_id,
            chain_id=target_chain_id,
            dataset_name=ds,
            model_name=row.get("model_name", ""),
            model_class=row.get("model_class", ""),
            fold_id=row.get("fold_id", ""),
            partition=row.get("partition", ""),
            val_score=row.get("val_score"),
            test_score=row.get("test_score"),
            train_score=row.get("train_score"),
            metric=row.get("metric", "rmse"),
            task_type=row.get("task_type", "regression"),
            n_samples=row.get("n_samples") or 0,
            n_features=row.get("n_features") or 0,
            scores=scores or {},
            best_params=best_params or {},
            preprocessings=row.get("preprocessings", ""),
            branch_id=row.get("branch_id"),
            branch_name=row.get("branch_name"),
            exclusion_count=row.get("exclusion_count") or 0,
            exclusion_rate=row.get("exclusion_rate") or 0.0,
            refit_context=row.get("refit_context"),
        )

        # Copy arrays
        arrays = source_store.array_store.load_single(pred_id, dataset_name=ds)
        if arrays:
            y_true = arrays.get("y_true")
            y_pred = arrays.get("y_pred")
            X = arrays.get("X")
            spectra = arrays.get("spectra")
            has_arrays = (
                (y_true is not None and isinstance(y_true, np.ndarray) and y_true.size > 0)
                or (y_pred is not None and isinstance(y_pred, np.ndarray) and y_pred.size > 0)
                or (X is not None and isinstance(X, np.ndarray) and X.size > 0)
                or (spectra is not None and isinstance(spectra, np.ndarray) and spectra.size > 0)
            )
            if has_arrays:
                target_store.array_store.save_batch(
                    [
                        {
                            "prediction_id": new_pred_id,
                            "dataset_name": ds,
                            "model_name": row.get("model_name", ""),
                            "fold_id": row.get("fold_id", ""),
                            "partition": row.get("partition", ""),
                            "metric": row.get("metric", ""),
                            "val_score": row.get("val_score"),
                            "task_type": row.get("task_type", ""),
                            "y_true": y_true,
                            "y_pred": y_pred,
                            "y_proba": arrays.get("y_proba"),
                            "X": arrays.get("X"),
                            "spectra": arrays.get("spectra"),
                            "sample_indices": arrays.get("sample_indices"),
                            "weights": arrays.get("weights"),
                            "sample_metadata": arrays.get("sample_metadata"),
                            "result_metadata": arrays.get("result_metadata"),
                        }
                    ]
                )

    @classmethod
    def merge_stores(
        cls,
        sources: list[str | Path],
        target: str | Path,
        *,
        on_conflict: str = "keep_best",
        datasets: list[str] | None = None,
    ) -> MergeReport:
        """Merge predictions from multiple workspace stores into a target.

        Args:
            sources: List of workspace directory paths to merge from.
            target: Target workspace directory (created if needed).
            on_conflict: Conflict resolution strategy:

                - ``"keep_best"``: keep the prediction with the best
                  ``val_score`` (lowest for error metrics).
                - ``"keep_existing"``: keep the target's prediction.
                - ``"overwrite"``: always overwrite with the source.
            datasets: If given, only merge predictions for these datasets.

        Returns:
            A :class:`MergeReport` summarising the operation.
        """
        if on_conflict not in {"keep_best", "keep_existing", "overwrite"}:
            raise ValueError(f"Unknown conflict strategy: {on_conflict}")
        backend = cls._require_store_backend()
        report = MergeReport(total_sources=len(sources))
        target_store = backend(Path(target))
        all_datasets: set[str] = set()
        # Cache for merge run/pipeline/chain per source to satisfy FK constraints
        _merge_pipelines: dict[str, tuple[str, str]] = {}  # source_path -> (pipeline_id, chain_id)

        try:
            for source_path in sources:
                src_key = str(source_path)
                try:
                    source_store = backend(Path(source_path))
                except Exception as exc:
                    report.errors.append(f"Failed to open {source_path}: {exc}")
                    continue

                try:
                    src_df = source_store.query_predictions(dataset_name=None)
                    if src_df.is_empty():
                        continue

                    # Build unique dataset list from source
                    src_datasets = set(src_df["dataset_name"].to_list()) if "dataset_name" in src_df.columns else set()
                    relevant_datasets = src_datasets & set(datasets) if datasets else src_datasets

                    if not relevant_datasets:
                        continue

                    # Only prior-source rows can conflict with this source's variants.
                    existing = target_store.query_predictions().to_dicts()
                    for existing_row in existing:
                        existing_row["_conflict_key"] = cls._merge_conflict_key(target_store, existing_row)
                    _merge_pipelines.clear()

                    for row in src_df.iter_rows(named=True):
                        ds = row.get("dataset_name", "")
                        if ds not in relevant_datasets:
                            continue

                        all_datasets.add(ds)
                        pred_id = row["prediction_id"]

                        # Check for natural key conflict in target
                        conflict_key = cls._merge_conflict_key(source_store, row)
                        if cls._merge_resolve_conflict(target_store, report, row, existing, conflict_key, on_conflict):
                            continue

                        target_pipeline_id, target_chain_id = cls._merge_ensure_target_context(
                            target_store, _merge_pipelines, src_key, source_path, relevant_datasets, source_store, row,
                        )
                        cls._merge_save_row(
                            target_store,
                            source_store,
                            row,
                            ds,
                            pred_id,
                            target_pipeline_id,
                            target_chain_id,
                        )

                        report.predictions_merged += 1
                finally:
                    source_store.close()

            report.datasets_merged = sorted(all_datasets)
        finally:
            target_store.close()

        return report

    def clean_dead_links(self, *, dry_run: bool = False) -> dict[str, int]:
        """Remove orphaned metadata or array entries.

        Compares prediction IDs in the store against prediction IDs in
        the Parquet array files and removes entries that exist in only
        one side.

        Args:
            dry_run: If ``True``, report counts without deleting.

        Returns:
            ``{metadata_orphans_removed, array_orphans_found}``
        """
        store = self._require_store()

        df = store.query_predictions()
        db_ids = set(df["prediction_id"].to_list()) if not df.is_empty() else set()

        check = store.array_store.integrity_check(expected_ids=db_ids)
        # missing_ids: in the store but not in Parquet (metadata orphans)
        # orphan_ids: in Parquet but not in the store (array orphans → cleaned by compact)
        metadata_orphans = check["missing_ids"]
        array_orphans = check["orphan_ids"]

        removed_meta = 0
        if not dry_run:
            for pid in metadata_orphans:
                store.delete_prediction(pid)
                removed_meta += 1
            if array_orphans:
                # Tombstone the orphans first — compaction only removes tombstoned
                # rows — then compact through the validated path, which protects any
                # id that is (or has become) live again by dropping its tombstone.
                store.array_store.delete_batch(set(array_orphans))
                store.compact_arrays()

        return {
            "metadata_orphans_removed": removed_meta if not dry_run else len(metadata_orphans),
            "array_orphans_found": len(array_orphans),
        }

    def remove_bottom(
        self,
        fraction: float,
        metric: str = "val_score",
        *,
        partition: str = "val",
        dataset_name: str | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Remove the worst-performing predictions.

        Args:
            fraction: Fraction of predictions to remove (0.0–1.0), rounded
                down within each stored metric when ranking partition scores.
            metric: Score column to rank by.
            partition: Partition to filter.
            dataset_name: Optional dataset filter.
            dry_run: If ``True``, report counts without deleting.

        Returns:
            ``{removed, remaining, threshold_score}``
        """
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between 0 and 1")
        store = self._require_store()

        df = store.query_predictions(dataset_name=dataset_name, partition=partition)
        if df.is_empty():
            return {"removed": 0, "remaining": 0, "threshold_score": None}

        if metric not in df.columns:
            raise ValueError(f"Column '{metric}' not found in predictions")

        # Stored partition scores use each row's metric. Different metrics
        # have different units, so remove the requested fraction within each.
        groups = df.partition_by("metric", maintain_order=True) if metric in {"val_score", "test_score", "train_score"} else [df]
        removals = []
        for group in groups:
            score_metric = group["metric"][0] if metric in {"val_score", "test_score", "train_score"} else metric
            ascending = _infer_ascending(score_metric or "rmse")
            if group.schema[metric].is_float():
                group = group.with_columns(pl.col(metric).fill_nan(None))
            sorted_df = group.sort(metric, descending=not ascending, nulls_last=True)
            removals.append(sorted_df.tail(int(len(group) * fraction)))
        to_remove = pl.concat(removals)
        n_remove = len(to_remove)
        threshold_score = to_remove[metric][0] if n_remove and len(groups) == 1 else None

        if not dry_run:
            for pid in to_remove["prediction_id"].to_list():
                store.delete_prediction(pid)

        return {
            "removed": n_remove if not dry_run else 0,
            "remaining": len(df) - (n_remove if not dry_run else 0),
            "threshold_score": threshold_score,
        }

    def remove_dataset(self, dataset_name: str, *, dry_run: bool = False) -> dict[str, Any]:
        """Remove all predictions for a dataset.

        Args:
            dataset_name: Dataset to remove.
            dry_run: If ``True``, report counts without deleting.

        Returns:
            ``{predictions_removed, parquet_deleted}``
        """
        store = self._require_store()

        df = store.query_predictions(dataset_name=dataset_name)
        count = len(df)

        if dry_run:
            parquet_exists = store.array_store._parquet_path(dataset_name).exists()
            return {"predictions_removed": count, "parquet_deleted": parquet_exists}

        deleted = store.delete_dataset_predictions(dataset_name)
        return {"predictions_removed": deleted, "parquet_deleted": deleted > 0}

    def remove_run(self, run_id: str, *, dry_run: bool = False) -> dict[str, int]:
        """Remove a run and all its descendants.

        Args:
            run_id: Run to delete.
            dry_run: If ``True``, report counts without deleting.

        Returns:
            ``{rows_removed}``
        """
        store = self._require_store()

        if dry_run:
            df = store.query_predictions(run_id=run_id)
            return {"rows_removed": len(df)}

        total = store.delete_run(run_id)
        return {"rows_removed": total}

    def compact(self, dataset_name: str | None = None) -> dict[str, dict[str, Any]]:
        """Compact Parquet files: apply tombstones, deduplicate, re-sort.

        Delegates to :meth:`WorkspaceStore.compact_arrays`, which validates
        tombstones against committed SQLite metadata so a stale tombstone can
        never remove a live prediction's arrays.

        Args:
            dataset_name: If given, compact only that dataset.

        Returns:
            Per-dataset compaction stats.
        """
        store = self._require_store()
        return cast("dict[str, dict[str, Any]]", store.compact_arrays(dataset_name))

    def _find_store_db_path(self, workspace_path: Path) -> Path | None:
        """Locate the metadata store file in a workspace directory.

        Checks ``store.sqlite`` first (current engine), then
        ``store.duckdb`` (legacy engine before migration).
        """
        for name in ("store.sqlite", "store.duckdb"):
            candidate = workspace_path / name
            if candidate.exists():
                return candidate
        return None

    def store_stats(self) -> dict[str, Any]:
        """Combined metadata store + Parquet array storage statistics.

        Works with both an attached store and in detached mode
        (re-opens the store temporarily using ``_workspace_path``).

        Returns:
            ``{db_file_bytes, tables: {...}, arrays: {...}}``
        """
        # Attached mode: use existing store
        if self._store is not None:
            store = self._store
            db_path = self._find_store_db_path(store.workspace_path)
            db_bytes = db_path.stat().st_size if db_path is not None and db_path.exists() else 0

            tables: dict[str, int] = {}
            for table_name in ("runs", "pipelines", "chains", "predictions", "artifacts", "logs"):
                df = store._fetch_pl(f"SELECT COUNT(*) AS cnt FROM {table_name}")
                tables[table_name] = df["cnt"][0] if not df.is_empty() else 0

            return {"db_file_bytes": db_bytes, "tables": tables, "arrays": store.array_store.stats()}

        # Detached mode: re-open the store temporarily
        if self._workspace_path is None:
            raise RuntimeError("This operation requires a workspace store (not available in portable/in-memory mode).")

        backend = self._require_store_backend()
        db_path = self._find_store_db_path(self._workspace_path)
        db_bytes = db_path.stat().st_size if db_path is not None and db_path.exists() else 0

        store = backend(self._workspace_path)
        try:
            tables = {}
            for table_name in ("runs", "pipelines", "chains", "predictions", "artifacts", "logs"):
                df = store._fetch_pl(f"SELECT COUNT(*) AS cnt FROM {table_name}")
                tables[table_name] = df["cnt"][0] if not df.is_empty() else 0

            return {"db_file_bytes": db_bytes, "tables": tables, "arrays": store.array_store.stats()}
        finally:
            store.close()

    def query(self, sql: str) -> pl.DataFrame:
        """Run arbitrary read-only SQL against the metadata store.

        Args:
            sql: SQL query string.

        Returns:
            Query result as a :class:`polars.DataFrame`.
        """
        store = self._require_store()
        return store._fetch_pl(sql)

    # =========================================================================
    # DUNDER METHODS
    # =========================================================================

    def __len__(self) -> int:
        """Return number of buffered predictions."""
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"Predictions({len(self._buffer)} entries)" if self._buffer else "Predictions(empty)"

    def __str__(self) -> str:
        if not self._buffer:
            return "Predictions: No predictions stored"
        datasets = self.get_datasets()
        models = self.get_models()
        return f"Predictions: {len(self._buffer)} entries\n   Datasets: {datasets}\n   Models: {models}"
