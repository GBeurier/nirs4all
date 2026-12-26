"""In-memory prediction records, ranking, filtering and portable table reads.

A native workspace is opened only for the duration of a read. Complete
experiments are published by the execution owner, never one row at a time.
"""

from __future__ import annotations

import contextlib
import json
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import polars as pl

from nirs4all.core import metrics as evaluator
from nirs4all.core.logging import get_logger
from nirs4all.core.task_type import matches_task_type

from ._predictions.result import PredictionResult, PredictionResultsList, _specimen_probabilities
from ._predictions.target_codec import decode_target_array

if TYPE_CHECKING:
    from nirs4all.api.result import PredictResult
    from nirs4all.workspace.store import WorkspaceStore

logger = get_logger(__name__)

__all__ = ["MergeReport", "Predictions", "PredictionResult", "PredictionResultsList"]

_PREDICTION_ARRAY_KEYS = {"y_true", "y_pred", "y_proba", "X", "spectra"}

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



_CASE_INSENSITIVE_COLS = {"model_name", "model_classname", "preprocessings", "dataset_name", "config_name"}


def _final_identity(row: dict[str, Any]) -> tuple:
    """Identify the fitted model of a final row, whatever its partition."""
    return (
        row.get("dataset_name"), row.get("config_name"), row.get("pipeline_id"), row.get("pipeline_uid"), row.get("chain_id"),
        row.get("model_name"), row.get("model_classname"), row.get("preprocessings"), row.get("step_idx"),
        row.get("branch_id"), tuple(row.get("branch_path") or []), row.get("target_processing"), row.get("refit_context"),
    )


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
        "created_at": datetime.now(UTC).isoformat(),
    }


# ---------------------------------------------------------------------------
# Predictions facade
# ---------------------------------------------------------------------------


class Predictions:
    """Accumulate or inspect a detached set of predictions.

    Args:
        db_path: Optional native Core project directory or standalone Parquet file.
        dataset_name: Optional dataset filter for a workspace read.
        load_arrays: Include point arrays when opening a workspace.
        store: Open :class:`WorkspaceStore` for :meth:`query`, :meth:`store_stats`,
            :meth:`remove_run` and :meth:`remove_dataset`. Its rows are not loaded.

    Examples:
        >>> rows = Predictions()
        >>> saved = Predictions.from_workspace("workspace")
        >>> table = Predictions.from_parquet("wheat.parquet")
    """

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        dataset_name: str | None = None,
        load_arrays: bool = True,
        store: WorkspaceStore | None = None,
    ) -> None:
        self._store = store
        self._workspace_path: Path | None = None
        # In-memory buffer for predictions accumulated during a pipeline run.
        self._buffer: list[dict[str, Any]] = []
        # Dataset repetition column for by_repetition=True resolution
        self._dataset_repetition: str | None = None
        # Dataset-level aggregation defaults for visualization helpers
        self._dataset_aggregate: str | None = None
        self._dataset_aggregate_method: str | None = None
        self._dataset_aggregate_exclude_outliers: bool = False
        # The words of the report, from ``run(report_naming=...)``.
        self._report_naming = "nirs"

        if db_path is not None:
            self._open_from_path(Path(db_path), dataset_name=dataset_name, load_arrays=load_arrays)

    if not TYPE_CHECKING:  # A type checker reports these names as unknown.
        def __getattr__(self, name: str) -> Any:
            from nirs4all.workspace._retired import PREDICTIONS, missing_attribute

            raise missing_attribute(self, name, PREDICTIONS)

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
        else:
            from nirs4all.workspace.store import WorkspaceStore

            if path.suffix in (".sqlite", ".duckdb"):  # The database file inside a workspace.
                path = path.parent
            with WorkspaceStore.open_readonly(path) as store:
                store.load_predictions(self, dataset_name, load_arrays)
            self._workspace_path = path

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
            if row.get("prediction_id") is not None:
                self._buffer[-1].update(id=row["prediction_id"], prediction_id=row["prediction_id"])

    def close(self) -> None:
        """A detached table has no open handles. Its rows remain available."""

    def __enter__(self) -> Predictions:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @classmethod
    def from_workspace(
        cls,
        workspace_path: str | Path,
        *,
        dataset_name: str | None = None,
        load_arrays: bool = True,
    ) -> Predictions:
        """Load predictions from a workspace store.

        Opens a read-only workspace snapshot, queries predictions (with optional
        dataset filter), loads associated arrays (y_true, y_pred), closes
        the store, and returns a pure in-memory ``Predictions`` instance.

        Args:
            workspace_path: Native Core project directory.
            dataset_name: Optional dataset name filter.
            load_arrays: If ``True`` (default), load y_true/y_pred arrays
                for each prediction.  Set to ``False`` for metadata-only
                queries (faster, but no scatter/residual plots).

        Returns:
            A ``Predictions`` instance with the buffer populated from
            the store.  The store is closed; the instance is purely
            in-memory.

        Raises:
            FileNotFoundError: If the workspace database is missing.

        Example:
            >>> predictions = Predictions.from_workspace("workspace")
            >>> predictions.top(5)
        """
        return cls(workspace_path, dataset_name=dataset_name, load_arrays=load_arrays)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> Predictions:
        """Open predictions from a file with auto-detection.

        Args:
            path: Native workspace directory, the database file inside it, or a standalone Parquet file.
            **kwargs: Forwarded to ``__init__`` (``dataset_name``,
                ``load_arrays``).

        Returns:
            A ``Predictions`` instance.
        """
        return cls(path, **kwargs)

    @classmethod
    def from_parquet(cls, parquet_path: str | Path) -> Predictions:
        """Load predictions from a standalone Parquet file.

        Preserve exported prediction IDs and the class order of probability
        columns. For native classifiers, class IDs index the original names in
        ``result_metadata["dagml_projection"]["classification_axis"]``. Names
        for unseen held-out labels extend the truth vocabulary only.

        Args:
            parquet_path: Path to the ``.parquet`` file.

        Returns:
            A ``Predictions`` instance in portable mode.
        """
        return cls(parquet_path)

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

    def _restore_dataset_contexts(self, contexts: list[dict[str, Any]]) -> None:
        """Restore dataset-level settings shared by the loaded predictions."""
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
        stack_inputs: bool = True,
        **filters: Any,
    ) -> PredictionResultsList | dict[tuple, PredictionResultsList]:
        """Get top *n* predictions ranked by a metric.

        Args:
            n: Number of top models to return.  When ``group_by`` is set,
               this means top *n* **per group**.
            rank_metric: Metric to rank by.  Empty string uses the stored
               metric from the prediction record.
            rank_partition: Partition to rank on (default ``"val"``).
            score_scope: Controls how refit (final) entries interact with
               CV entries in ranking.  One of:

               - ``"refit"``: Only refit entries (``fold_id="final"``),
                 ranked by their selection score (``selection_score``), or by
                 their own score with ``rank_partition="test"`` or ``"train"``.
                 ``"final"`` is an alias for ``"refit"``.
               - ``"folds"``: Only CV fold entries (exclude refit entries).
                 ``"cv"`` is an alias for ``"folds"``.
               - ``"all"``: All entries (refit + CV) ranked together
                 by score. For validation ranking, refit entries use their
                 selection evidence and require the requested selection metric.
                 ``"mix"`` and ``"auto"`` are aliases for ``"all"``.
               - ``"flat"``: All entries ranked equally, no special
                 treatment for refit entries.

               Default is ``"all"``.  Simple pipelines without a refit
               phase have no ``fold_id="final"`` entries, so ``"all"``
               is the only default that returns something for them.
            display_metrics: Metrics to compute for display.
            display_partition: Partition to display results from.
            aggregate_partitions: If ``True``, add train/val/test dicts.
            ascending: Sort order. The default uses the metric objective.
                Specify the direction for diagnostics such as signed bias or custom scores.
            group_by_fold: If ``True``, select top *n* per fold, adding
                ``fold_id`` to any explicit ``group_by`` identity.
            by_repetition: Aggregate predictions by repetition column.
                - ``True``: Uses ``dataset.repetition`` from context
                  (requires :meth:`set_repetition_column` to be called).
                - ``str``: Explicit column name or ``"y"`` for target grouping.
                - ``False``/``None`` (default): No aggregation.
                ``aggregate`` is accepted as another name, as in the charts.
            repetition_method: Aggregation method for repetitions:
                ``"mean"``, ``"median"``, or ``"vote"``. By default, the method
                that the dataset declares for this column, else ``"mean"``.
                ``aggregate_method`` is accepted as another name.
            repetition_exclude_outliers: If ``True``, exclude outlier
                measurements before aggregating within each group.
                ``aggregate_exclude_outliers`` is accepted as another name.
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
            stack_inputs: ``False`` leaves out the base models of a stack with a final
                model, which is the model to compare with the other pipelines.
                Refit entries never hold them.
            **filters: Additional filter criteria.

        Returns:
            ``PredictionResultsList`` or grouped dict.
        """
        # Phase 1: resolve repetition options from caller args + dataset context.
        # ``aggregate``, ``aggregate_method`` and ``aggregate_exclude_outliers`` are the
        # names of the same options in the charts and in the dataset configuration.
        aggregate = filters.pop("aggregate", None)
        aggregate_method = filters.pop("aggregate_method", None)
        aggregate_exclude_outliers = filters.pop("aggregate_exclude_outliers", None)
        by_repetition = (aggregate or None) if by_repetition is None else by_repetition
        repetition_method = aggregate_method if repetition_method is None else repetition_method
        repetition_exclude_outliers = repetition_exclude_outliers or bool(aggregate_exclude_outliers)
        effective_by_repetition, effective_repetition_method, effective_repetition_exclude_outliers = self._resolve_repetition_options(by_repetition, repetition_method, repetition_exclude_outliers)

        # Phase 2: strip non-filter kwargs and normalise the score_scope alias.
        self._strip_non_filter_kwargs(filters)
        _scope_aliases = {"auto": "all", "mix": "all", "final": "refit", "cv": "folds"}
        effective_scope = _scope_aliases.get(score_scope, score_scope)

        # Phase 3: filter the in-memory buffer into matching candidate copies.
        candidates = self._collect_candidates(filters, effective_scope, rank_partition, task_type)

        # Phase 4: deduplicate refit (final) entries by model identity.
        candidates = self._dedupe_final_candidates(candidates, display_partition)
        if effective_scope == "refit" or not stack_inputs:
            # The base models of a stack are its inputs. They do not hide the models of the other pipelines.
            roles = [row.get("stacking_role") or ((row.get("result_metadata") or {}).get("dagml_projection") or {}).get("stacking_role") for row in candidates]
            stacks = {row.get("config_name") for row, role in zip(candidates, roles, strict=True) if role == "meta"}
            candidates = [row for row, role in zip(candidates, roles, strict=True) if role == "meta" or row.get("config_name") not in stacks]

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
            ascending = evaluator.ranking_ascending(effective_metric)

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

    def report(self, naming: str | None = None) -> list[dict[str, Any]]:
        """The report table: one row for each model of each dataset, the best cross-validation score first.

        A row has the cross-validation score (``cv_score``), the mean of the scores of the folds
        (``cv_fold_mean``), the score of the final model on the test set (``test_score``), those of the
        averaged fold models, and in ``partitions`` every metric and the statistics of the true values.
        ``names`` gives the title of each score. Core computes the table.

        Args:
            naming: ``"nirs"`` for RMSECV and RMSEP, or ``"ml"`` for the words of machine learning.
                By default the ``report_naming`` of the run.

        Examples:
            >>> import pandas as pd
            >>> pd.DataFrame(result.predictions.report())[["model_name", "cv_score", "test_score"]]
        """
        from nirs4all_core import Predictions as CorePredictions

        from ._predictions.core_results import core_results

        tables = (CorePredictions(core_results(self.filter_predictions(dataset_name=name))) for name in self.get_datasets())
        return [row for table in tables for row in table.report(naming or self._report_naming)]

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
        no column is available.  Without a method, the column of the dataset is
        aggregated as the dataset declares, like the ``_agg`` rows.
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
        if repetition_method is None and effective_by_repetition and effective_by_repetition in (self._dataset_repetition, self._dataset_aggregate):
            repetition_method = self._dataset_aggregate_method
            repetition_exclude_outliers = repetition_exclude_outliers or self._dataset_aggregate_exclude_outliers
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
            if refit_context == "standalone_prediction":  # Saved without a run: no model of this workspace to rank.
                continue

            # Apply score_scope filtering
            if effective_scope == "refit" and not is_final:
                continue
            if effective_scope == "folds" and (is_final or refit_context is not None):
                continue

            # REFIT validation comes from the selection event. Explicit train
            # and test diagnostics must rank the requested measurement itself.
            selection_rank = is_final and rank_partition not in ("train", "test") and (effective_scope == "refit" or rank_partition == "val")
            if rank_partition and not selection_rank and r.get("partition") != rank_partition:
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
                final_groups.setdefault(_final_identity(c), []).append(c)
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

        Honor an explicit metric or the shared native selection objective.
        Otherwise use balanced accuracy for classification or the first
        stored regression metric.
        ``candidates`` must be non-empty.
        """
        if rank_metric:
            return rank_metric
        stored_metric = candidates[0].get("metric")
        if stored_metric and all(
            row.get("metric") == stored_metric and (row.get("result_metadata") or {}).get("dagml_projection")
            for row in candidates
        ):
            return str(stored_metric)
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

        Finals ranked by validation use their selection evidence, regardless
        of the display partition. Ranking them by train or test must be asked for.
        Candidates with ``None``/``NaN`` scores are dropped, then the survivors
        are sorted by ``rank_score`` (descending when ``not ascending``).
        Returns the filtered, sorted list.
        """
        partition_key = f"{rank_partition}_score" if rank_partition in ("val", "test", "train") else "val_score"
        by_rep_str = effective_by_repetition if isinstance(effective_by_repetition, str) else None
        # One model trained without a splitter: nothing is chosen, so its rows show their own scores.
        single_model = all(r["is_final"] and r.get("refit_context") == "full_train" for r in candidates) and len({_final_identity(r) for r in candidates}) == 1
        for r in candidates:
            projection = (r.get("result_metadata") or {}).get("dagml_projection") or {}
            unit_validation = projection.get("unit_validation")
            selection_rank = (r["is_final"] and rank_partition not in ("train", "test")
                              and (effective_scope == "refit" or rank_partition == "val" and not single_model))
            if selection_rank and r.get("refit_context") == "full_train" and not single_model:
                # Display aliases for unsplit runs are never selection evidence.
                r["rank_score"] = None
                continue
            if unit_validation and (selection_rank or (not r["is_final"] and rank_partition == "val" and not by_rep_str)):
                # Rank on the native Group evidence. Keep val_score and all
                # displayed arrays at the physical sample level.
                if effective_metric not in unit_validation["metrics"]:
                    # DAG-ML withholds the R2 of a fold whose truth has no variance.
                    withheld = evaluator._METRIC_NAMES.get(effective_metric) == "r2" and "rmse" in unit_validation["metrics"]
                    if withheld or (selection_rank and effective_scope != "refit"):
                        r["rank_score"] = None
                        continue
                    raise ValueError(f"Independent-unit validation has no '{effective_metric}' measurement")
                r["rank_score"] = unit_validation["metrics"][effective_metric]
                r["selection_level"] = "group"
                continue
            if r["is_final"]:
                # Selecting among refit artifacts must use evidence produced
                # before the held-out test target is observed. Native rows use
                # ``val_score`` as the selection-score compatibility field.
                if selection_rank:
                    score = r.get("selection_score")
                    if score is None:
                        score = r.get("val_score")
                    selection_metric = r.get("selection_metric") or r.get("metric") or effective_metric
                    if score is not None and selection_metric != effective_metric:
                        if effective_scope != "refit":
                            r["rank_score"] = self._cross_validated_score(
                                r, effective_metric, by_rep_str, effective_repetition_method, effective_repetition_exclude_outliers,
                            )
                            continue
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
                r["rank_score"] = score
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

    def _cross_validated_score(self, final: dict[str, Any], metric: str, *repetition: Any) -> float | None:
        """Read ``metric`` for a final row from the averaged validation row of its own variant and run."""
        def variant(row: dict[str, Any]) -> tuple:
            metadata = row.get("result_metadata") or {}
            return (
                row.get("dataset_name"), re.sub(r"_refit(_[a-z_]+t\d+)*$", "", str(row.get("config_name") or "")), row.get("model_name"), row.get("step_idx"),
                row.get("branch_id"), (metadata.get("dagml_projection") or {}).get("variant_id"), metadata.get("workspace_run"),
            )

        wanted = variant(final)
        rows = [row for row in self._buffer if row.get("partition") == "val" and row.get("fold_id") in ("macro", "avg") and variant(row) == wanted]
        rows.sort(key=lambda row: row["fold_id"] != "macro")
        return self._get_rank_score(rows[0], metric, "val", "val_score", *repetition) if rows else None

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
                agg_y_true, agg_y_pred, agg_proba, was_agg = self._apply_aggregation(
                    y_true,
                    y_pred,
                    _specimen_probabilities(row),
                    metadata,
                    by_repetition,
                    row.get("model_name", ""),
                    repetition_method,
                    repetition_exclude_outliers,
                    class_labels=evaluator.prediction_classes(row), task_type=row.get("task_type"),
                )
                if was_agg and agg_y_true is not None and agg_y_pred is not None:
                    return evaluator.prediction_scores(
                        agg_y_true, agg_y_pred, [metric], probabilities=agg_proba, class_labels=evaluator.prediction_classes(row),
                        multiclass=row.get("task_type") == "multiclass_classification", task_type=row.get("task_type"),
                    )[metric]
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
            return evaluator.prediction_scores(
                y_true, y_pred, [metric], probabilities=row.get("y_proba"), class_labels=evaluator.prediction_classes(row),
                multiclass=row.get("task_type") == "multiclass_classification", task_type=row.get("task_type"),
            )[metric]
        return None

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
        *,
        class_labels: Sequence[object] | None = None,
        task_type: str | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
        """Apply aggregation to predictions by a group column.

        Args:
            y_true: True values array.
            y_pred: Predicted values array.
            y_proba: Optional class probabilities.
            class_labels: Class IDs in probability column order.
            task_type: Declared task. Only undeclared tasks use numeric inference.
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
            # Several targets identify a sample by their complete row of values.
            group_ids = y_true if y_true.ndim < 2 or y_true.shape[1] == 1 else np.unique(y_true, axis=0, return_inverse=True)[1].ravel()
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
            class_labels=class_labels, task_type=task_type,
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
        # Fallback to test partition, never to choose among refit models
        if not results_list and score_scope not in ("refit", "final"):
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

    @staticmethod
    def classification_labels(row: dict[str, Any], field: Literal["y_true", "y_pred"] = "y_pred") -> np.ndarray:
        """Recover original class labels for a native workspace or Parquet row.

        A column of model probabilities always follows the fitted vocabulary.
        A class first seen in the test set may occur only in observed targets.
        Scores, continuous averages and missing targets are not class IDs.
        """
        if field not in ("y_true", "y_pred") or row.get(field) is None:
            raise ValueError("Classification labels require a loaded y_true or y_pred array")
        projection = (row.get("result_metadata") or {}).get("dagml_projection") or {}
        axis = projection.get("classification_axis")
        if not axis or axis.get("label_type") not in {"str", "int64"} or axis.get("schema_version") not in (1, 2, 3):
            raise ValueError("Classification labels require a recorded native class axis")
        labels = axis["label_names"]
        if axis["class_labels"] != list(range(len(labels))):
            raise ValueError("Class IDs must identify the fitted vocabulary in order")
        if field == "y_true" and axis["schema_version"] == 2 and row.get("native_partition", row.get("partition")) == "test":
            labels = [*labels, *axis["held_out_label_names"]]
        ids = np.asarray(row[field])
        if axis["schema_version"] == 3:
            targets = axis.get("target_names")
            if (axis["label_type"] != "int64" or labels != ["0", "1"] or axis.get("ensemble") != "hard_vote"
                    or not isinstance(targets, list) or len(targets) < 2 or ids.ndim != 2 or len(targets) != ids.shape[1]
                    or targets != projection.get("target_names")):
                raise ValueError("Binary decisions must match their ordered target axis")
        if ids.dtype.kind not in "iuf" or not np.all((ids >= 0) & (ids < len(labels)) & (ids == np.floor(ids))):
            raise ValueError("A class ID is outside the recorded classification axis")
        names = np.asarray(labels, dtype=str if axis["label_type"] == "str" else np.int64)
        return names[ids.astype(np.int64)]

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
        if self._report_naming == "nirs":
            self._report_naming = other._report_naming

    # =========================================================================
    # WORKSPACE MAINTENANCE
    # =========================================================================

    def _require_store(self) -> WorkspaceStore:
        if self._store is None:
            raise RuntimeError("This operation requires a workspace store (not available in portable/in-memory mode).")
        return self._store

    @classmethod
    def merge_stores(
        cls,
        sources: list[str | Path],
        target: str | Path,
        *,
        on_conflict: str = "keep_best",
        datasets: list[str] | None = None,
    ) -> MergeReport:
        """Merge the runs of several workspaces into a target.

        Each run is copied complete, with its scores, arrays and final model.
        Two rows are in conflict when they have the same dataset, model, fold,
        partition, metric and pipeline specification. The row that loses is
        removed from the lists of the target.

        Args:
            sources: Existing workspaces to read. Unavailable sources are reported in the merge errors.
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
        from nirs4all.workspace._merge import merge_stores

        return merge_stores(sources, target, on_conflict=on_conflict, datasets=datasets)

    def remove_dataset(self, dataset_name: str, *, dry_run: bool = False) -> dict[str, Any]:
        """Remove all predictions of a dataset from the workspace. The runs stay in the history.

        Args:
            dataset_name: Dataset to remove.
            dry_run: If ``True``, report counts without removing.

        Returns:
            ``{predictions_removed, parquet_deleted}``. Core keeps the files of
            published runs, so ``parquet_deleted`` says that the arrays can no
            longer be read, not that the disk space is free.
        """
        store = self._require_store()
        removed = len(store._dataset_prediction_ids(dataset_name)) if dry_run else store.delete_dataset_predictions(dataset_name)
        return {"predictions_removed": removed, "parquet_deleted": removed > 0}

    def remove_bottom(
        self, fraction: float, metric: str = "val_score", *, partition: str = "val", dataset_name: str | None = None, dry_run: bool = False,
    ) -> dict[str, Any]:
        """Remove the worst predictions of the attached store.

        Args:
            fraction: Part of the predictions to remove (0.0 to 1.0), rounded
                down within each stored metric when ranking partition scores.
            metric: Score column to rank by.
            partition: Partition to filter.
            dataset_name: Optional dataset filter.
            dry_run: If ``True``, report what the call would remove, without removing it.

        Returns:
            ``{removed, remaining, threshold_score}``
        """
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between 0 and 1")
        store = self._require_store()
        rows = store.query_predictions(dataset_name=dataset_name, partition=partition)
        if rows.is_empty():
            return {"removed": 0, "remaining": 0, "threshold_score": None}
        if metric not in rows.columns:
            raise ValueError(f"Column '{metric}' not found in predictions")
        # Partition scores use the metric of each row. Different metrics have different units, so rank within each.
        by_metric = metric in {"val_score", "test_score", "train_score"}
        groups = rows.partition_by("metric", maintain_order=True) if by_metric else [rows]
        removals = []
        for group in groups:
            ascending = evaluator.infer_ascending((group["metric"][0] if by_metric else metric) or "rmse")
            if group.schema[metric].is_float():
                group = group.with_columns(pl.col(metric).fill_nan(None))
            removals.append(group.sort(metric, descending=not ascending, nulls_last=True).tail(int(len(group) * fraction)))
        worst = pl.concat(removals)
        threshold = worst[metric][0] if len(worst) and len(groups) == 1 else None
        removed = len(worst) if dry_run else store._delete_predictions(worst["prediction_id"].to_list)
        return {"removed": removed, "remaining": len(rows) - removed, "threshold_score": threshold}

    def remove_run(self, run_id: str, *, dry_run: bool = False) -> dict[str, int]:
        """Remove a run and all its descendants.

        Args:
            run_id: Run to delete.
            dry_run: If ``True``, count its predictions without deleting.

        Returns:
            ``{rows_removed}``
        """
        store = self._require_store()
        return {"rows_removed": store.query_predictions(run_id=run_id).height if dry_run else store.delete_run(run_id)}

    def store_stats(self) -> dict[str, Any]:
        """Count the stored rows and arrays of the attached store, or of the workspace that was read."""
        from nirs4all.workspace import _tables
        from nirs4all.workspace.store import WorkspaceStore

        if self._store is not None or self._workspace_path is None:
            return _tables.stats(self._require_store())
        with WorkspaceStore.open_readonly(self._workspace_path) as store:
            return _tables.stats(store)

    def query(self, sql: str) -> pl.DataFrame:
        """Run a read-only SQLite query on the metadata of the attached store.

        The tables are ``runs``, ``pipelines``, ``chains``, ``predictions``,
        ``artifacts``, ``logs``, ``projects``, ``conformal_results``,
        ``tuning_results``, ``robustness_results`` and ``v_chain_summary``.

        Args:
            sql: SQL query string.

        Returns:
            Query result as a :class:`polars.DataFrame`.
        """
        from nirs4all.workspace import _tables

        return _tables.query(self._require_store(), sql)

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
                source = entry.get("partitions", {}).get(p, entry)
                y_true, y_pred = source.get("y_true"), source.get("y_pred")
                if y_true is not None and y_pred is not None:
                    computed = evaluator.prediction_scores(
                        y_true, y_pred, metrics, probabilities=source.get("y_proba"), class_labels=evaluator.prediction_classes(source),
                        multiclass=source.get("task_type", entry.get("task_type")) == "multiclass_classification",
                        task_type=source.get("task_type", entry.get("task_type")),
                    )
                    scores_str += f" [{p}]: "
                    scores_str += ", ".join(f"[{k}:{v:.4f}]" if v is not None else f"[{k}:N/A]" for k, v in computed.items())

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
        *,
        class_labels: Sequence[object] | None = None,
        task_type: str | None = None,
        weights: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Aggregate predictions by group.

        For datasets with multiple samples per target (e.g., 4 measurements
        per sample ID), averages predictions within each group. Each column
        of a multi-target prediction is aggregated by itself.

        Args:
            y_pred: Predicted values (n_samples,) or (n_samples, n_targets).
            group_ids: Group identifiers (n_samples,).
            y_proba: Optional class probabilities (n_samples, n_classes).
            y_true: Optional true values, shaped like ``y_pred``.
            method: ``"mean"``, ``"median"``, or ``"vote"``. The median of declared class
                labels is their vote, with a warning.
            exclude_outliers: If ``True``, exclude outliers per group.
            outlier_threshold: Confidence level for regression outlier detection.
            weights: Nonnegative row weights for weighted_mean.
            class_labels: Class IDs in probability column order.
            task_type: Declared task. Only undeclared tasks use numeric inference.

        Returns:
            Dict with ``y_pred``, ``group_ids``, ``group_sizes`` and
            optional ``y_proba``, ``y_true``, ``outliers_excluded``.
        """
        import dag_ml

        from .reduction import _normalize_task

        if np.ndim(y_pred) == 2 and np.shape(y_pred)[1] > 1:
            predicted = np.asarray(y_pred)
            observed_targets = None if y_true is None else np.asarray(y_true)
            if y_proba is not None and np.size(y_proba):
                raise ValueError("Class probabilities cannot be aggregated for several targets")
            if observed_targets is not None and observed_targets.shape != predicted.shape:
                raise ValueError(f"y_true {observed_targets.shape} and y_pred {predicted.shape} must have the same shape")
            columns = [
                Predictions.aggregate(
                    predicted[:, target], group_ids, y_true=None if observed_targets is None else observed_targets[:, target],
                    method=method, exclude_outliers=exclude_outliers, outlier_threshold=outlier_threshold,
                    task_type=task_type, weights=weights,
                )
                for target in range(predicted.shape[1])
            ]
            return {
                name: value if name in {"group_ids", "group_sizes"} else np.column_stack([column[name] for column in columns])
                for name, value in columns[0].items()
            }
        values = np.asarray(y_pred).ravel()
        group_array = np.asarray(group_ids).ravel()
        if len(values) != len(group_array):
            raise ValueError(f"Length mismatch: y_pred ({len(values)}) != group_ids ({len(group_array)})")
        if any(label is None for label in group_array):
            inverse, unique_groups = pd.factorize(group_array, sort=True, use_na_sentinel=False)  # NumPy cannot sort None. Rows without a name are one group.
        else:
            unique_groups, inverse = np.unique(group_array, return_inverse=True)
        probabilities = None
        if y_proba is not None and np.size(y_proba):
            probabilities = np.asarray(y_proba, dtype=np.float64)
            if probabilities.ndim not in (1, 2) or len(probabilities) != len(values):
                raise ValueError("Class probabilities must have one row per prediction")
            if probabilities.ndim == 1 or probabilities.shape[1] == 1:
                positive = probabilities.ravel()
                probabilities = np.column_stack((1 - positive, positive))
            if class_labels is not None and (len(class_labels) != probabilities.shape[1] or len(set(class_labels)) != len(class_labels)):
                raise ValueError("class_labels must identify each probability column exactly once")

        task = _normalize_task(task_type)
        if task_type is not None and task is None:
            raise ValueError(f"Unknown prediction task {task_type!r}")
        classification = None if task is None else task == "classification"
        if method == "median" and classification and probabilities is None:
            warnings.warn("Class labels have no median. The most frequent label of each group is reported.", UserWarning, stacklevel=2)
            method = "vote"
        truth = None if y_true is None else np.asarray(y_true).ravel()
        # DAG reduces dense numeric columns. Keep original class labels, including
        # int64 values outside the exact range of binary64, on the host.
        predicted_names = true_names = None
        if classification or probabilities is not None:
            predicted_names, values = np.unique(values, return_inverse=True)
            if truth is not None:
                true_names, truth = np.unique(truth, return_inverse=True)
        try:
            reduced, observed, proba, sizes, excluded = dag_ml.aggregate_prediction_groups(
                np.asarray(values, dtype=np.float64), inverse, y_true=None if truth is None else np.asarray(truth, dtype=np.float64),
                y_proba=probabilities, method=cast("Literal['mean', 'median', 'vote', 'weighted_mean']", method),
                classification=classification, outlier_threshold=outlier_threshold if exclude_outliers else None,
                weights=None if weights is None else np.asarray(weights, dtype=np.float64).ravel(),
            )
        except dag_ml.DagMlError as exc:
            raise ValueError(str(exc)) from exc

        labels = (np.asarray(class_labels) if class_labels is not None else None) if proba is not None else predicted_names
        result: dict[str, Any] = {
            "y_pred": np.asarray(reduced) if labels is None else labels[np.asarray(reduced, dtype=np.intp)],
            "group_ids": unique_groups, "group_sizes": np.asarray(sizes, dtype=np.intp),
        }
        if proba is not None:
            result["y_proba"] = np.asarray(proba)
        if observed is not None:
            result["y_true"] = np.asarray(observed) if true_names is None else true_names[np.asarray(observed, dtype=np.intp)]
        if exclude_outliers:
            result["outliers_excluded"] = np.asarray(excluded, dtype=np.intp)
        return result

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
            class_labels=evaluator.prediction_classes(row), task_type=row.get("task_type"),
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
                # A presentation query must not overwrite the producer's scores.
                scores = enriched.get("scores") or {}
                enriched["scores"] = dict(json.loads(scores) if isinstance(scores, str) else scores)
                metrics = list(dict.fromkeys([stored_metric, *(name for group in enriched["scores"].values() for name in group if ":" not in name)]))
                read: dict[str, tuple[Any, ...]] = {entry_partition: (agg_y_true, agg_y_pred, agg_y_proba)}
                repeated = len(agg_y_pred) < len(row["y_pred"])
                without_rows: dict[str, tuple[Any, Any]] = {}
                # The scores of one row share one unit: score the other partitions per sample too, or give none.
                for partition, other in self.get_entry_partitions(row).items():
                    if partition == entry_partition or enriched.get(f"{partition}_score") is None:
                        continue
                    without_rows[partition] = enriched[f"{partition}_score"], enriched["scores"].pop(partition, {})
                    enriched[f"{partition}_score"] = None
                    truth = None if other is None else other.get("y_true")
                    if other is None or truth is None or not np.size(truth) or truth.dtype.kind == "f" and np.isnan(truth).any():
                        continue
                    *arrays, grouped = self._apply_aggregation(
                        truth, other.get("y_pred"), _specimen_probabilities(other), self._grouping_metadata(other, by_repetition), by_repetition,
                        row.get("model_name", ""), repetition_method, repetition_exclude_outliers, class_labels=evaluator.prediction_classes(other), task_type=row.get("task_type"),
                    )
                    if grouped:
                        read[partition] = tuple(arrays)
                        del without_rows[partition]
                        repeated |= len(np.asarray(arrays[1])) < len(other["y_pred"])
                if not repeated:  # Each sample has one row, so the cross-validation score of a final row is per sample already.
                    for partition, (score, measured) in without_rows.items():
                        enriched[f"{partition}_score"], enriched["scores"][partition] = score, measured
                for partition, (truth, points, probabilities) in read.items():
                    measured = evaluator.prediction_scores(
                        truth, points, metrics, probabilities=probabilities, class_labels=evaluator.prediction_classes(row),
                        multiclass=row.get("task_type") == "multiclass_classification", task_type=row.get("task_type"),
                    )
                    enriched[f"{partition}_score"] = measured[stored_metric]
                    enriched["scores"][partition] = measured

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
        source = enriched if entry_partition == display_partition else self.get_entry_partitions(row).get(display_partition)
        labels = evaluator.prediction_classes(source) if source is not None else None
        proba = source.get("y_proba") if source is not None else None
        if entry_partition != display_partition:
            y_true = source.get("y_true") if source is not None else None
            y_pred = source.get("y_pred") if source is not None else None
            was_aggregated = False
            if by_repetition and source is not None and y_pred is not None and np.size(y_pred):
                y_true, y_pred, proba, was_aggregated = self._apply_aggregation(
                    y_true, y_pred, _specimen_probabilities(source), self._grouping_metadata(source, by_repetition),
                    by_repetition, row.get("model_name", ""), repetition_method, repetition_exclude_outliers,
                    class_labels=labels, task_type=source.get("task_type"),
                )
        stored = scores_dict.get(display_partition, {}) if isinstance(scores_dict, dict) and not was_aggregated else {}
        missing = [metric for metric in display_metrics if metric not in stored]
        computed = {}
        if missing and y_true is not None and np.size(y_true) and y_pred is not None and np.size(y_pred):
            computed = evaluator.prediction_scores(
                y_true, y_pred, missing, probabilities=proba, class_labels=labels,
                multiclass=row.get("task_type") == "multiclass_classification", task_type=row.get("task_type"),
            )
        for metric in display_metrics:
            enriched[metric] = stored.get(metric, computed.get(metric))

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
        y_proba = _specimen_probabilities(row)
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
