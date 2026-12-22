"""Read-only Inspector result views owned by nirs4all, independent of transports.

The view algorithms were moved from Studio so the native product can request
scientific diagnostics through its bounded library host without an HTTP backend.
"""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Hashable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Literal, cast, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .inspector_json import sanitize_dict, sanitize_float
from .inspector_normalization import (
    _build_available_targets,
    _extract_model_params_from_expanded_config,
    _flatten_numeric_params,
    _is_classification_task,
    _load_pipeline_metadata_map,
    _matches_task_type_filter,
    _merge_variant_params,
    _normalize_chain_record,
    _normalize_chain_records,
    _parse_json_like,
    _split_preprocessing_steps,
)

# The requested path with its optional workspace and revision pin.
_workspace: ContextVar[tuple[str, str | None, int | None]] = ContextVar("inspector_workspace")

_Partition = Literal["train", "val", "test"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InspectorViewError(ValueError):
    def __init__(self, *, status_code: int, detail: str) -> None:
        self.status_code = status_code
        super().__init__(f"not_found: {detail}" if status_code == 404 else detail)


def _get_store() -> Any:
    """Open the single pinned reader of a view and check the caller's pin on it."""
    from nirs4all.workspace.store import WorkspaceStore

    path, workspace_id, revision = _workspace.get()
    try:
        store = WorkspaceStore.open_readonly(path)
    except FileNotFoundError as exc:
        raise InspectorViewError(status_code=404, detail="No results store found. Run a pipeline first.") from exc
    try:
        store.check_identity(workspace_id, revision)
    except RuntimeError:
        store.close()
        raise
    return store


_SCORE_REF_DESCRIPTORS: dict[str, tuple[str, str, str]] = {
    "cv_val_score": ("cross_validation", "validation", "fold_mean"),
    "cv_test_score": ("cross_validation", "test", "fold_mean"),
    "cv_train_score": ("cross_validation", "train", "fold_mean"),
    "final_test_score": ("final", "test", "final_model"),
    "final_train_score": ("final", "train", "final_model"),
}


class ScoreRef(_StrictModel):
    """Structured score identifier accepted alongside legacy score_column."""

    model_config = ConfigDict(extra="allow")
    key: str | None = None
    metric: str | None = None
    protocol: str | None = None
    partition: str | None = None
    aggregation: str | None = None
    legacyScoreColumn: str | None = None
    legacy_score_column: str | None = None


_SCORE_REF_PROTOCOL_ALIASES = {"cv": "cross_validation", "cross-validation": "cross_validation", "cross_validation": "cross_validation", "final": "final"}
_SCORE_REF_PARTITION_ALIASES = {"val": "validation", "valid": "validation", "validation": "validation", "test": "test", "train": "train"}
_SCORE_REF_AGGREGATION_ALIASES = {"mean": "fold_mean", "avg": "fold_mean", "fold_mean": "fold_mean", "final": "final_model", "final_model": "final_model"}


class InspectorDataResponse(_StrictModel):
    """Response for /inspector/data."""

    chains: list[dict[str, Any]]
    total: int
    available_metrics: list[str]
    available_models: list[str]
    available_datasets: list[str]
    available_runs: list[str]
    available_preprocessings: list[str]
    available_targets: list[dict[str, Any]] = Field(default_factory=list)
    generated_at: str


class ScatterRequest(_StrictModel):
    """Request body for /inspector/scatter."""

    chain_ids: list[str]
    partition: _Partition = "val"
    target_index: int = Field(default=0, ge=0)


class ScatterPoint(_StrictModel):
    """A single chain's scatter data."""

    chain_id: str
    model_class: str
    model_name: str | None = None
    preprocessings: str | None = None
    y_true: list[float]
    y_pred: list[float]
    sample_indices: list[int] | None = None
    fold_id: str | None = None
    score: float | None = None


class ScatterResponse(_StrictModel):
    """Response for /inspector/scatter."""

    points: list[ScatterPoint]
    partition: str
    total_samples: int
    reason: str | None = None


class HistogramBin(_StrictModel):
    """A single histogram bin."""

    bin_start: float
    bin_end: float
    count: int
    chain_ids: list[str]


class HistogramResponse(_StrictModel):
    """Response for /inspector/histogram."""

    bins: list[HistogramBin]
    score_column: str
    total_chains: int
    min_score: float | None = None
    max_score: float | None = None
    mean_score: float | None = None


class RankingsResponse(_StrictModel):
    """Response for /inspector/rankings."""

    rankings: list[dict[str, Any]]
    total: int
    score_column: str
    sort_ascending: bool | None


class HeatmapRequest(_StrictModel):
    """Request body for /inspector/heatmap."""

    run_id: list[str] | None = None
    dataset_name: list[str] | None = None
    x_variable: str = "model_class"
    y_variable: str = "preprocessings"
    score_column: str = "cv_val_score"
    aggregate: Literal["best", "mean", "median", "worst"] = "best"


class HeatmapCell(_StrictModel):
    """A single heatmap cell."""

    x_label: str
    y_label: str
    value: float | None = None
    count: int
    chain_ids: list[str]


class HeatmapResponse(_StrictModel):
    """Response for /inspector/heatmap."""

    cells: list[dict[str, Any]]
    x_labels: list[str]
    y_labels: list[str]
    x_variable: str
    y_variable: str
    score_column: str
    min_value: float | None = None
    max_value: float | None = None


class CandlestickRequest(_StrictModel):
    """Request body for /inspector/candlestick."""

    run_id: list[str] | None = None
    dataset_name: list[str] | None = None
    category_variable: str = "model_class"
    score_column: str = "cv_val_score"


class CandlestickCategory(_StrictModel):
    """Box-plot statistics for a single category."""

    label: str
    min: float
    q25: float
    median: float
    q75: float
    max: float
    mean: float
    count: int
    outlier_values: list[float]
    chain_ids: list[str]


class CandlestickResponse(_StrictModel):
    """Response for /inspector/candlestick."""

    categories: list[dict[str, Any]]
    category_variable: str
    score_column: str


def _normalize_score_ref_part(value: str | None, aliases: dict[str, str]) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    return aliases.get(normalized, normalized)


def _score_ref_descriptor(score_ref: ScoreRef | None) -> tuple[str, str, str] | None:
    if score_ref is None:
        return None
    protocol = _normalize_score_ref_part(score_ref.protocol, _SCORE_REF_PROTOCOL_ALIASES)
    partition = _normalize_score_ref_part(score_ref.partition, _SCORE_REF_PARTITION_ALIASES)
    aggregation = _normalize_score_ref_part(score_ref.aggregation, _SCORE_REF_AGGREGATION_ALIASES)
    if protocol is None or partition is None or aggregation is None:
        return None
    return (protocol, partition, aggregation)


def _score_ref_legacy_column(score_ref: ScoreRef | None) -> str | None:
    if score_ref is None:
        return None
    legacy = score_ref.legacyScoreColumn or score_ref.legacy_score_column
    if legacy in _SCORE_REF_DESCRIPTORS:
        return legacy
    return None


def _resolve_score_column_from_score_ref(score_column: str, score_ref: ScoreRef | None) -> str:
    """Resolve a structured score_ref to a legacy score column when possible."""
    if score_ref is None:
        return score_column
    descriptor = _score_ref_descriptor(score_ref)
    legacy_column = _score_ref_legacy_column(score_ref)
    if legacy_column is not None and (descriptor is None or _SCORE_REF_DESCRIPTORS[legacy_column] == descriptor):
        return legacy_column
    if descriptor is not None:
        for candidate, candidate_descriptor in _SCORE_REF_DESCRIPTORS.items():
            if candidate_descriptor == descriptor:
                return candidate
    return score_column


def _parse_score_ref_query_param(score_ref: str | None) -> ScoreRef | None:
    """Parse a JSON-encoded score_ref query parameter."""
    if score_ref is None or not score_ref.strip():
        return None
    try:
        return ScoreRef.model_validate_json(score_ref)
    except ValidationError as exc:
        raise InspectorViewError(status_code=422, detail="Invalid score_ref query parameter") from exc


def _has_resolved_score_ref(score_column: str, score_ref: ScoreRef | None) -> bool:
    if score_ref is None:
        return False
    descriptor = _score_ref_descriptor(score_ref)
    legacy_column = _score_ref_legacy_column(score_ref)
    if legacy_column is not None and (descriptor is None or _SCORE_REF_DESCRIPTORS[legacy_column] == descriptor):
        return True
    if descriptor is not None:
        return descriptor in _SCORE_REF_DESCRIPTORS.values()
    return False


def _prediction_partition_from_score_column(score_column: str) -> str:
    return {"cv_val_score": "val", "cv_test_score": "test", "cv_train_score": "train", "final_test_score": "test", "final_train_score": "train"}[score_column]


def _score_scope(score_column: str, score_ref: ScoreRef | None = None) -> str:
    """Return the one stored score a view displays, or refuse the request."""
    if score_ref is not None and not _has_resolved_score_ref(score_column, score_ref):
        raise InspectorViewError(status_code=422, detail="score_ref does not identify a stored score")
    column = _resolve_score_column_from_score_ref(score_column, score_ref)
    if column not in _SCORE_REF_DESCRIPTORS:
        raise InspectorViewError(status_code=422, detail=f"Unknown score column {column!r}. Expected one of: {', '.join(_SCORE_REF_DESCRIPTORS)}")
    return column


def _chain_records(store: Any, **filters: Any) -> list[dict[str, Any]]:
    """Normalize the native chain summaries selected by the store's own filters."""
    records = _normalize_chain_records(store, store.query_chain_summaries(**filters))
    for record in records:
        # A native chain joins the names of its fitted transforms with ">".
        steps = (part for step in record["preprocessing_steps"] for part in step.split(">"))
        record["preprocessing_steps"] = list(dict.fromkeys(part for part in steps if part))
    return records


def _selected_records(store: Any, chain_ids: list[str]) -> list[dict[str, Any]]:
    """Return each requested chain once, in request order. Refuse unknown IDs."""
    records = {record["chain_id"]: record for record in _chain_records(store, chain_id=list(chain_ids))}
    missing = [chain_id for chain_id in chain_ids if chain_id not in records]
    if missing:
        raise InspectorViewError(status_code=404, detail=f"Chain not found: {missing[0]}")
    return [records[chain_id] for chain_id in dict.fromkeys(chain_ids)]


def _require_comparable(records: list[dict[str, Any]], score_ref: ScoreRef | None = None) -> None:
    """Refuse to place scores of different metrics, tasks or target domains on one axis."""
    from nirs4all.pipeline.storage.target_domain_summary import validate_comparison

    metrics = {str(record["metric"]) for record in records}
    if score_ref is not None and score_ref.metric and any(metric.lower() != score_ref.metric.lower() for metric in metrics):
        raise InspectorViewError(status_code=422, detail=f"Stored scores use {', '.join(sorted(metrics))}, not {score_ref.metric}")
    if len(metrics) > 1 or len({record["task_type"] for record in records}) > 1:
        raise InspectorViewError(status_code=422, detail=f"Scores require one metric and task type, found {', '.join(sorted(metrics))}. Filter by run or dataset.")
    validate_comparison({
        record["chain_id"]: {"target_domain_context": record["target_domain_context"]}
        if record["target_domain_context"] is not None or record["cv_basis"] == "macro" else None
        for record in records
    })


def _scored_records(store: Any, score_column: str, run_id: list[str] | None, dataset_name: list[str] | None) -> list[dict[str, Any]]:
    """Read the filtered chains after checking that their displayed scores are comparable."""
    _score_scope(score_column)
    records = _chain_records(store, run_id=run_id or None, dataset_name=dataset_name or None)
    _require_comparable([record for record in records if record[score_column] is not None])
    return records


def _datasets(records: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Identify datasets by name and content, because different data can share a name."""
    return {(record["dataset_name"], record["dataset_hash"]) for record in records}


def _require_one_dataset(records: list[dict[str, Any]]) -> None:
    """Refuse to compare or pool results measured on different datasets."""
    datasets = _datasets(records)
    if len(datasets) > 1:
        found = ", ".join(f"{name} ({digest[:8]})" for name, digest in sorted(datasets))
        raise InspectorViewError(status_code=422, detail=f"This view requires one dataset, found {found}. Filter by run or dataset.")


def _require_validation_score(score_column: str) -> None:
    """Refuse to order results from better to worse on training or held-out test scores."""
    if score_column != "cv_val_score":
        raise InspectorViewError(status_code=422, detail="This comparison requires a validation score (cv_val_score)")


def _directional_records(store: Any, score_column: str, run_id: list[str] | None, dataset_name: list[str] | None) -> list[dict[str, Any]]:
    """Read chains whose validation scores on one dataset support a better or worse statement."""
    _require_validation_score(score_column)
    records = _scored_records(store, score_column, run_id, dataset_name)
    _require_one_dataset([record for record in records if record[score_column] is not None])
    return records


def _partition_block(store: Any, record: dict[str, Any], partition: str) -> dict[str, Any] | None:
    """Return the one stored block that covers a partition without pooling estimators.

    Validation uses the native out-of-fold block. Train and test use the refitted
    model. Fold estimators and their ensembles never stand in for a missing REFIT.
    """
    rows = store.get_chain_predictions(record["chain_id"], partition=partition).to_dicts()
    if partition == "val":
        if record["cv_basis"] == "macro":
            from nirs4all.pipeline.storage.target_domain_summary import TargetDomainComparisonError

            raise TargetDomainComparisonError("Cannot aggregate prediction arrays across fitted target domains")
        folds = [row for row in rows if _is_fold_prediction(row, "cv_val_score")]
        selected = [row for row in rows if row["fold_id"] == "avg"] or (folds if len(folds) == 1 else [])
    else:
        selected = [row for row in rows if row["fold_id"] == "final"]
    if not selected:
        return None
    (row,) = selected
    return _array_block(store, row["prediction_id"])


def _array_block(store: Any, prediction_id: str) -> dict[str, Any] | None:
    """Load one stored measurement, or None when it only retains scores."""
    block = cast(dict[str, Any] | None, store.get_prediction(prediction_id, load_arrays=True))
    return block if block is not None and block["y_true"] is not None and block["y_pred"] is not None else None


def _target_names(block: dict[str, Any]) -> list[str]:
    return cast(list[str], block["result_metadata"]["dagml_projection"]["target_names"])


def _target_pairs(block: dict[str, Any], target_index: int = 0) -> tuple[Any, Any, Any]:
    """Return finite truth, prediction and row positions for one recorded target."""
    import numpy as np

    names = _target_names(block)
    if target_index >= len(names):
        raise InspectorViewError(status_code=422, detail=f"Target index {target_index} is not recorded for chain {block['chain_id']}. Recorded targets: {', '.join(names)}")
    y_true, y_pred = (np.asarray(block[name]).reshape(len(block[name]), -1)[:, target_index] for name in ("y_true", "y_pred"))
    rows = np.flatnonzero(np.isfinite(y_true) & np.isfinite(y_pred))
    return y_true[rows], y_pred[rows], rows


def get_inspector_data(
    run_id: list[str] | None = None, dataset_name: list[str] | None = None, model_class: list[str] | None = None, preprocessings: list[str] | None = None, task_type: str | None = None, metric: str | None = None
):
    """Load chain summaries and metadata for the Inspector.

    Returns all matching chains plus lists of unique values for
    populating filter bar dropdowns (metrics, models, datasets, runs, preprocessings).
    Supports multi-value filters via repeated query params.
    """
    store = _get_store()
    try:
        _run_id = run_id if run_id and len(run_id) > 1 else run_id[0] if run_id else None
        _dataset_name = dataset_name if dataset_name and len(dataset_name) > 1 else dataset_name[0] if dataset_name else None
        _model_class = model_class if model_class and len(model_class) > 1 else model_class[0] if model_class else None
        facet_records = _chain_records(store)
        facet_by_id = {r.get("chain_id"): r for r in facet_records}
        filtered_df = store.query_chain_summaries(run_id=_run_id, dataset_name=_dataset_name, model_class=_model_class, metric=metric)
        filtered_ids = [str(row.get("chain_id") or "") for row in filtered_df.iter_rows(named=True)]
        records = [facet_by_id[cid] for cid in filtered_ids if cid in facet_by_id]
        if task_type:
            records = [record for record in records if _matches_task_type_filter(record.get("task_type"), task_type)]
        if preprocessings:
            filtered = []
            for r in records:
                preps = r.get("preprocessings") or ""
                steps = {str(step) for step in r.get("preprocessing_steps") or []}
                if any(p in preps or p in steps for p in preprocessings):
                    filtered.append(r)
            records = filtered
        metrics_set = sorted({cast(str, r["metric"]) for r in facet_records if r.get("metric")})
        models = sorted({cast(str, r["model_class"]) for r in facet_records if r.get("model_class")})
        datasets = sorted({cast(str, r["dataset_name"]) for r in facet_records if r.get("dataset_name")})
        runs = sorted({cast(str, r["run_id"]) for r in facet_records if r.get("run_id")})
        prep_steps: set[str] = set()
        for r in facet_records:
            for step in r.get("preprocessing_steps") or []:
                prep_steps.add(str(step))
        return InspectorDataResponse(
            chains=records,
            total=len(records),
            available_metrics=metrics_set,
            available_models=models,
            available_datasets=datasets,
            available_runs=runs,
            available_preprocessings=sorted(prep_steps),
            available_targets=_build_available_targets(records),
            generated_at=datetime.now(UTC).isoformat(),
        )
    finally:
        store.close()


def get_scatter_data(request: ScatterRequest):
    """Get y_true/y_pred arrays for scatter visualization.

    Each chain contributes one stored block: its out-of-fold predictions for
    validation, or its refitted model for train and test. The score is the one
    recorded for exactly that block and target. ``fold_id`` names the block.
    """
    store = _get_store()
    try:
        points: list[ScatterPoint] = []
        missing: list[str] = []
        for record in _selected_records(store, request.chain_ids):
            block = _partition_block(store, record, request.partition)
            if block is None:
                missing.append(record["chain_id"])
                continue
            y_true, y_pred, rows = _target_pairs(block, request.target_index)
            names = _target_names(block)
            if len(names) == 1:
                score = block[f"{request.partition}_score"]
            else:
                # The block score covers all targets, so only a per-target one applies.
                score = block["scores"].get(request.partition, {}).get(f"{block['metric']}:{names[request.target_index]}")
            points.append(
                ScatterPoint(
                    chain_id=record["chain_id"],
                    model_class=record["model_class"] or "",
                    model_name=record["model_name"],
                    preprocessings=record["preprocessings"],
                    y_true=y_true.tolist(),
                    y_pred=y_pred.tolist(),
                    sample_indices=block["sample_indices"][rows].tolist(),
                    fold_id=block["fold_id"],
                    score=sanitize_float(score),
                )
            )
        return ScatterResponse(
            points=points, partition=request.partition, total_samples=sum(len(point.y_true) for point in points),
            reason=f"No complete {request.partition} prediction block is stored for: {', '.join(missing)}" if missing else None,
        )
    finally:
        store.close()


def get_histogram_data(run_id: list[str] | None = None, dataset_name: list[str] | None = None, score_column: str = "cv_val_score", n_bins: int = 20):
    """Score distribution histogram.

    Computes histogram bins from chain summary scores and includes
    chain_ids per bin for click-to-select functionality.
    """
    import numpy as np

    store = _get_store()
    try:
        records = _scored_records(store, score_column, run_id, dataset_name)
        scores: list[float] = []
        chain_ids_for_scores: list[str] = []
        for r in records:
            val = r.get(score_column)
            if val is not None and isinstance(val, (int, float)):
                scores.append(float(val))
                chain_ids_for_scores.append(r["chain_id"])
        if not scores:
            return HistogramResponse(bins=[], score_column=score_column, total_chains=0)
        scores_arr = np.array(scores)
        counts, bin_edges = np.histogram(scores_arr, bins=n_bins)
        bins: list[HistogramBin] = []
        for i in range(len(counts)):
            bin_start = float(bin_edges[i])
            bin_end = float(bin_edges[i + 1])
            bin_chain_ids = [cid for cid, s in zip(chain_ids_for_scores, scores, strict=False) if bin_start <= s < bin_end or (i == len(counts) - 1 and s == bin_end)]
            bins.append(HistogramBin(bin_start=round(bin_start, 6), bin_end=round(bin_end, 6), count=int(counts[i]), chain_ids=bin_chain_ids))
        return HistogramResponse(
            bins=bins, score_column=score_column, total_chains=len(scores), min_score=round(float(scores_arr.min()), 6), max_score=round(float(scores_arr.max()), 6), mean_score=round(float(scores_arr.mean()), 6)
        )
    finally:
        store.close()


def get_rankings_data(run_id: list[str] | None = None, dataset_name: list[str] | None = None, score_column: str = "cv_val_score", sort_ascending: bool | None = None, limit: int = 50, offset: int = 0):
    """Ranked chain summaries.

    DAG-ML ranks the comparable chains on their stored validation score. It
    also owns the metric objective used when no direction is requested. Chains
    without validation evidence are not ranked and do not count in ``total``.
    """
    from nirs4all.core.metrics import ranking_ascending

    store = _get_store()
    try:
        filters = {"run_id": run_id or None, "dataset_name": dataset_name or None}
        ranked = store.query_top_chains(n=store.count_chain_summaries(**filters), score_column=score_column, ascending=sort_ascending, **filters)
        total = ranked.height
        if sort_ascending is None and total:
            sort_ascending = ranking_ascending(ranked["metric"][0])
        records = _normalize_chain_records(store, ranked.slice(offset, limit))
        rankings: list[dict] = []
        for i, r in enumerate(records):
            rankings.append(
                {
                    "rank": offset + i + 1,
                    "chain_id": r.get("chain_id", ""),
                    "model_class": r.get("model_class", ""),
                    "model_name": r.get("model_name"),
                    "preprocessings": r.get("preprocessings"),
                    "metric": r["metric"],
                    "cv_basis": r["cv_basis"],
                    "cv_val_score": r.get("cv_val_score"),
                    "selection_val_score": r["selection_val_score"],
                    "selection_basis": r["selection_basis"],
                    "cv_test_score": r.get("cv_test_score"),
                    "cv_train_score": r.get("cv_train_score"),
                    "final_test_score": r.get("final_test_score"),
                    "final_train_score": r.get("final_train_score"),
                    "cv_fold_count": r.get("cv_fold_count", 0),
                    "dataset_name": r.get("dataset_name"),
                    "best_params": r.get("best_params"),
                }
            )
        return RankingsResponse(rankings=rankings, total=total, score_column=score_column, sort_ascending=sort_ascending)
    finally:
        store.close()


def get_heatmap_data(request: HeatmapRequest):
    """Performance heatmap: aggregated score at intersection of two variables.

    Groups chains by (x_variable, y_variable) and aggregates score_column
    using the requested aggregation method (best/mean/median/worst). Best and
    worst follow the native validation ranking of each cell, which refuses test
    scores and cells that span several datasets. Their cells leave out
    checkpoints, which are measured but are never candidates.
    """
    import numpy as np

    ranking = request.aggregate in ("best", "worst")
    if ranking:
        _require_validation_score(request.score_column)
    store = _get_store()
    try:
        records = _scored_records(store, request.score_column, request.run_id, request.dataset_name)
        if ranking:
            records = [r for r in records if r["output_role"] != "checkpoint"]
        grid: dict[tuple[str, str], list[dict]] = {}
        for r in records:
            x_val = str(r.get(request.x_variable) or "(empty)")
            y_val = str(r.get(request.y_variable) or "(empty)")
            grid.setdefault((x_val, y_val), []).append(r)
        cells: list[dict] = []
        all_values: list[float] = []
        x_labels_set: set[str] = set()
        y_labels_set: set[str] = set()
        for (x_label, y_label), chains_in_cell in grid.items():
            x_labels_set.add(x_label)
            y_labels_set.add(y_label)
            scored = [c for c in chains_in_cell if c.get(request.score_column) is not None]
            scores = [float(c[request.score_column]) for c in scored]
            chain_ids = [c["chain_id"] for c in chains_in_cell]
            if scores:
                if ranking:
                    ranked = store.query_top_chains(n=len(scored), chain_id=[c["chain_id"] for c in scored])
                    value = float(ranked["cv_val_score"][0 if request.aggregate == "best" else -1])
                elif request.aggregate == "median":
                    value = float(np.median(scores))
                else:
                    value = float(np.mean(scores))
                all_values.append(value)
            else:
                value = None
            cells.append(HeatmapCell(x_label=x_label, y_label=y_label, value=round(value, 6) if value is not None else None, count=len(chains_in_cell), chain_ids=chain_ids).model_dump())
        return HeatmapResponse(
            cells=cells,
            x_labels=sorted(x_labels_set),
            y_labels=sorted(y_labels_set),
            x_variable=request.x_variable,
            y_variable=request.y_variable,
            score_column=request.score_column,
            min_value=round(min(all_values), 6) if all_values else None,
            max_value=round(max(all_values), 6) if all_values else None,
        )
    finally:
        store.close()


def get_candlestick_data(request: CandlestickRequest):
    """Box-plot statistics per category.

    Groups chains by category_variable and computes min, Q25, median,
    Q75, max, mean, and IQR-based outliers for the chosen score column.
    Categories follow the median only for validation scores of one dataset.
    Any other selection is descriptive and stays in label order.
    """
    import numpy as np

    store = _get_store()
    try:
        records = _scored_records(store, request.score_column, request.run_id, request.dataset_name)
        buckets: dict[str, list[dict]] = {}
        for r in records:
            label = str(r.get(request.category_variable) or "(empty)")
            buckets.setdefault(label, []).append(r)
        categories: list[dict] = []
        for label, chains_in_cat in buckets.items():
            scores = [float(c[request.score_column]) for c in chains_in_cat if c.get(request.score_column) is not None]
            chain_ids = [c["chain_id"] for c in chains_in_cat]
            if not scores:
                continue
            arr = np.array(scores)
            q25 = float(np.percentile(arr, 25))
            q75 = float(np.percentile(arr, 75))
            iqr = q75 - q25
            lower_fence = q25 - 1.5 * iqr
            upper_fence = q75 + 1.5 * iqr
            outlier_values = [float(s) for s in scores if s < lower_fence or s > upper_fence]
            categories.append(
                CandlestickCategory(
                    label=label,
                    min=round(float(arr.min()), 6),
                    q25=round(q25, 6),
                    median=round(float(np.median(arr)), 6),
                    q75=round(q75, 6),
                    max=round(float(arr.max()), 6),
                    mean=round(float(arr.mean()), 6),
                    count=len(scores),
                    outlier_values=[round(v, 6) for v in outlier_values],
                    chain_ids=chain_ids,
                ).model_dump()
            )
        if request.score_column == "cv_val_score" and len(_datasets(records)) <= 1:
            categories.sort(key=lambda c: c.get("median", 0), reverse=True)
        else:
            categories.sort(key=lambda c: c["label"])
        return CandlestickResponse(categories=categories, category_variable=request.category_variable, score_column=request.score_column)
    finally:
        store.close()


class BranchComparisonRequest(_StrictModel):
    """Request body for /inspector/branch-comparison."""

    run_id: list[str] | None = None
    dataset_name: list[str] | None = None
    score_column: str = "cv_val_score"


class BranchComparisonEntry(_StrictModel):
    """A single branch comparison entry."""

    branch_path: str
    label: str
    mean: float
    std: float
    min: float
    max: float
    ci_lower: float
    ci_upper: float
    count: int
    chain_ids: list[str]


class BranchComparisonResponse(_StrictModel):
    """Response for /inspector/branch-comparison."""

    branches: list[dict[str, Any]]
    score_column: str
    total_chains: int


class TopologyNode(_StrictModel):
    """A single node in the pipeline topology DAG."""

    id: str
    label: str
    type: str
    depth: int
    branch_path: list[int]
    metrics: dict[str, Any] | None = None
    children: list[dict[str, Any]] | None = None
    chain_ids: list[str] | None = None


class BranchTopologyResponse(_StrictModel):
    """Response for /inspector/branch-topology."""

    nodes: list[dict[str, Any]]
    pipeline_id: str
    pipeline_name: str
    has_stacking: bool
    has_branches: bool
    max_depth: int


class FoldScoreEntry(_StrictModel):
    """A single fold score entry."""

    chain_id: str
    model_class: str
    preprocessings: str | None = None
    fold_id: str
    fold_index: int
    score: float


class FoldStabilityRequest(_StrictModel):
    """Request body for /inspector/fold-stability."""

    chain_ids: list[str]
    score_column: str = "cv_val_score"
    score_ref: ScoreRef | None = None
    partition: _Partition = "val"


class FoldStabilityResponse(_StrictModel):
    """Response for /inspector/fold-stability."""

    entries: list[dict[str, Any]]
    fold_ids: list[str]
    score_column: str
    total_chains: int


def _stringify_branch_path(branch_path: Any) -> str:
    """Convert a branch_path to a human-readable string for grouping."""
    if branch_path is None:
        return "(no branch)"
    if isinstance(branch_path, (list, tuple)):
        if len(branch_path) == 0:
            return "(no branch)"
        return " > ".join(str(p) for p in branch_path)
    return str(branch_path)


def get_branch_comparison(request: BranchComparisonRequest):
    """Branch comparison: mean score with CI per branch.

    Groups chains by branch_path and computes descriptive statistics
    including 95% confidence intervals for each branch. The best branch comes
    first, so only validation scores of one dataset are accepted.
    """
    import numpy as np

    from nirs4all.core.metrics import ranking_ascending

    store = _get_store()
    try:
        records = _directional_records(store, request.score_column, request.run_id, request.dataset_name)
        buckets: dict[str, list[dict]] = {}
        for r in records:
            key = _stringify_branch_path(r.get("branch_path"))
            buckets.setdefault(key, []).append(r)
        branches: list[dict] = []
        total_chains = 0
        for branch_label, chains_in_branch in buckets.items():
            scores = [float(c[request.score_column]) for c in chains_in_branch if c.get(request.score_column) is not None]
            chain_ids = [c["chain_id"] for c in chains_in_branch]
            if not scores:
                continue
            arr = np.array(scores)
            count = len(scores)
            mean_val = float(arr.mean())
            std_val = float(arr.std(ddof=1)) if count > 1 else 0.0
            ci_half = 1.96 * std_val / math.sqrt(count) if count > 1 else 0.0
            total_chains += count
            branches.append(
                BranchComparisonEntry(
                    branch_path=branch_label,
                    label=branch_label,
                    mean=round(mean_val, 6),
                    std=round(std_val, 6),
                    min=round(float(arr.min()), 6),
                    max=round(float(arr.max()), 6),
                    ci_lower=round(mean_val - ci_half, 6),
                    ci_upper=round(mean_val + ci_half, 6),
                    count=count,
                    chain_ids=chain_ids,
                ).model_dump()
            )
        if branches:
            metric = next(r["metric"] for r in records if r[request.score_column] is not None)
            branches.sort(key=lambda b: b.get("mean", 0), reverse=not ranking_ascending(metric))
        return BranchComparisonResponse(branches=branches, score_column=request.score_column, total_chains=total_chains)
    finally:
        store.close()


def get_branch_topology(pipeline_id: str, score_column: str = "cv_val_score", score_ref: str | None = None):
    """Measured outputs of one resolved DAG variant with their stored scores.

    Nodes are the outputs recorded for the pipeline's native run and variant.
    The authored recipe is not parsed: resolving its components would import and
    construct them.
    """
    from nirs4all.pipeline.dagml.native_results import _STACKING_PRODUCER_NODE

    parsed_score_ref = _parse_score_ref_query_param(score_ref)
    effective_score_column = _score_scope(score_column, parsed_score_ref)
    store = _get_store()
    try:
        pipeline = store.get_pipeline(pipeline_id)
        if not pipeline:
            raise InspectorViewError(status_code=404, detail=f"Pipeline {pipeline_id} not found")
        (own,) = _chain_records(store, pipeline_id=pipeline_id)
        outputs = [r for r in _chain_records(store, run_id=own["native_run_id"]) if r["variant_id"] == own["variant_id"]]
        _require_comparable(outputs, parsed_score_ref)
        nodes = [
            TopologyNode(
                id=r["chain_id"],
                label=r["model_class"] or r["model_name"],
                type="model",
                depth=len(r["branch_path"] or []),
                branch_path=r["branch_path"] or [],
                metrics={"mean_score": r[effective_score_column], "chain_count": 1, "metric": r["metric"]},
                chain_ids=[r["chain_id"]],
            ).model_dump()
            for r in outputs
        ]
        stages = [re.fullmatch(rf"{re.escape(_STACKING_PRODUCER_NODE)}(?:\.level(\d+))?", r["producer_node"]) for r in outputs]
        max_depth = max((int(stage[1] or 1) for stage in stages if stage), default=0)
        return BranchTopologyResponse(
            nodes=nodes, pipeline_id=pipeline_id, pipeline_name=pipeline.get("name") or pipeline_id, has_stacking=max_depth > 0,
            has_branches=len(outputs) > 1 or any(r["branch_path"] for r in outputs), max_depth=max_depth,
        )
    finally:
        store.close()


def _is_fold_prediction(row: dict[str, Any], score_column: str) -> bool:
    """Keep aggregate rows out of fold diagnostics and honor CV/final protocols."""
    fold = str(row.get("fold_id") or "")
    # Native CV rows store an empty refit context.
    final = bool(row.get("refit_context")) or fold == "final"
    if score_column.startswith("final_"):
        return final and not fold.endswith("_agg")
    return not final and fold not in {"avg", "w_avg", "macro"} and not fold.endswith("_agg")


def get_fold_stability(request: FoldStabilityRequest):
    """Per-fold score stability for selected chains.

    Each entry is the stored score of one fold estimator (or of the REFIT for a
    final score). The partition alone selects a cross-validation score. An
    explicit score column must name that same partition.
    """
    if request.score_ref is None and "score_column" not in request.model_fields_set:
        effective_score_column = f"cv_{request.partition}_score"
    else:
        effective_score_column = _score_scope(request.score_column, request.score_ref)
    effective_partition = _prediction_partition_from_score_column(effective_score_column)
    if request.score_ref is None and "partition" in request.model_fields_set and request.partition != effective_partition:
        raise InspectorViewError(status_code=422, detail=f"{effective_score_column} does not measure the {request.partition} partition")
    store = _get_store()
    try:
        entries: list[dict] = []
        all_fold_ids: set[str] = set()
        records = _selected_records(store, request.chain_ids)
        _require_comparable(records, request.score_ref)
        for record in records:
            rows = store.get_chain_predictions(record["chain_id"], partition=effective_partition).to_dicts()
            folds = [row for row in rows if _is_fold_prediction(row, effective_score_column)]
            for fold_idx, row in enumerate(folds):
                score = sanitize_float(row[f"{effective_partition}_score"])
                if score is None:
                    continue
                all_fold_ids.add(row["fold_id"])
                entries.append(
                    FoldScoreEntry(
                        chain_id=record["chain_id"], model_class=record["model_class"] or "", preprocessings=record["preprocessings"], fold_id=row["fold_id"], fold_index=fold_idx, score=score,
                    ).model_dump()
                )
        entries.sort(key=lambda e: (e.get("chain_id", ""), e.get("fold_index", 0)))
        return FoldStabilityResponse(entries=entries, fold_ids=sorted(all_fold_ids), score_column=effective_score_column, total_chains=len({e.get("chain_id") for e in entries}))
    finally:
        store.close()


class ConfusionMatrixRequest(_StrictModel):
    """Request body for /inspector/confusion."""

    chain_ids: list[str]
    partition: _Partition = "val"
    normalize: str = "none"
    target_index: int = Field(default=0, ge=0)


class ConfusionMatrixCell(_StrictModel):
    """A single cell in the confusion matrix."""

    true_label: str
    pred_label: str
    count: int
    normalized: float | None = None


class ConfusionMatrixResponse(_StrictModel):
    """Response for /inspector/confusion."""

    cells: list[dict[str, Any]]
    labels: list[str]
    total_samples: int
    partition: str
    normalize: str
    reason: str | None = None


def _confusion_labels(block: dict[str, Any], truth: Any, predicted: Any) -> tuple[str | None, list[str], list[str]]:
    """Resolve the fitted class IDs and any measured Test-only truth names."""
    axis = block["result_metadata"]["dagml_projection"].get("classification_axis")
    if axis is None:
        return None, [str(value) for value in truth], [str(value) for value in predicted]
    names = axis["label_names"]
    fitted = dict(zip(axis["class_labels"], names, strict=True))
    observed = fitted
    if axis["schema_version"] == 2 and block["native_partition"] == "test":
        observed = {**fitted, **dict(enumerate(axis["held_out_label_names"], start=len(names)))}
    try:
        return axis["label_type"], [observed[value] for value in truth], [fitted[value] for value in predicted]
    except KeyError as exc:
        raise InspectorViewError(status_code=422, detail="A class ID is outside the recorded classification axis") from exc


def get_confusion_matrix(request: ConfusionMatrixRequest):
    """Confusion matrix for classification chains.

    Counts each sample once per selected chain, from its out-of-fold
    predictions for validation or its refitted model for train and test.
    Normalization is optional (by row=recall, column=precision, or all).
    """
    store = _get_store()
    try:
        records = _selected_records(store, request.chain_ids)
        if not records:
            return ConfusionMatrixResponse(cells=[], labels=[], total_samples=0, partition=request.partition, normalize=request.normalize)
        eligible = [record for record in records if _is_classification_task(record["task_type"])]
        if not eligible:
            return ConfusionMatrixResponse(cells=[], labels=[], total_samples=0, partition=request.partition, normalize=request.normalize, reason="Confusion matrix is only available for classification chains.")
        # Equal labels of different datasets do not name the same class.
        _require_one_dataset(eligible)
        y_true_labels: list[str] = []
        y_pred_labels: list[str] = []
        comparison: tuple[str, str | None] | None = None
        missing: list[str] = []
        for record in eligible:
            block = _partition_block(store, record, request.partition)
            if block is None:
                missing.append(record["chain_id"])
                continue
            y_true, y_pred, _ = _target_pairs(block, request.target_index)
            if not len(y_true):
                continue
            label_type, observed, predicted = _confusion_labels(block, y_true.tolist(), y_pred.tolist())
            identity = _target_names(block)[request.target_index], label_type
            if comparison is not None and comparison != identity:
                raise InspectorViewError(status_code=422, detail="Confusion matrix requires one target and compatible class label identities")
            comparison = identity
            y_true_labels.extend(observed)
            y_pred_labels.extend(predicted)
        if not y_true_labels:
            return ConfusionMatrixResponse(
                cells=[], labels=[], total_samples=0, partition=request.partition, normalize=request.normalize, reason="Selected classification chains do not have prediction arrays for this partition."
            )
        labels = sorted(set(y_true_labels) | set(y_pred_labels))
        if len(labels) > 24:
            return ConfusionMatrixResponse(
                cells=[], labels=[], total_samples=0, partition=request.partition, normalize=request.normalize, reason=f"Too many class labels ({len(labels)}) to render a meaningful confusion matrix."
            )
        counts: dict[tuple[str, str], int] = {}
        for yt, yp in zip(y_true_labels, y_pred_labels, strict=False):
            counts[yt, yp] = counts.get((yt, yp), 0) + 1
        total_samples = len(y_true_labels)
        row_sums: dict[str, int] = {}
        col_sums: dict[str, int] = {}
        for tl in labels:
            row_sums[tl] = sum(counts.get((tl, pl), 0) for pl in labels)
            col_sums[tl] = sum(counts.get((tl2, tl), 0) for tl2 in labels)
        cells: list[dict] = []
        for tl in labels:
            for pl in labels:
                count = counts.get((tl, pl), 0)
                normalized: float | None = None
                if request.normalize == "row" and row_sums[tl] > 0:
                    normalized = round(count / row_sums[tl], 4)
                elif request.normalize == "column" and col_sums[pl] > 0:
                    normalized = round(count / col_sums[pl], 4)
                elif request.normalize == "all" and total_samples > 0:
                    normalized = round(count / total_samples, 4)
                cells.append(ConfusionMatrixCell(true_label=tl, pred_label=pl, count=count, normalized=normalized).model_dump())
        return ConfusionMatrixResponse(
            cells=cells, labels=labels, total_samples=total_samples, partition=request.partition, normalize=request.normalize,
            reason=f"No complete {request.partition} prediction block is stored for: {', '.join(missing)}" if missing else None,
        )
    finally:
        store.close()


class PreprocessingImpactRequest(_StrictModel):
    """Request body for /inspector/preprocessing-impact."""

    run_id: list[str] | None = None
    dataset_name: list[str] | None = None
    score_column: str = "cv_val_score"


class PreprocessingImpactEntry(_StrictModel):
    """One preprocessing step's impact on score."""

    step_name: str
    impact: float | None = None
    mean_with: float | None = None
    mean_without: float | None = None
    count_with: int = 0
    count_without: int = 0


class PreprocessingImpactResponse(_StrictModel):
    """Response for /inspector/preprocessing-impact."""

    entries: list[dict[str, Any]]
    score_column: str
    total_chains: int


class HyperparameterRequest(_StrictModel):
    """Request body for /inspector/hyperparameter."""

    run_id: list[str] | None = None
    dataset_name: list[str] | None = None
    param_name: str
    score_column: str = "cv_val_score"


class HyperparameterPoint(_StrictModel):
    """One chain's hyperparameter value + score."""

    chain_id: str
    param_value: float
    score: float
    model_class: str


class HyperparameterResponse(_StrictModel):
    """Response for /inspector/hyperparameter."""

    points: list[dict[str, Any]]
    param_name: str
    score_column: str
    available_params: list[str]
    reason: str | None = None


class BiasVarianceRequest(_StrictModel):
    """Request body for /inspector/bias-variance."""

    chain_ids: list[str]
    score_column: str = "cv_val_score"
    score_ref: ScoreRef | None = None
    group_by: str = "model_class"


class BiasVarianceEntry(_StrictModel):
    """One group's bias-variance decomposition."""

    group_label: str
    bias_squared: float | None = None
    variance: float | None = None
    total_error: float | None = None
    n_chains: int = 0
    n_folds: int = 0
    n_samples: int = 0
    chain_ids: list[str] = []


class BiasVarianceResponse(_StrictModel):
    """Response for /inspector/bias-variance."""

    entries: list[dict[str, Any]]
    score_column: str
    group_by: str
    reason: str | None = None


def get_preprocessing_impact(request: PreprocessingImpactRequest):
    """Analyse the impact of each preprocessing step on the score.

    For each unique preprocessing step found across chains, computes
    the mean score of chains with vs without that step, and the impact
    (difference). Sign is flipped for lower-is-better metrics. A chain
    recorded without a fitted estimator has no known preprocessing and is
    left out of both groups. An improvement is a directional statement, so
    only validation scores of one dataset are accepted.
    """
    import numpy as np

    from nirs4all.core.metrics import ranking_ascending

    store = _get_store()
    try:
        records = [r for r in _directional_records(store, request.score_column, request.run_id, request.dataset_name) if r["model_class"]]
        if not records:
            return PreprocessingImpactResponse(entries=[], score_column=request.score_column, total_chains=0)
        step_chains: dict[str, list[int]] = {}
        for i, r in enumerate(records):
            for step in r.get("preprocessing_steps") or []:
                step_chains.setdefault(str(step), []).append(i)
        entries: list[dict] = []
        all_indices = set(range(len(records)))
        for step_name, indices_with in step_chains.items():
            with_set = set(indices_with)
            without_set = all_indices - with_set
            scores_with = [float(records[i][request.score_column]) for i in with_set if records[i].get(request.score_column) is not None]
            scores_without = [float(records[i][request.score_column]) for i in without_set if records[i].get(request.score_column) is not None]
            if not scores_with or not scores_without:
                continue
            mean_w = float(np.mean(scores_with))
            mean_wo = float(np.mean(scores_without))
            impact = mean_w - mean_wo
            if ranking_ascending(next(records[i]["metric"] for i in with_set if records[i][request.score_column] is not None)):
                impact = -impact
            entries.append(
                PreprocessingImpactEntry(
                    step_name=step_name,
                    impact=sanitize_float(round(impact, 6)),
                    mean_with=sanitize_float(round(mean_w, 6)),
                    mean_without=sanitize_float(round(mean_wo, 6)),
                    count_with=len(scores_with),
                    count_without=len(scores_without),
                ).model_dump()
            )
        entries.sort(key=lambda e: abs(e.get("impact") or 0), reverse=True)
        return PreprocessingImpactResponse(entries=entries, score_column=request.score_column, total_chains=len(records))
    finally:
        store.close()


def get_hyperparameter_data(request: HyperparameterRequest):
    """Get hyperparameter value vs score scatter data.

    Extracts numeric values of the requested param_name from each chain's
    variant params, paired with the chain's score.
    """
    store = _get_store()
    try:
        records = _scored_records(store, request.score_column, request.run_id, request.dataset_name)
        if not records:
            return HyperparameterResponse(points=[], param_name=request.param_name, score_column=request.score_column, available_params=[], reason="No chains match the current filters.")
        param_counts: dict[str, int] = {}
        param_values: dict[str, set[float]] = {}
        for r in records:
            params = _flatten_numeric_params(r.get("variant_params") or r.get("best_params"))
            for key, value in params.items():
                param_counts[key] = param_counts.get(key, 0) + 1
                param_values.setdefault(key, set()).add(value)
        available_params = sorted((key for key, count in param_counts.items() if count >= 2 and len(param_values.get(key, set())) >= 2))
        if request.param_name not in available_params:
            reason = (
                "No numeric model parameters with enough variation are available for the current filter set." if not available_params else f"Parameter '{request.param_name}' is not available for the current filter set."
            )
            return HyperparameterResponse(points=[], param_name=request.param_name, score_column=request.score_column, available_params=available_params, reason=reason)
        points: list[dict] = []
        for r in records:
            params = _flatten_numeric_params(r.get("variant_params") or r.get("best_params"))
            val = params.get(request.param_name)
            score = r.get(request.score_column)
            if val is not None and score is not None:
                points.append(HyperparameterPoint(chain_id=r["chain_id"], param_value=val, score=float(score), model_class=r.get("model_class", "Unknown")).model_dump())
        return HyperparameterResponse(
            points=points, param_name=request.param_name, score_column=request.score_column, available_params=available_params, reason=None if points else f"No chains expose '{request.param_name}' with a valid score."
        )
    finally:
        store.close()


def get_bias_variance(request: BiasVarianceRequest):
    """Bias-variance decomposition grouped by a chain field.

    For each group, collects fold-level predictions across chains.
    Per sample appearing in 2+ folds:
      biasÂ² = (mean_pred - y_true)Â²
      variance = Var(y_pred across folds)
    Aggregated per group: mean_biasÂ², mean_variance, total_error.
    A group must come from one dataset. Groups follow the total error only for
    validation scores of one dataset, and label order otherwise.
    """
    from nirs4all.pipeline.analysis.model_diagnostics import bias_variance_decomposition

    effective_score_column = _score_scope(request.score_column, request.score_ref)
    effective_partition = _prediction_partition_from_score_column(effective_score_column)
    store = _get_store()
    try:
        records = _selected_records(store, request.chain_ids)
        if not records:
            return BiasVarianceResponse(entries=[], score_column=effective_score_column, group_by=request.group_by, reason="Select at least one chain to compare bias and variance.")
        if any(_is_classification_task(record["task_type"]) for record in records):
            return BiasVarianceResponse(entries=[], score_column=effective_score_column, group_by=request.group_by, reason="Bias-variance decomposition is only available for regression chains.")
        groups: dict[str, list[dict[str, Any]]] = {}
        for record in records:
            groups.setdefault(str(record.get(request.group_by) or "Unknown"), []).append(record)
        entries: list[dict] = []
        for label, group in groups.items():
            _require_one_dataset(group)
            chain_ids = [record["chain_id"] for record in group]
            sample_preds: dict[Hashable, list[tuple[float, float]]] = {}
            total_folds = 0
            for record in group:
                rows = store.get_chain_predictions(record["chain_id"], partition=effective_partition).to_dicts()
                for row in rows:
                    if not _is_fold_prediction(row, effective_score_column):
                        continue
                    block = _array_block(store, row["prediction_id"])
                    if block is None:
                        continue
                    if len(_target_names(block)) != 1:
                        raise InspectorViewError(status_code=422, detail="Bias-variance decomposition requires a single target")
                    total_folds += 1
                    y_true, y_pred, positions = _target_pairs(block)
                    sample_ids = block["sample_metadata"]["physical_sample_id"]
                    for position, yt, yp in zip(positions, y_true.tolist(), y_pred.tolist(), strict=True):
                        # The dataset hash covers features only, so the truth is part of the identity.
                        sample_preds.setdefault((sample_ids[position], yt), []).append((yt, yp))
            decomposition = bias_variance_decomposition(sample_preds)
            if decomposition is not None:
                entries.append(
                    BiasVarianceEntry(
                        group_label=label,
                        bias_squared=sanitize_float(round(decomposition.bias_squared, 6)),
                        variance=sanitize_float(round(decomposition.variance, 6)),
                        total_error=sanitize_float(round(decomposition.total_error, 6)),
                        n_chains=len(chain_ids),
                        n_folds=total_folds,
                        n_samples=decomposition.n_samples,
                        chain_ids=chain_ids,
                    ).model_dump()
                )
        if effective_score_column == "cv_val_score" and len(_datasets(records)) <= 1:
            entries.sort(key=lambda e: e.get("total_error") or 0, reverse=True)
        else:
            entries.sort(key=lambda e: e["group_label"])
        return BiasVarianceResponse(
            entries=entries,
            score_column=effective_score_column,
            group_by=request.group_by,
            reason=None if entries else "Bias-variance needs repeated validation predictions for the same samples across at least two comparable chains.",
        )
    finally:
        store.close()


_VIEWS = {
    "data": "get_inspector_data",
    "scatter": "get_scatter_data",
    "histogram": "get_histogram_data",
    "rankings": "get_rankings_data",
    "heatmap": "get_heatmap_data",
    "candlestick": "get_candlestick_data",
    "branch-comparison": "get_branch_comparison",
    "branch-topology": "get_branch_topology",
    "fold-stability": "get_fold_stability",
    "confusion": "get_confusion_matrix",
    "preprocessing-impact": "get_preprocessing_impact",
    "hyperparameter": "get_hyperparameter_data",
    "bias-variance": "get_bias_variance",
}


def read_inspector_view(
    operation: str, workspace_path: str, request: dict[str, Any], *,
    expected_workspace_id: str | None = None, expected_revision: int | None = None,
) -> dict[str, Any]:
    """Read one validated view from an explicit read-only workspace snapshot.

    Args:
        operation: View name, with or without the ``inspector.`` prefix.
        workspace_path: Existing native Core project directory.
        request: Fields of the selected view.
        expected_workspace_id: Optional workspace identity, paired with a revision.
        expected_revision: Optional pinned revision, paired with a workspace identity.

    Returns:
        The JSON-safe view. All of its data comes from the one opening on which
        the pin was checked. No fitted state is loaded and nothing is executed.

    Raises:
        ValueError: If the request, pin or displayed scores are not valid.
        RuntimeError: If the workspace or its revision is not the expected one.
    """
    from nirs4all.workspace._project import project_pin

    project_pin(expected_workspace_id, expected_revision)
    if not isinstance(workspace_path, str) or not workspace_path:
        raise ValueError("Inspector requires an explicit workspace path")
    if not isinstance(request, dict):
        raise ValueError("Inspector request must be an object")
    name = _VIEWS.get(operation.removeprefix("inspector."))
    if name is None:
        raise ValueError("Unknown Inspector view")
    function = globals()[name]
    signature = inspect.signature(function)
    hints = get_type_hints(function)
    kwargs: dict[str, Any]
    if "request" in signature.parameters:
        kwargs = {"request": hints["request"].model_validate(request)}
    else:
        if set(request) - set(signature.parameters):
            raise ValueError("Unknown Inspector query field")
        kwargs = dict(request)
        for key, value in request.items():
            if key in {"run_id", "dataset_name", "model_class", "preprocessings"} and (not isinstance(value, list) or len(value) > 256 or any(not isinstance(item, str) or not item or len(item) > 256 for item in value)):
                raise ValueError("Inspector filters require at most 256 nonempty strings")
        for key, low, high in (("n_bins", 5, 100), ("limit", 1, 500), ("offset", 0, 1000000)):
            if key in kwargs and (isinstance(kwargs[key], bool) or not isinstance(kwargs[key], int) or not low <= kwargs[key] <= high):
                raise ValueError(f"Invalid Inspector {key}")
        if not isinstance(kwargs.get("sort_ascending"), bool | None):
            raise ValueError("Invalid Inspector sort_ascending")
    ids =request.get("chain_ids")
    if ids is not None and (not isinstance(ids, list) or len(ids) > 256 or any(not isinstance(item, str) or not item or len(item) > 256 for item in ids)):
        raise ValueError("Inspector chain selection exceeds its bounds")
    token = _workspace.set((workspace_path, expected_workspace_id, expected_revision))
    try:
        result = function(**kwargs)
        return sanitize_dict(result.model_dump(mode="json") if isinstance(result, BaseModel) else result)
    finally:
        _workspace.reset(token)
