"""The rows of the Python engine in the results format that Core reads for its reports and charts."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .result import _specimen_probabilities

if TYPE_CHECKING:
    from nirs4all.data.predictions import Predictions

_REPORT_FIELDS = ("producer_port", "variant_id", "partition", "fold_id", "level")


def _numbers(value: Any) -> tuple[list[float], list[int]]:
    array = np.asarray([] if value is None else value, dtype=np.float64)
    return array.ravel().tolist(), list(array.shape) if array.size else []


def _finite(value: Any) -> float | None:
    return float(value) if value is not None and math.isfinite(value) else None


def specimen_entries(predictions: Predictions, by_repetition: bool | str, method: str | None, exclude_outliers: bool) -> list[dict[str, Any]]:
    """The rows of ``predictions`` with one prediction for each specimen, and the scores of these predictions."""
    entries = predictions.filter_predictions()
    column, method, exclude_outliers = predictions._resolve_repetition_options(by_repetition, method, exclude_outliers)  # noqa: SLF001
    if not column:
        return entries
    joined = []
    for entry in entries:
        if str(entry.get("fold_id") or "").endswith("_agg"):  # A copy that the run joined already.
            continue
        own = dict(entry)
        *_, grouped = predictions._enrich_apply_aggregation(entry, own, entry["y_true"], entry["y_pred"], _specimen_probabilities(entry), str(column), method, exclude_outliers)  # noqa: SLF001
        if grouped:  # A specimen has no single row in the dataset.
            own.update(sample_indices=None, weights=None, metadata={})
        joined.append(own)
    return joined


def core_results(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Convert rows of ``Predictions``, with their arrays, to the ``results`` of a run of Core.

    A configuration of the Python engine is a variant of Core. Rows without targets, rows grouped by
    specimen and second views of the same model stay out: they repeat the measurements of other rows.
    """
    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    axes: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in entries:
        metadata = entry.get("result_metadata") or {}
        projection = metadata.get("dagml_projection") or {}
        provenance = projection.get("score_provenance") or {}
        # Without a splitter, the validation rows are a copy of the test rows. Only the test rows have their own score.
        if (entry["partition"] == "prediction" or metadata.keys() & {"aggregate_evidence", "branch_view_of"}
                or provenance and entry["partition"] not in provenance):
            continue
        config, fold = str(entry.get("config_name") or ""), str(entry.get("fold_id") or "")
        # A stored row has the ID of its variant. The final model of a run has the name of its configuration with a suffix.
        variant = entry.get("chain_id") or (config.rsplit("_refit", 1)[0] if fold == "final" else config)
        own = (provenance.get(entry["partition"]) or {}).get("producer_node") or projection.get("producer_node")
        node = re.sub(r"[^A-Za-z0-9_.:-]", "_", f"{variant}:{own or entry['model_name']}")
        steps = [name for name in str(entry.get("preprocessings") or "").split(">") if name]
        models[node] = {"name": entry["model_name"], "steps": [{"name": name} for name in steps]}

        truth, truth_shape = _numbers(entry.get("y_true"))
        points, points_shape = _numbers(entry.get("y_pred"))
        probabilities, probabilities_shape = _numbers(entry.get("y_proba"))
        shape = truth_shape or points_shape
        width = shape[1] if len(shape) > 1 else 1
        scores = entry.get("scores") or {}
        scores = json.loads(scores) if isinstance(scores, str) else scores
        samples = (entry.get("metadata") or {}).get("physical_sample_id")
        row = {
            "dataset": entry.get("dataset_name") or "", "config_name": config, "variant_id": variant,
            "model_name": entry["model_name"], "partition": entry["partition"], "fold_id": fold,
            "refit_context": entry.get("refit_context") or "",
            "sample_indices": np.asarray([] if entry.get("sample_indices") is None else entry["sample_indices"], dtype=np.int64).tolist(),
            "sample_ids": None if samples is None else list(samples),
            "y_true": [0.0 if math.isnan(value) else value for value in truth], "y_true_shape": truth_shape,
            "y_pred": points, "y_pred_shape": points_shape,
            "y_proba": probabilities, "y_proba_shape": probabilities_shape,
            "weights": _numbers(entry.get("weights"))[0], "arrays_present": bool(points),
            **{name: _finite(entry.get(name)) for name in ("train_score", "val_score", "test_score")},
            "scores": {partition: {name: _finite(value) for name, value in found.items()} for partition, found in scores.items()},
            "metric": entry.get("metric") or "", "task_type": entry.get("task_type") or "", "target_width": width,
            "target_names": projection.get("target_names") or ([f"y{at}" for at in range(width)] if width > 1 else ["y"]),
        }
        if any(map(math.isnan, truth)):
            row["y_true_mask"] = [not math.isnan(value) for value in truth]
        if provenance:
            row["score_links"] = {
                partition: {"report": {"producer_node": node, **{key: link[key] for key in _REPORT_FIELDS}}, "purpose": link["purpose"]}
                for partition, link in provenance.items()
            }
            axis = projection.get("classification_axis")
            if axis:
                port = provenance[entry["partition"]]["producer_port"]
                axes[node, port] = {**axis, "producer_node": node, "producer_port": port, "variant_id": variant}
        rows.append(row)
    widths = {entry["n_features"] for entry in entries if entry.get("n_features")}
    return {
        "manifest": {
            "score_links": f"dag-ml.score-links.v{2 if any('y_true_mask' in row for row in rows) else 1}",
            "run": {"metric": rows[0]["metric"] if rows else "", "models": models, "feature_count": widths.pop() if len(widths) == 1 else None},
            **({"classification_axes": list(axes.values())} if axes else {}),
        },
        "score_set": {"reports": []},
        "predictions": rows,
    }
