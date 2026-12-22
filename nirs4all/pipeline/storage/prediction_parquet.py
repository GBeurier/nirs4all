"""Encode portable prediction records without opening a workspace."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pyarrow as pa

from nirs4all.data._predictions.target_codec import classification_task, encode_target_labels

# Shared Arrow schema for all Parquet files
PREDICTION_SCHEMA = pa.schema(
    [
        ("prediction_id", pa.utf8()),
        ("dataset_name", pa.utf8()),
        ("model_name", pa.utf8()),
        ("fold_id", pa.utf8()),
        ("partition", pa.utf8()),
        ("metric", pa.utf8()),
        ("val_score", pa.float64()),
        ("task_type", pa.utf8()),
        ("y_true", pa.list_(pa.float64())),
        ("y_true_shape", pa.list_(pa.int32())),
        ("y_pred", pa.list_(pa.float64())),
        ("y_pred_shape", pa.list_(pa.int32())),
        ("y_proba", pa.list_(pa.float64())),
        ("y_proba_shape", pa.list_(pa.int32())),
        ("X", pa.list_(pa.float64())),
        ("X_shape", pa.list_(pa.int32())),
        ("spectra", pa.list_(pa.float64())),
        ("spectra_shape", pa.list_(pa.int32())),
        ("sample_indices", pa.list_(pa.int32())),
        ("weights", pa.list_(pa.float64())),
        ("sample_metadata", pa.utf8()),
        ("result_metadata", pa.utf8()),
    ]
)

LABEL_PREDICTION_SCHEMA = PREDICTION_SCHEMA.append(pa.field("y_true_labels", pa.utf8())).append(pa.field("y_pred_labels", pa.utf8()))


_UNSAFE_FILENAME_RE = re.compile(r'[/\\:*?"<>|\s.]+')


def prediction_parquet_filename(dataset_name: str) -> str:
    """Return a portable, collision-prone Parquet member name for a dataset.

    Replaces any character that is invalid in filenames on Windows/Linux
    (slashes, colons, wildcards, spaces, etc.) with underscores.  Strips
    leading/trailing underscores to avoid hidden files or empty stems.
    """
    sanitized = _UNSAFE_FILENAME_RE.sub("_", dataset_name)
    return f"{sanitized.strip('_') or 'unnamed'}.parquet"


def _arr_to_list(arr: np.ndarray | None, dtype: str = "float") -> list | None:
    """Convert a numpy array to a Python list for Arrow storage."""
    if arr is None:
        return None
    flat = arr.flatten()
    if dtype == "int":
        return [int(value) for value in flat.astype(np.int32)]
    return [float(value) for value in flat.astype(np.float64)]


def _json_default(obj: Any) -> Any:
    """Handle numpy scalars for json.dumps."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _shape_to_list(arr: np.ndarray | None) -> list[int] | None:
    """Return the shape of an array as a list of ints, or None."""
    if arr is None:
        return None
    return list(arr.shape)


def _int64_indices(indices: Any) -> list[int] | None:
    """Return sample indices unchanged, refusing values int64 cannot represent."""
    if indices is None:
        return None
    array = np.asarray(indices)
    if array.size == 0:
        return []  # Absent indices arrive as an empty array with NumPy's default float dtype.
    if array.dtype.kind not in "iu" or int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError("sample indices must have an integer dtype and fit signed int64")
    return [int(value) for value in array.ravel()]


def prediction_records_to_table(records: list[dict[str, Any]], *, preserve_axes: bool = False) -> pa.Table:
    """Convert a list of record dicts to a PyArrow Table.

    Args:
        records: Prediction records with NumPy arrays.
        preserve_axes: Record the exact ``y_true``/``y_pred`` shapes, including
            vectors and single-column matrices, and store ``sample_indices`` as
            int64. The default keeps the historical flat single-target layout
            and int32 indices.

    Returns:
        One row per record.

    Raises:
        ValueError: If ``preserve_axes`` is set and sample indices are not
            integers representable as int64.
    """
    columns: dict[str, list] = {field.name: [] for field in LABEL_PREDICTION_SCHEMA}
    has_labels = False

    for rec in records:
        columns["prediction_id"].append(rec["prediction_id"])
        columns["dataset_name"].append(rec["dataset_name"])
        columns["model_name"].append(rec.get("model_name", ""))
        columns["fold_id"].append(rec.get("fold_id", ""))
        columns["partition"].append(rec.get("partition", ""))
        columns["metric"].append(rec.get("metric", ""))
        columns["val_score"].append(rec.get("val_score"))
        columns["task_type"].append(rec.get("task_type", ""))

        y_true = rec.get("y_true")
        y_pred = rec.get("y_pred")
        y_proba = rec.get("y_proba")
        X = rec.get("X")
        spectra = rec.get("spectra")
        sample_indices = rec.get("sample_indices")
        weights = rec.get("weights")

        classification = classification_task(rec.get("task_type"))
        projection = (rec.get("result_metadata") or {}).get("dagml_projection") or {}
        axis = projection.get("classification_axis") if classification else None
        for field, values in (("y_true", y_true), ("y_pred", y_pred)):
            if axis is not None and values is not None and np.asarray(values).dtype.kind == "f":
                # The DAG transports dense class IDs as doubles. Keep their signed
                # vocabulary and probability order in result_metadata. Continuous
                # OOF averages and missing values must never be rounded to IDs.
                count = len(axis["class_labels"])
                if field == "y_true":
                    count += len(axis.get("held_out_label_names", []))
                ids = np.asarray(values)
                if np.all((ids >= 0) & (ids < count) & (ids == np.floor(ids))):
                    values = ids.astype(np.int64)
            encoded = encode_target_labels(values, preserve_axes=preserve_axes) if classification else None
            # Retain historical flat single-target reads; multi-output
            # targets require explicit axes to keep samples distinguishable.
            shape = list(np.shape(values)) if values is not None else None
            if not preserve_axes and shape is not None and (len(shape) < 2 or shape[1] <= 1):
                shape = None
            columns[f"{field}_labels"].append(encoded)
            has_labels = has_labels or encoded is not None
            columns[field].append(None if encoded is not None else _arr_to_list(values))
            columns[f"{field}_shape"].append(shape)
        columns["y_proba"].append(_arr_to_list(y_proba))
        columns["y_proba_shape"].append(_shape_to_list(y_proba))
        columns["X"].append(_arr_to_list(X))
        columns["X_shape"].append(_shape_to_list(X))
        columns["spectra"].append(_arr_to_list(spectra))
        columns["spectra_shape"].append(_shape_to_list(spectra))
        columns["sample_indices"].append(_int64_indices(sample_indices) if preserve_axes else _arr_to_list(sample_indices, dtype="int"))
        columns["weights"].append(_arr_to_list(weights))

        # Serialize per-sample metadata as JSON string
        metadata = rec.get("sample_metadata")
        if metadata:
            columns["sample_metadata"].append(json.dumps(metadata, default=_json_default))
        else:
            columns["sample_metadata"].append(None)

        result_metadata = rec.get("result_metadata")
        if result_metadata:
            columns["result_metadata"].append(json.dumps(result_metadata, default=_json_default))
        else:
            columns["result_metadata"].append(None)

    schema = LABEL_PREDICTION_SCHEMA if has_labels else PREDICTION_SCHEMA
    if preserve_axes:
        schema = schema.set(schema.get_field_index("sample_indices"), pa.field("sample_indices", pa.list_(pa.int64())))
    arrays = [pa.array(columns[field.name], type=field.type) for field in schema]
    return pa.table(arrays, schema=schema)
