"""Exact target axes and int64 sample identity in portable prediction tables."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nirs4all.data._predictions.target_codec import decode_target_array
from nirs4all.pipeline.storage.prediction_parquet import PREDICTION_SCHEMA, prediction_records_to_table

AXIS_COLUMNS = ["y_true_shape", "y_pred_shape", "sample_indices"]


def _record(y_true, **overrides):
    return {
        "prediction_id": "p0",
        "dataset_name": "cohort",
        "model_name": "PLS",
        "fold_id": "fold0",
        "partition": "test",
        "metric": "rmse",
        "val_score": 0.125,
        "task_type": "regression",
        "y_true": y_true,
        "y_pred": None if y_true is None else y_true[::-1],
        "y_proba": np.array([[0.25, 0.75], [0.5, 0.5]]),
        "X": np.arange(6.0).reshape(2, 3),
        "spectra": np.arange(4.0).reshape(2, 2),
        "sample_indices": np.array([3, 7]),
        "weights": np.array([1.0, 0.5]),
        "sample_metadata": {"physical_sample_id": ["a", "b"]},
        "result_metadata": {"rank": np.int64(2)},
        **overrides,
    }


def _roundtrip(tmp_path, records, **options):
    path = tmp_path / "predictions.parquet"
    pq.write_table(prediction_records_to_table(records, **options), path)
    return pq.read_table(path)


@pytest.mark.parametrize("shape", [(2,), (2, 1), (1, 2), (2, 2)])
def test_numeric_targets_keep_exact_shape(tmp_path, shape):
    values = np.arange(np.prod(shape), dtype=float).reshape(shape) + 0.5
    record = _record(values)
    row = _roundtrip(tmp_path, [record], preserve_axes=True).to_pylist()[0]
    for field in ("y_true", "y_pred"):
        assert row[f"{field}_shape"] == list(shape)
        np.testing.assert_array_equal(np.reshape(row[field], row[f"{field}_shape"]), record[field])
        assert decode_target_array(row, field).shape == shape


@pytest.mark.parametrize("shape", [(4,), (4, 1), (2, 2)])
@pytest.mark.parametrize("labels", [["red", "blue", "red", "astral \U0001f680"], [-(1 << 63), (1 << 63) - 1, (1 << 53) + 1, -7]])
def test_typed_labels_keep_exact_shape_and_type(tmp_path, labels, shape):
    record = _record(np.array(labels).reshape(shape), task_type="multiclass_classification")
    row = _roundtrip(tmp_path, [record], preserve_axes=True).to_pylist()[0]
    for field in ("y_true", "y_pred"):
        assert row[field] is None
        assert row[f"{field}_shape"] == json.loads(row[f"{field}_labels"])["shape"] == list(shape)
        decoded = decode_target_array(row, field)
        assert decoded.dtype.kind == record[field].dtype.kind
        assert decoded.shape == shape
        np.testing.assert_array_equal(decoded, record[field])


@pytest.mark.parametrize(
    "indices",
    [
        np.array([1 << 40, 5], dtype=np.int64),
        np.array([-(1 << 63), -1, (1 << 63) - 1], dtype=np.int64),
        np.array([1 << 40], dtype=np.uint64),
        np.array([-3, 4], dtype=np.int16),
    ],
)
def test_sample_indices_are_lossless_int64(tmp_path, indices):
    table = _roundtrip(tmp_path, [_record(np.array([0.5, 1.5]), sample_indices=indices)], preserve_axes=True)
    assert table.schema.field("sample_indices").type.value_type == pa.int64()
    assert table["sample_indices"].to_pylist() == [indices.tolist()]


def test_missing_arrays_and_indices_stay_missing(tmp_path):
    # Buffered predictions represent absent indices as an empty list, hence an empty float array.
    records = [_record(None, sample_indices=None), _record(np.array([0.5, 1.5]), sample_indices=np.asarray([]))]
    rows = _roundtrip(tmp_path, records, preserve_axes=True).to_pylist()
    assert [row["sample_indices"] for row in rows] == [None, []]
    for field in ("y_true", "y_pred"):
        assert rows[0][field] is None
        assert rows[0][f"{field}_shape"] is None


@pytest.mark.parametrize(
    "indices",
    [
        np.array([0, 1 << 63], dtype=np.uint64),
        np.array([1 << 64], dtype=object),
        np.array([1.0, 2.0]),
        np.array([True, False]),
        np.array(["1", "2"]),
    ],
)
def test_invalid_sample_indices_are_refused(indices):
    with pytest.raises(ValueError, match="sample indices"):
        prediction_records_to_table([_record(np.array([0.5, 1.5]), sample_indices=indices)], preserve_axes=True)


@pytest.mark.parametrize(
    ("values", "task_type"),
    [(np.array([[0.5], [1.5]]), "regression"), (np.array(["red", "blue"]), "binary_classification")],
)
def test_other_fields_match_the_default_layout(tmp_path, values, task_type):
    records = [_record(values, task_type=task_type)]
    default = _roundtrip(tmp_path, records)
    exact = _roundtrip(tmp_path, records, preserve_axes=True)
    assert exact.schema.names == default.schema.names
    assert exact.drop(AXIS_COLUMNS).equals(default.drop(AXIS_COLUMNS))
    assert exact["sample_indices"].to_pylist() == default["sample_indices"].to_pylist()


def test_default_keeps_historical_flat_layout():
    table = prediction_records_to_table([_record(np.array([[0.5], [1.5]]))])
    assert table.schema.equals(PREDICTION_SCHEMA)
    row = table.to_pylist()[0]
    assert row["y_true"] == [0.5, 1.5]
    assert row["y_true_shape"] is None
    assert row["y_pred_shape"] is None
    assert row["sample_indices"] == [3, 7]
