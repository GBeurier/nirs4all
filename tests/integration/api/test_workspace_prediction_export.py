"""Portable prediction array exports read a native SDK publication."""

import base64
import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import Predictions, SpectroDataset
from nirs4all.pipeline.storage import prediction_export


def _snapshot(path):
    return {entry.relative_to(path): entry.read_bytes() for entry in path.rglob("*") if entry.is_file()}


def _publish(project, name, seed):
    x = np.random.default_rng(seed).normal(size=(30, 4)).astype(np.float32)
    y = np.column_stack((x[:, 0] + x[:, 1] ** 2, 2 * x[:, 2] - x[:, 3]))
    dataset = SpectroDataset(name)
    dataset.set_task_type("regression")
    dataset.add_samples(x[:24], {"partition": "train"})
    dataset.add_samples(x[24:], {"partition": "test"})
    dataset.add_targets(y)
    with nirs4all.run(
        [KFold(3, shuffle=True, random_state=5), Ridge()], dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        return result.predictions.to_dicts()


def _check_portable(path, payload, expected):
    path.write_bytes(payload)
    records = pl.read_parquet(path).to_dicts()
    by_id = {row["id"]: row for row in expected}
    assert len(records) == len(by_id)
    assert {row["prediction_id"] for row in records} == by_id.keys()
    with Predictions.from_parquet(path) as restored:
        portable = restored.to_dicts()
    assert len(portable) == len(records)
    for record, row in zip(records, portable, strict=True):
        original = by_id[record["prediction_id"]]
        for field in ("dataset_name", "model_name", "partition", "fold_id", "metric", "val_score", "task_type"):
            assert row[field] == original[field]
        for field in ("y_true", "y_pred"):
            assert row[field].shape == original[field].shape
            np.testing.assert_array_equal(row[field], original[field])
        np.testing.assert_array_equal(row["sample_indices"], original["sample_indices"])
        assert row["metadata"]["physical_sample_id"] == original["metadata"]["physical_sample_id"]
        assert row["result_metadata"]["workspace_run"] == original["result_metadata"]["workspace_run"]
        assert row["result_metadata"]["dagml_projection"]["target_names"] == original["result_metadata"]["dagml_projection"]["target_names"]


def test_native_prediction_exports_portable_parquet_and_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="prediction-export")
    first = _publish(project, "Coffee lot", 5)
    second = _publish(project, "Coffee_lot", 32)
    expected = [row for row in first if row["partition"] == "test"]
    assert expected and all(row["y_pred"].shape == (6, 2) for row in expected)
    before = _snapshot(project)
    request = {"format": "parquet", "dataset_names": ["Coffee lot"], "partition": "test", "model_name": "Ridge"}

    with patch("joblib.load", side_effect=AssertionError("prediction export loaded fitted state")):
        single = prediction_export.export_prediction_arrays(str(project), request)
        assert single["filename"] == "Coffee_lot.parquet"
        assert single["media_type"] == "application/octet-stream"
        _check_portable(tmp_path / single["filename"], base64.b64decode(single["content_base64"]), expected)

        zipped = prediction_export.export_prediction_arrays(str(project), {"format": "zip"})
        assert zipped["filename"] == "predictions_export.zip"
        assert zipped["media_type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(zipped["content_base64"]))) as archive:
            members = archive.namelist()
            assert members == ["Coffee_lot.parquet", "1_Coffee_lot.parquet"]
            for name, rows in zip(members, (first, second), strict=True):
                _check_portable(tmp_path / name, archive.read(name), rows)

        with pytest.raises(ValueError, match="not_found"):
            prediction_export.export_prediction_arrays(str(project), {**request, "dataset_names": ["missing"]})
        with pytest.raises(ValueError, match="exactly one dataset"):
            prediction_export.export_prediction_arrays(str(project), {"format": "parquet"})
        with monkeypatch.context() as scoped:
            scoped.setattr(prediction_export, "MAX_SOURCE_BYTES", 1)
            with pytest.raises(ValueError, match="Prediction array source exceeds"):
                prediction_export.export_prediction_arrays(str(project), request)
        with monkeypatch.context() as scoped:
            scoped.setattr(prediction_export, "MAX_EXPORT_BYTES", 1)
            with pytest.raises(ValueError, match="Prediction export exceeds"):
                prediction_export.export_prediction_arrays(str(project), request)
    assert _snapshot(project) == before
    assert not (project / "store.sqlite").exists()
