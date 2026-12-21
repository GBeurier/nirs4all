"""Portable classification export is independent of historical array storage."""

import base64

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import Predictions, SpectroDataset
from nirs4all.pipeline.storage.array_store import ArrayStore
from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays


def test_native_export_preserves_classification_rows_without_array_store(tmp_path, monkeypatch):
    x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
    y = np.where(x[:, 0] > 0, "Café", "Thé")
    dataset = SpectroDataset("Café lot")
    dataset.set_task_type("classification")
    dataset.add_samples(x[:24], {"partition": "train"})
    dataset.add_samples(x[24:], {"partition": "test"})
    dataset.add_targets(y)
    project = tmp_path / "workspace"
    with nirs4all.run(
        [KFold(3), LogisticRegression()], dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        original = {row["id"]: row for row in result.predictions.to_dicts() if row["partition"] == "test"}

    def refuse_array_store(*_args, **_kwargs):
        raise AssertionError("Native export must not construct the historical ArrayStore")

    monkeypatch.setattr(ArrayStore, "__init__", refuse_array_store)
    before = {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}
    export = export_prediction_arrays(str(project), {
        "format": "parquet", "dataset_names": ["Café lot"], "partition": "test",
    })
    assert export["filename"] == "Café_lot.parquet"
    destination = tmp_path / export["filename"]
    destination.write_bytes(base64.b64decode(export["content_base64"]))
    with Predictions.from_parquet(destination) as predictions:
        restored = predictions.to_dicts()

    ids = pl.read_parquet(destination)["prediction_id"].to_list()
    assert ids and set(ids) == original.keys()
    for prediction_id, row in zip(ids, restored, strict=True):
        expected = original[prediction_id]
        for key in ("y_true", "y_pred", "y_proba", "sample_indices"):
            np.testing.assert_array_equal(row[key], expected[key])
        assert row["task_type"] == expected["task_type"]
        assert row["metadata"]["physical_sample_id"] == expected["metadata"]["physical_sample_id"]
        assert row["result_metadata"]["workspace_run"] == expected["result_metadata"]["workspace_run"]
    assert {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()} == before
    assert not (project / "arrays").exists()
