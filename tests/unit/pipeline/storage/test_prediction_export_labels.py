"""Portable exports of stored predictions keep the class names and leave out a removed run."""

from __future__ import annotations

import base64
import io
import zipfile

import numpy as np
import polars as pl
from n4m.roles import SNV
from nirs4all_core import native_workspace
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

import nirs4all
from nirs4all.data import Predictions, SpectroDataset
from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays


def _train_classifier(path, seed):
    x = np.random.default_rng(42).normal(size=(27, 8)).astype(np.float32)
    y = np.where(x[:, 0] > x[:, 1], "A", "B")
    y[-3:] = ["A", "B", "A"]
    dataset = SpectroDataset("Coffee labels")
    dataset.set_task_type("classification")
    dataset.add_samples(x[:-3], {"partition": "train"})
    dataset.add_samples(x[-3:], {"partition": "test"})
    dataset.add_targets(y)
    with nirs4all.run(
        [SNV(), StratifiedKFold(2), RandomForestClassifier(n_estimators=5, random_state=seed)],
        dataset, engine="dag-ml", workspace_path=path, save_artifacts=False,
        save_charts=False, verbose=0,
    ) as result:
        public = result.predictions.to_dicts()
    return public, x, y


def test_export_safe_dataset_name_filters_and_roundtrips_labels(tmp_path):
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="export-labels")
    public, x, y = _train_classifier(path, 21)
    normalized = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    points = RandomForestClassifier(n_estimators=5, random_state=21).fit(normalized[:-3], y[:-3]).predict(normalized[-3:])
    truth = y[-3:]
    (final,) = [row for row in public if row["partition"] == "test" and str(row["fold_id"]) == "final"]
    expected = [row["id"] for row in public if row["partition"] == "test"]
    exported = export_prediction_arrays(str(path), {"format": "parquet", "dataset_names": ["Coffee labels"], "partition": "test"})
    assert exported["filename"] == "Coffee_labels.parquet"
    payload = base64.b64decode(exported["content_base64"])
    frame = pl.read_parquet(io.BytesIO(payload))
    assert frame["prediction_id"].to_list() == expected
    zipped = export_prediction_arrays(str(path), {"format": "zip"})
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(zipped["content_base64"]))) as archive:
        assert archive.namelist() == ["Coffee_labels.parquet"]
        zip_rows = pl.read_parquet(io.BytesIO(archive.read("Coffee_labels.parquet")))
        assert zip_rows.height == len(public)
        assert set(zip_rows["prediction_id"].to_list()) == {row["id"] for row in public}
    final_frame = frame.filter(pl.col("prediction_id") == final["id"])
    assert all(final_frame["y_true_labels"].to_list())
    assert all(final_frame["y_pred_labels"].to_list())
    member = tmp_path / exported["filename"]
    member.write_bytes(payload)
    with Predictions.from_parquet(member) as loaded:
        restored = {row["id"]: row for row in loaded.to_dicts()}[final["id"]]
    axis = restored["result_metadata"]["dagml_projection"]["classification_axis"]
    assert axis["label_type"] == "str"
    assert axis["class_labels"] == [0, 1]
    assert axis["label_names"] == ["A", "B"]
    for key, expected_labels in (("y_true", truth), ("y_pred", points)):
        ids = np.ravel(restored[key])
        assert ids.dtype == np.int64
        np.testing.assert_array_equal(ids, np.ravel(final[key]))
        np.testing.assert_array_equal(np.asarray(axis["label_names"])[ids], expected_labels)
        np.testing.assert_array_equal(np.ravel(Predictions.classification_labels(restored, key)), expected_labels)
    assert restored["metadata"]["physical_sample_id"] == final["metadata"]["physical_sample_id"]



def test_export_omits_removed_metadata_arrays(tmp_path):
    """Core removes the live experiment reference without deleting its stored objects."""
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="export-removal")
    removed_rows, *_ = _train_classifier(path, 21)
    kept_rows, x, y = _train_classifier(path, 38)
    removed_ids = {row["id"] for row in removed_rows}
    kept_ids = {row["id"] for row in kept_rows}
    assert removed_ids and kept_ids and not removed_ids & kept_ids
    (removed_run,) = {row["result_metadata"]["workspace_run"]["run_id"] for row in removed_rows}
    (kept_run,) = {row["result_metadata"]["workspace_run"]["run_id"] for row in kept_rows}
    assert removed_run != kept_run
    catalog = native_workspace(path, "list", read_only=True)
    by_run = {entry["run_id"]: entry for entry in catalog["result"]["runs"]}
    assert set(by_run) == {removed_run, kept_run}
    exclusively_removed = (
        {member["sha256"] for member in by_run[removed_run]["members"].values()}
        - {member["sha256"] for member in by_run[kept_run]["members"].values()}
    )
    assert exclusively_removed
    stored = {digest: (path / "objects" / digest).read_bytes() for digest in exclusively_removed}

    def export():
        result = export_prediction_arrays(str(path), {"format": "parquet", "dataset_names": ["Coffee labels"]})
        payload = base64.b64decode(result["content_base64"])
        return pl.read_parquet(io.BytesIO(payload)).sort("prediction_id"), payload

    before, _ = export()
    assert set(before["prediction_id"]) == removed_ids | kept_ids
    assert before.height == len(removed_ids) + len(kept_ids)
    removal = native_workspace(
        path, "remove_run", run_id=removed_run, workspace_id=catalog["workspace_id"],
        expected_workspace_id=catalog["workspace_id"], expected_revision=catalog["revision"],
    )
    assert removal["result"]["sha256"] == by_run[removed_run]["sha256"]
    assert removal["revision"] == catalog["revision"] + 1
    assert {digest: (path / "objects" / digest).read_bytes() for digest in exclusively_removed} == stored

    after, payload = export()
    assert set(after["prediction_id"]) == kept_ids
    assert after.height == len(kept_ids)
    assert after.equals(before.filter(pl.col("prediction_id").is_in(sorted(kept_ids))))
    (final,) = [row for row in kept_rows if row["partition"] == "test" and row["fold_id"] == "final"]
    member = tmp_path / "survivor.parquet"
    member.write_bytes(payload)
    with Predictions.from_parquet(member) as loaded:
        observed = {row["id"]: row for row in loaded.to_dicts()}[final["id"]]
    normalized = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    oracle = RandomForestClassifier(n_estimators=5, random_state=38).fit(normalized[:-3], y[:-3])
    np.testing.assert_array_equal(np.ravel(Predictions.classification_labels(observed, "y_true")), y[-3:])
    np.testing.assert_array_equal(np.ravel(Predictions.classification_labels(observed, "y_pred")), oracle.predict(normalized[-3:]))
    assert observed["metadata"]["physical_sample_id"] == final["metadata"]["physical_sample_id"]
