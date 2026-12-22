"""Portable classification export is independent of historical array storage."""

import base64

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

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


@pytest.mark.parametrize("labels", [np.array(["blue", "astral \U0001f680"]), np.array([(1 << 53) + 1, -7], dtype=np.int64)])
def test_native_typed_truth_decisions_and_probability_columns(tmp_path, labels):
    # The two leaves contain (3, 1) and (1, 7) training labels. Preserve
    # the original non-sorted column oracle from the portable export test.
    x = np.repeat([0.0, 1.0], [4, 8])
    dataset = SpectroDataset("cohort")
    dataset.set_task_type("classification")
    dataset.add_samples(np.column_stack([x, 1 - x]), {"partition": "train"})
    dataset.add_samples(np.array([[0., 1.], [1., 0.]]), {"partition": "test"})
    dataset.add_targets(labels[[0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1]])
    project = tmp_path / "workspace"
    with nirs4all.run(
        [StratifiedKFold(2), DecisionTreeClassifier(max_depth=1, random_state=8)], dataset,
        workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    ) as trained:
        final = trained.best_final
        assert final is not None
        for field in ("y_true", "y_pred"):
            np.testing.assert_array_equal(Predictions.classification_labels(final, field), labels)
    exported = export_prediction_arrays(str(project), {"format": "parquet", "partition": "test"})
    member = tmp_path / exported["filename"]
    member.write_bytes(base64.b64decode(exported["content_base64"]))
    for predictions in (Predictions.from_workspace(project), Predictions.from_parquet(member)):
        (row,) = predictions.filter_predictions(partition="test", fold_id="final")
        assert row["id"] == final["id"]
        assert row["result_metadata"]["dagml_projection"]["classification_axis"] == final["result_metadata"]["dagml_projection"]["classification_axis"]
        np.testing.assert_array_equal(row["sample_indices"], [12, 13])
        for field in ("y_true", "y_pred"):
            np.testing.assert_array_equal(Predictions.classification_labels(row, field), labels)
        axis = row["result_metadata"]["dagml_projection"]["classification_axis"]
        order = [axis["label_names"].index(str(label)) for label in labels]
        np.testing.assert_array_equal(row["y_proba"][:, order], [[0.75, 0.25], [0.125, 0.875]])
        for invalid in (np.array([-1]), np.array([0.5]), np.array([2])):
            with pytest.raises(ValueError, match="outside the recorded"):
                Predictions.classification_labels({**row, "y_pred": invalid})
