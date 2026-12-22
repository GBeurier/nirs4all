"""Round-trip target precision and partial observations through native workspaces."""

import base64
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
from nirs4all_core import native_workspace, open_workspace
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays
from nirs4all.workspace.store import WorkspaceStore
from tests.integration.api.test_multimodal_partial_targets import _partial_cohort, _run, _updated


def test_native_workspace_preserves_regression_measurements_with_large_baseline(tmp_path: Path) -> None:
    x = np.arange(60).reshape(30, 2).astype(np.float32)
    truth = 1e9 + (np.arange(30, dtype=float) + 1) / 32
    assert np.unique(truth.astype(np.float32)).size == 1
    data = {"x_train": x[:24], "y_train": truth[:24], "x_test": x[24:], "y_test": truth[24:]}
    with nirs4all.run(
        [KFold(3), DummyRegressor()], data, workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        assert result.cv_best_score > 0
    with open_workspace(tmp_path) as store:
        (run,) = store.runs()
        rows = store.query_predictions(run["run_id"])
    (held_out,) = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
    np.testing.assert_array_equal(held_out["sample_indices"], np.arange(24, 30))
    np.testing.assert_array_equal(np.ravel(held_out["y_true"]), truth[24:])
    np.testing.assert_array_equal(np.ravel(held_out["y_pred"]), np.full(6, np.mean(truth[:24])))
    expected = np.sqrt(np.mean((truth[24:] - np.mean(truth[:24])) ** 2))
    np.testing.assert_allclose(held_out["test_score"], expected, rtol=0, atol=1e-14)


def test_native_workspace_restores_target_validity_by_cell_and_sample_id(tmp_path: Path) -> None:
    partial = _partial_cohort()
    rows = np.arange(len(partial))
    # Dyadic fractions survive the host target dtype exactly. A valid zero in
    # the final holdout distinguishes a masked cell from an observed zero.
    targets = np.column_stack(((rows - 12) / 4, (2 * rows - 31) / 8))
    mask = partial.target_mask
    cohort = _updated(partial, y=np.where(mask, targets, -1048576.0))
    positions = {sample_id: index for index, sample_id in enumerate(cohort.sample_ids)}
    target_names = list(cohort.target_names)
    project = tmp_path / "workspace"

    with _run(cohort, project) as training:
        (receipt,) = training.per_dataset.values()
        run_id = receipt["run_id"]
        original = {
            (row["partition"], str(row["fold_id"])): row
            for row in training.predictions.to_dicts(load_arrays=True)
        }
    assert len(original) == 17
    pin = {"expected_workspace_id": receipt["workspace_id"], "expected_revision": receipt["workspace_revision"]}

    with patch("joblib.load", side_effect=AssertionError("workspace inspection hydrated fitted state")):
        experiment = native_workspace(project, "query", run_id=run_id, read_only=True, **pin)["result"]
        assert experiment["manifest"]["score_links"] == "dag-ml.score-links.v2"
        with open_workspace(project) as workspace:
            blocks = {(row["partition"], row["fold_id"]): row for row in workspace.query_predictions(run_id)}
        assert blocks.keys() == original.keys()
        with WorkspaceStore.open_readonly(project) as store:
            store.check_identity(pin["expected_workspace_id"], pin["expected_revision"])
            records = {(row["partition"], row["fold_id"]): row for row in store.iter_prediction_records(run_id=run_id)}
            (point,) = store.query_aggregated_predictions(run_id=run_id)["point_prediction"].to_list()
            np.testing.assert_array_equal(np.asarray(point["y_true"]).reshape(point["y_true_shape"]), records["val", "avg"]["y_true"])
            assert np.isnan(point["y_true"]).any()
        assert records.keys() == original.keys()

        for key, before in original.items():
            block, record = blocks[key], records[key]
            ids = before["metadata"]["physical_sample_id"]
            indices = [positions[sample_id] for sample_id in ids]
            expected_mask = mask[indices]
            observed = targets[indices]
            expected_truth = np.where(expected_mask, observed, np.nan)
            points = np.asarray(before["y_pred"])
            assert ids == block["sample_ids"] == record["sample_ids"]
            np.testing.assert_array_equal(record["sample_indices"], indices)
            assert block["target_names"] == target_names
            assert block["y_true_shape"] == block["y_pred_shape"] == list(expected_mask.shape)
            assert all(type(value) is bool for value in block["y_true_mask"])
            np.testing.assert_array_equal(np.asarray(block["y_true_mask"]).reshape(expected_mask.shape), expected_mask)
            np.testing.assert_array_equal(np.asarray(block["y_true"]).reshape(expected_mask.shape), np.where(expected_mask, observed, 0.0))
            np.testing.assert_array_equal(np.asarray(block["y_pred"]).reshape(expected_mask.shape), points)
            assert record["prediction_id"] == before["id"]
            assert record["scores"] == before["scores"]
            projection = record["result_metadata"]["dagml_projection"]
            assert projection["target_names"] == target_names
            np.testing.assert_array_equal(projection["validity_masks"], expected_mask)
            np.testing.assert_array_equal(record["y_true"], expected_truth)
            np.testing.assert_array_equal(record["y_pred"], points)

        final = records["test", "final"]
        final_id = final["prediction_id"]
        assert np.any(final["y_true"] == 0) and np.isnan(final["y_true"]).any()
        loaded = nirs4all.load_workspace_predict_result(project, final_id)
        (bulk,) = [
            result for result in nirs4all.load_workspace_predict_results(project, dataset_name=cohort.name)
            if result.metadata["native_prediction"]["prediction_id"] == final_id
        ]
        for result in (loaded, bulk):
            assert list(result.sample_ids) == final["sample_ids"]
            assert result.metadata["native_prediction"]["target_names"] == target_names
            np.testing.assert_array_equal(result.metadata["y_true"], final["y_true"])
            np.testing.assert_array_equal(result.y_pred, final["y_pred"])

        exported = export_prediction_arrays(str(project), {"format": "parquet", "dataset_names": [cohort.name], "partition": "test"})
        parquet_file = tmp_path / "predictions.parquet"
        parquet_file.write_bytes(base64.b64decode(exported["content_base64"]))
        (export_row,) = pl.read_parquet(parquet_file).filter(pl.col("prediction_id") == final_id).to_dicts()
    assert json.loads(export_row["sample_metadata"])["physical_sample_id"] == final["sample_ids"]
    exported_projection = json.loads(export_row["result_metadata"])["dagml_projection"]
    assert exported_projection["target_names"] == target_names
    np.testing.assert_array_equal(exported_projection["validity_masks"], ~np.isnan(final["y_true"]))
    for field in ("y_true", "y_pred"):
        assert export_row[f"{field}_shape"] == list(final[field].shape)
        np.testing.assert_array_equal(np.asarray(export_row[field]).reshape(export_row[f"{field}_shape"]), final[field])
