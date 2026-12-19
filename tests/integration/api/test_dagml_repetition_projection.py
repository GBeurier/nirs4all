"""Identity-aligned repetition and lot aggregation in live and persisted DAG predictions."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.data import Predictions, SpectroDataset
from nirs4all.pipeline.dagml.identity import mint_identity


@pytest.mark.parametrize("column", ["sample_id", "physical_sample_id"])
def test_grouped_reports_preserve_observation_identity(tmp_path: Path, column: str) -> None:
    rng = np.random.default_rng(42)
    # Interleave technical repetitions. The DAG's wire order also differs
    # from storage order when the test IDs span 96 through 119.
    samples = np.r_[np.tile(np.arange(24), 4), np.tile(np.arange(24, 30), 4)]
    labels = np.array([f"sample-{i:02}" for i in samples])
    lots = np.array([f"lot-{i // 2:02}" for i in samples])
    y = np.sin(samples / 3.0)
    x = rng.normal(size=(120, 8))
    x[:, 0] += y
    dataset = SpectroDataset("repetitions")
    dataset.add_samples(x, {"partition": ["train"] * 96 + ["test"] * 24})
    dataset.add_targets(y)
    dataset.add_metadata(np.column_stack((labels, lots)), headers=[column, "lot_id"])
    dataset.set_repetition(column)
    dataset.set_aggregate("lot_id")
    dataset.set_aggregate_method("mean")
    dataset.set_task_type("regression")
    identity = mint_identity(dataset)
    result = nirs4all.run(
        [GroupKFold(3), {"model": PLSRegression(3)}], dataset, engine="dag-ml",
        workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )
    live = result.predictions
    saved = Predictions.from_workspace(tmp_path)
    assert {row["id"]: row["step_idx"] for row in live.iter_entries()} == {row["id"]: row["step_idx"] for row in saved.iter_entries()}
    for predictions in (live, saved):
        assert predictions.repetition_column == column
        assert predictions.aggregate_column == "lot_id"
        assert predictions.aggregate_method == "mean"
        for row in predictions.iter_entries():
            ids = row["sample_indices"]
            if not len(ids):
                continue
            assert row["metadata"]["physical_sample_id"] == [identity.to_wire(i) for i in ids]
            np.testing.assert_array_equal(row["metadata"]["lot_id"], lots[ids])
            if column == "physical_sample_id":
                groups = row["result_metadata"]["dagml_projection"]["group_labels"]
                np.testing.assert_array_equal(groups[column], labels[ids])
            else:
                np.testing.assert_array_equal(row["metadata"][column], labels[ids])
        raw, = predictions.filter_predictions(partition="test", fold_id="final")
        ids = np.asarray(raw["sample_indices"])
        assert sorted(ids) == list(range(96, 120))
        raw_values = np.asarray(raw["y_pred"]).ravel()
        np.testing.assert_allclose(raw["test_score"], np.sqrt(np.mean((y[ids] - raw_values) ** 2)))
        for grouping, groups, count in ((True, labels[ids], 6), ("lot_id", lots[ids], 3)):
            grouped, = predictions.top(
                1, rank_metric="rmse", rank_partition="test", display_partition="test",
                score_scope="refit", by_repetition=grouping,
            )
            expected = np.asarray([raw_values[groups == key].mean() for key in np.unique(groups)])
            truth = np.asarray([y[ids][groups == key].mean() for key in np.unique(groups)])
            assert grouped["aggregated"] and len(grouped["y_pred"]) == count
            np.testing.assert_allclose(np.ravel(grouped["y_pred"]), expected)
            np.testing.assert_allclose(np.ravel(grouped["y_true"]), truth)
            np.testing.assert_allclose(grouped["test_score"], np.sqrt(np.mean((truth - expected) ** 2)))

        # Rank a validation fold and aggregate its distinct test block for display.
        fold, = predictions.filter_predictions(partition="test", fold_id="0")
        fold_ids = np.asarray(fold["sample_indices"])
        fold_errors = np.asarray(fold["y_pred"]).ravel() - y[fold_ids]
        means = [fold_errors[labels[fold_ids] == key].mean() for key in np.unique(labels[fold_ids])]
        report, = predictions.top(
            1, fold_id="0", score_scope="folds", rank_metric="rmse", rank_partition="val",
            display_partition="test", display_metrics=["rmse"], by_repetition=True,
        )
        np.testing.assert_allclose(report["rmse"], np.sqrt(np.mean(np.square(means))))
