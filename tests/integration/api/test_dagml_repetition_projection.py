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
    assert isinstance(result, nirs4all.RunResult)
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
            assert isinstance(grouped, dict)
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
        assert isinstance(report, dict)
        np.testing.assert_allclose(report["rmse"], np.sqrt(np.mean(np.square(means))))


@pytest.mark.parametrize("column", ["specimen", "physical_sample_id"])
@pytest.mark.parametrize("split_first", [False, True])
def test_external_test_rejects_repeated_training_specimen_before_fit(
    tmp_path: Path, column: str, split_first: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A distinct observation ID does not make a new physical specimen."""
    from n4m.roles import KennardStone
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(413)
    groups = np.r_[np.tile(np.arange(16), 2), np.tile([0, 17, 18, 19], 2)]
    dataset = SpectroDataset("repeated-specimen")
    dataset.add_samples(rng.normal(size=(40, 9)), {"partition": ["train"] * 32 + ["test"] * 8})
    dataset.add_targets(rng.normal(size=20)[groups])
    dataset.add_metadata(groups[:, None], headers=[column])
    dataset.set_task_type("regression")
    if column == "specimen":
        dataset.set_repetition(column)
    pipeline = [StandardScaler(), Ridge()]
    pipeline.insert(0 if split_first else 1, KennardStone(test_size=0.25))
    monkeypatch.setattr(StandardScaler, "fit", lambda *args, **kwargs: pytest.fail("fitted on a contaminated partition"))
    with pytest.raises(ValueError, match=rf"{column}.*train.*test"):
        nirs4all.run(pipeline, dataset, workspace_path=tmp_path, save_charts=False, verbose=0)


def test_file_holdout_cannot_split_a_repetition_group(tmp_path: Path) -> None:
    import json

    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(17)
    dataset = SpectroDataset("holdout")
    dataset.add_samples(rng.normal(size=(20, 6)), {"partition": "train"})
    dataset.add_targets(np.tile(rng.normal(size=10), 2))
    dataset.add_metadata(np.tile(np.arange(10), 2)[:, None], headers=["specimen"])
    dataset.set_repetition("specimen")
    dataset.set_task_type("regression")
    fold = tmp_path / "holdout.json"
    fold.write_text(json.dumps([{"train": list(range(10)), "val": list(range(10, 20))}]), encoding="utf-8")
    with pytest.raises(ValueError, match="specimen.*train.*test"):
        nirs4all.run([{"split": str(fold)}, Ridge()], dataset, workspace_path=tmp_path, save_charts=False, verbose=0)
