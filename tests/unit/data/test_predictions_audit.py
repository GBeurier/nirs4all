"""Regression coverage for the reviewed DT1 and VIZ prediction findings."""

import numpy as np
import pytest

from nirs4all.data.predictions import Predictions


def test_top_preserves_validation_order_when_display_scores_disagree():
    """VIZ-01: downstream top-k slicing must retain validation selection."""
    predictions = Predictions()
    for name, val_score, test_score in [("CV winner", 0.1, 0.9), ("test winner", 0.2, 0.01)]:
        predictions.add_prediction(
            dataset_name="data", model_name=name, fold_id=0, partition="val", metric="rmse", val_score=val_score,
            scores={"val": {"rmse": val_score}, "test": {"rmse": test_score}},
        )
    results = predictions.top(1, group_by="model_name", score_scope="cv", display_metrics=["rmse"], aggregate_partitions=True)
    assert [row["model_name"] for row in results] == ["CV winner", "test winner"]
    assert results[0]["rank_score"] == 0.1
    assert results[0]["rmse"] == 0.9


@pytest.mark.parametrize("identity", ["dataset_name", "pipeline_uid", "branch_id", "chain_id"])
def test_final_deduplication_preserves_independent_outputs(identity):
    """DT1-04: independent finals survive while train/test twins collapse."""
    predictions = Predictions()
    for index, value in enumerate(["A", "B"] if identity != "branch_id" else [0, 1]):
        for partition in ["train", "test"]:
            entry = {"dataset_name": "data", "model_name": "Ridge", "fold_id": "final", "partition": partition, "metric": "rmse", "val_score": 0.1 + index}
            entry[identity] = value
            predictions.extend_from_list([entry])
    results = predictions.top(10, score_scope="refit")
    assert len(results) == 2
    assert [row[identity] for row in results] == ([0, 1] if identity == "branch_id" else ["A", "B"])
    assert all(row["partition"] == "test" for row in results)


@pytest.mark.parametrize("by_repetition", [None, "sample"])
def test_missing_display_partition_has_no_fabricated_metrics(by_repetition):
    """DT1-05: no test partition means no test display score."""
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="data", model_name="Ridge", fold_id=0, partition="val", metric="rmse", val_score=0.2,
        y_true=np.array([1., 2.]), y_pred=np.array([1.2, 2.2]), metadata={"sample": [1, 2]},
    )
    row = predictions.top(1, display_metrics=["rmse", "median_ae"], by_repetition=by_repetition)[0]
    assert row["rmse"] is None
    assert row["median_ae"] is None


def test_refit_metric_mismatch_rejected_without_reading_test_arrays():
    """DT1-10: changing a direction cannot reinterpret CV selection scores."""
    predictions = Predictions()
    for name, cv_score in [("good", 0.02), ("bad", 0.5)]:
        predictions.add_prediction(
            dataset_name="data", model_name=name, fold_id="final", partition="test", metric="rmse", val_score=cv_score,
            scores={"test": {"r2": 1000.}}, y_true=np.array([1., 2.]), y_pred=np.array([99., 99.]),
        )
    assert predictions.top(2, score_scope="refit")[0]["model_name"] == "good"
    with pytest.raises(ValueError, match="selection evidence uses 'rmse'"):
        predictions.top(2, score_scope="refit", rank_metric="r2")


def test_refit_default_uses_stored_classification_selection_metric():
    predictions = Predictions()
    for name, score in [("bad", 0.5), ("good", 0.9)]:
        predictions.add_prediction(dataset_name="data", model_name=name, fold_id="final", partition="test", metric="accuracy", task_type="classification", val_score=score)
    assert predictions.top(1, score_scope="refit")[0]["model_name"] == "good"


@pytest.mark.parametrize("identity", ["branch_id", "pipeline_uid", "preprocessings", "chain_id"])
def test_partition_lookup_keeps_matching_variant(identity):
    """DT1-11: enrichment cannot borrow a different branch's arrays."""
    predictions = Predictions()
    for index in [0, 1]:
        for partition in ["val", "train"]:
            row = {
                "dataset_name": "data", "config_name": "shared", "model_name": "Ridge", "fold_id": 0, "partition": partition,
                "metric": "rmse", "val_score": 0.1, "y_true": np.array([1., 2.]), "y_pred": np.array([1., 2.]) + index + 0.1,
            }
            row[identity] = index if identity == "branch_id" else str(index)
            predictions.extend_from_list([row])
    results = predictions.top(1, score_scope="cv", display_partition="train", display_metrics=["median_ae"], aggregate_partitions=True, **{identity: 1 if identity == "branch_id" else "1"})
    assert results[0]["median_ae"] == pytest.approx(1.1)
    assert results[0]["partitions"]["train"][identity] == (1 if identity == "branch_id" else "1")


@pytest.mark.parametrize("group_by", [None, "model_name"])
def test_group_by_fold_returns_top_n_per_fold(group_by):
    """DT1-24: fold grouping must affect selection and grouped output."""
    predictions = Predictions()
    for fold in [0, 1]:
        for score in [0.1, 0.2]:
            predictions.add_prediction(dataset_name="data", model_name="Ridge", fold_id=fold, partition="val", metric="rmse", val_score=score)
    assert len(predictions.top(1, score_scope="cv", group_by=group_by)) == 1
    grouped = predictions.top(1, score_scope="cv", group_by=group_by, group_by_fold=True, return_grouped=True)
    assert len(grouped) == 2
    assert {rows[0]["fold_id"] for rows in grouped.values()} == {"0", "1"}
    assert all(rows[0]["rank_score"] == 0.1 for rows in grouped.values())


@pytest.mark.parametrize("score_scope", ["cv", "folds"])
@pytest.mark.parametrize("group_by", [None, "model_name"])
@pytest.mark.parametrize("context_present", [False, True])
def test_cv_ranking_excludes_legacy_finals_without_refit_context(score_scope, group_by, context_present):
    """API-01/VIZ-01: a final fold is refit evidence even without optional context."""
    predictions = Predictions()
    final = {"dataset_name": "data", "model_name": "final winner", "fold_id": "final", "partition": "test", "metric": "rmse", "val_score": .01}
    if context_present:
        final["refit_context"] = None
    predictions.extend_from_list([final])
    predictions.add_prediction(dataset_name="data", model_name="CV winner", fold_id=0, partition="val", metric="rmse", val_score=.4)
    rows = predictions.top(10, score_scope=score_scope, group_by=group_by)
    assert [row["model_name"] for row in rows] == ["CV winner"]
    assert rows[0]["rank_score"] == .4
    assert predictions.top(1, score_scope="refit")[0]["model_name"] == "final winner"


def test_mixed_ranking_never_relabels_a_selection_score_as_a_missing_diagnostic():
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="data", model_name="Ridge", fold_id="final", partition="test", metric="rmse",
        val_score=0.3, test_score=0.25, y_true=np.array([1., 2.]), y_pred=np.array([1.25, 2.25]),
    )
    (row,) = predictions.iter_entries()
    row.update(selection_score=0.3, selection_metric="rmse")
    assert not predictions.top(1, rank_metric="rpiq", rank_partition="test")
    assert predictions.top(1, score_scope="refit")[0]["rank_score"] == pytest.approx(0.3)
    row["scores"] = {"test": {"rpiq": 2.5}}
    assert predictions.top(1, rank_metric="rpiq", rank_partition="test")[0]["rank_score"] == pytest.approx(2.5)


@pytest.mark.parametrize("metric", ["bias", "custom"])
def test_ranking_a_diagnostic_with_no_objective_requires_order(metric):
    predictions = Predictions()
    for model, score in (("A", -1.0), ("B", 0.25)):
        predictions.add_prediction(
            dataset_name="data", model_name=model, fold_id=0, partition="val", metric=metric, val_score=score,
        )
    with pytest.raises(ValueError, match="ascending"):
        predictions.top(1, rank_metric=metric)
    assert predictions.top(1, rank_metric=metric, ascending=True)[0]["model_name"] == "A"
    assert predictions.top(1, rank_metric=metric, ascending=False)[0]["model_name"] == "B"
