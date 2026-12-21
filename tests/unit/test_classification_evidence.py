"""Regression tests for classification evidence consumed by SDK reports."""

import csv
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.dagml.identity import IdentityMap
from nirs4all.pipeline.dagml.native_vote import (
    capture_vote_evidence,
    collect_vote_evidence,
    project_vote_evidence,
)
from nirs4all.visualization.reports import TabReportManager


@pytest.fixture
def project_predictions():
    # Ten calibration rows per feature location yield four distinct scores.
    features = np.arange(4).reshape(-1, 1)
    target = np.concatenate([[3] * (10 - positive) + [7] * positive for positive in (1, 2, 9, 4)])
    classifier = KNeighborsClassifier(n_neighbors=10).fit(np.repeat(features, 10, axis=0), target)
    truth = np.array([3, 3, 7, 7])
    prediction = classifier.predict(features)
    wire_ids = ["heldout-a", "heldout-b", "heldout-c", "heldout-d"]
    positions = dict(zip(wire_ids, range(4), strict=True))
    resolver = SimpleNamespace(
        _dataset=SimpleNamespace(repetition="specimen", aggregate_method="vote"),
        resolve_targets=lambda ids: {"values": [truth[positions[sample]] for sample in ids]},
    )
    task = {
        "phase": "REFIT",
        "run_id": "classification-regression-test",
        "node_plan": {"node_id": "knn", "params_fingerprint": "knn-config"},
    }
    store = {}
    capture_vote_evidence(
        task,
        resolver,
        classifier,
        [{"sample_ids": wire_ids, "partition": "test", "values": prediction[:, None]}],
        [],
        lambda ids, *_: (features[[positions[sample] for sample in ids]], {}),
        classifier.predict,
        store,
    )
    (evidence,) = collect_vote_evidence(store)
    assert evidence["classes"] == [3, 7]
    assert evidence["training_performed_for_evidence"] is False
    np.testing.assert_array_equal(evidence["y_proba"], classifier.predict_proba(features))

    identity = IdentityMap("heldout", (), positions, dict(enumerate(wire_ids)))

    def project(order=(0, 1, 2, 3), *, sample_indices=None, fold_id="final"):
        order = np.asarray(order)
        specimen = np.array(["a", "a", "b", "c"])[order].tolist()
        predictions = Predictions()
        record = evidence
        if fold_id in {"avg", "w_avg"}:
            predictions.add_prediction(dataset_name="classification-evidence", fold_id=0, partition="val", val_score=0.75)
            record = {**evidence, "phase": "FIT_CV", "fold_id": "fold0"}
        predictions.add_prediction(
            dataset_name="classification-evidence",
            model_name="KNeighborsClassifier",
            fold_id=fold_id,
            partition="test",
            sample_indices=order.tolist() if sample_indices is None else sample_indices,
            y_true=truth[order],
            y_pred=prediction[order],
            metric="accuracy",
            task_type="binary_classification",
            test_score=0.75,
            scores={"test": {"accuracy": 0.75}},
            metadata={"specimen": specimen},
            result_metadata={"dagml_projection": {"group_labels": {"specimen": specimen}}},
        )
        project_vote_evidence(SimpleNamespace(predictions=predictions), [record], identity)
        return predictions

    return project


@pytest.fixture
def projected_predictions(project_predictions):
    return project_predictions()


def test_oof_auc_reads_the_projected_vocabulary_with_an_unobserved_class():
    # A third probability column remains part of the estimator vocabulary
    # even when the fold contains only the first two labels.
    row = {
        "y_true": np.array([3, 3, 7, 7]),
        "y_pred": np.array([3, 3, 7, 3]),
        "y_proba": np.array([[0.8, 0.1, 0.1], [0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.48, 0.42, 0.1]]),
        "sample_indices": [0, 1, 2, 3],
        "result_metadata": {"classification_evidence": {"classes": [3, 7, 10]}},
        "val_score": 0.8,
    }
    pooled, fold_mean = TabReportManager._validation_report({("0", "val"): row}, "roc_auc", "multiclass_classification")
    assert pooled == pytest.approx(1.0)
    assert fold_mean == pytest.approx(0.8)


def _display_scores(predictions):
    return predictions.top(1, rank_partition="test", display_partition="test", display_metrics=["accuracy", "roc_auc"])[0]


def _csv_scores(row):
    _, contents = TabReportManager.generate_best_score_tab_report({"test": row})
    return next(csv.DictReader(StringIO(contents)))


def test_native_vote_projection_supplies_probabilities_to_public_display(projected_predictions):
    (row,) = projected_predictions.iter_entries()
    assert row["result_metadata"]["classification_evidence"]["classes"] == [3, 7]
    np.testing.assert_allclose(row["y_proba"][:, 1], [0.1, 0.2, 0.9, 0.4])

    displayed = _display_scores(projected_predictions)
    assert displayed["accuracy"] == pytest.approx(0.75)
    assert displayed["roc_auc"] == pytest.approx(1.0)


def test_partition_csv_scores_auc_from_probabilities_and_accuracy_from_labels(projected_predictions):
    (row,) = projected_predictions.iter_entries()
    scores = _csv_scores(row)

    assert float(scores["Accuracy"]) == pytest.approx(0.75)
    assert float(scores["AUC"]) == pytest.approx(1.0)


def test_repetition_display_aggregation_restores_noncontiguous_class_ids(projected_predictions):
    aggregated = projected_predictions.top(
        1,
        rank_partition="test",
        display_partition="test",
        display_metrics=["accuracy"],
        by_repetition="specimen",
    )[0]

    assert aggregated["aggregated"]
    np.testing.assert_array_equal(aggregated["y_true"], [3, 7, 7])
    np.testing.assert_array_equal(aggregated["y_pred"], [3, 7, 3])
    assert aggregated["accuracy"] == pytest.approx(2 / 3)


def test_vote_projection_keeps_original_order_for_repetition_groups(project_predictions):
    predictions = project_predictions((3, 2, 1, 0))
    (row,) = predictions.iter_entries()
    aggregated = predictions.top(
        1,
        rank_partition="test",
        display_partition="test",
        display_metrics=["accuracy"],
        by_repetition="specimen",
    )[0]

    assert aggregated["accuracy"] == pytest.approx(2 / 3)
    assert row["sample_indices"] == [3, 2, 1, 0]
    np.testing.assert_array_equal(row["y_true"], [7, 7, 3, 3])
    np.testing.assert_array_equal(row["y_pred"], [3, 7, 3, 3])
    np.testing.assert_array_equal(row["y_proba"][:, 1], [0.4, 0.9, 0.2, 0.1])
    wire_ids = ["heldout-d", "heldout-c", "heldout-b", "heldout-a"]
    assert row["metadata"]["physical_sample_id"] == wire_ids
    assert row["metadata"]["specimen"] == ["c", "b", "a", "a"]
    assert row["result_metadata"]["classification_evidence"]["sample_ids"] == wire_ids


def test_vote_projection_refuses_mismatched_entry_identities(project_predictions):
    with pytest.raises(ValueError, match="identit"):
        project_predictions(sample_indices=[0, 1, 2, 99])


@pytest.mark.parametrize("fold_id", ["avg", "w_avg"])
def test_ensemble_projection_keeps_the_native_subset_in_order(project_predictions, fold_id):
    predictions = project_predictions((3, 1), fold_id=fold_id)
    (row,) = predictions.iter_entries(fold_id=fold_id)

    assert row["sample_indices"] == [3, 1]
    np.testing.assert_array_equal(row["y_true"], [7, 3])
    np.testing.assert_allclose(row["y_proba"][:, 1], [0.4, 0.2])
    assert row["metadata"]["specimen"] == ["c", "a"]
    assert row["result_metadata"]["classification_evidence"]["sample_ids"] == ["heldout-d", "heldout-b"]


@pytest.mark.parametrize("consumer", ["display", "csv"])
def test_unscored_auc_is_unavailable_without_probabilities(projected_predictions, consumer):
    (row,) = projected_predictions.iter_entries()
    row["y_proba"] = None

    if consumer == "display":
        assert _display_scores(projected_predictions).get("roc_auc") is None
    else:
        assert _csv_scores(row).get("AUC") in (None, "")


def test_persisted_auc_still_displays_without_probability_arrays(projected_predictions):
    (row,) = projected_predictions.iter_entries()
    row["y_proba"] = None
    row["scores"]["test"]["roc_auc"] = 0.875

    assert _display_scores(projected_predictions)["roc_auc"] == pytest.approx(0.875)
    assert float(_csv_scores(row)["AUC"]) == pytest.approx(0.875)


def test_public_prediction_result_uses_real_probabilities_in_all_views(projected_predictions):
    from nirs4all.data.predictions import PredictionResult

    (row,) = projected_predictions.iter_entries()
    single = PredictionResult(row)
    partitioned = PredictionResult(train=None, val=None, test=row, task_type=row["task_type"])
    for names in (["accuracy", "roc_auc"], None):
        for scores in (single.eval_score(names), partitioned.eval_score(names)["test"]):
            assert scores["accuracy"] == pytest.approx(0.75)
            assert scores["roc_auc"] == pytest.approx(1.0)


def test_hard_labels_alone_do_not_report_an_auc(projected_predictions):
    from nirs4all.core.metrics import eval_multi
    from nirs4all.data.predictions import PredictionResult

    (row,) = projected_predictions.iter_entries()
    result = PredictionResult({**row, "y_proba": None})
    assert result.eval_score(["accuracy", "roc_auc"]) == {"accuracy": 0.75, "roc_auc": None}
    assert "roc_auc" not in result.eval_score()
    assert "roc_auc" not in eval_multi(row["y_true"], row["y_pred"], row["task_type"])


def test_multiclass_partition_with_two_labels_keeps_macro_specificity():
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="d", model_name="three-class", fold_id=0, partition="val",
        metric="accuracy", task_type="multiclass_classification", val_score=0.75,
        y_true=np.array([0, 0, 1, 1]), y_pred=np.array([0, 1, 1, 1]),
    )
    row = predictions.top(1, rank_metric="specificity", display_partition="val", display_metrics=["specificity"])[0]
    assert row["rank_score"] == pytest.approx(0.75)
    assert row["specificity"] == pytest.approx(0.75)
    assert row.eval_score(["specificity"])["specificity"] == pytest.approx(0.75)
