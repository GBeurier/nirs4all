"""Regression tests for classification evidence consumed by SDK reports."""

import csv
from io import StringIO

import numpy as np
import pytest
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.result import _scores_to_run_result
from nirs4all.pipeline.dagml.run_paths import _attach_repetition_prediction_context
from nirs4all.visualization.reports import TabReportManager


@pytest.fixture
def project_predictions():
    # Ten calibration rows per feature location yield four distinct scores.
    features = np.arange(4).reshape(-1, 1)
    target = np.concatenate([[3] * (10 - positive) + [7] * positive for positive in (1, 2, 9, 4)])
    classifier = KNeighborsClassifier(n_neighbors=10).fit(np.repeat(features, 10, axis=0), target)
    truth = np.array([3, 3, 7, 7])
    prediction = classifier.predict(features)
    probabilities = classifier.predict_proba(features)
    np.testing.assert_array_equal(classifier.classes_, [3, 7])
    validation_features, validation_truth = np.array([[-1], [4]]), np.array([3, 7])
    validation_accuracy = accuracy_score(validation_truth, classifier.predict(validation_features))
    data = SpectroDataset("classification-evidence")
    data.add_samples(np.vstack([features, validation_features]), {"partition": ["test"] * 4 + ["train"] * 2})
    data.add_targets(np.concatenate([truth, validation_truth]))
    data.add_metadata(np.array(["a", "a", "b", "c", "e", "f"])[:, None], headers=["specimen"])
    data.set_repetition("specimen")
    data.set_aggregate_method("vote")
    wire_ids = ["heldout-a", "heldout-b", "heldout-c", "heldout-d", "validation-e", "validation-f"]
    identity = mint_identity(data, sample_ids=wire_ids)

    def report(partition, fold_id, accuracy):
        return {
            "producer_node": "knn", "variant_id": "variant:base", "partition": partition, "fold_id": fold_id,
            "level": "sample", "metrics": {"accuracy": accuracy},
        }

    def project(order=(0, 1, 2, 3), *, bad_axis=None, fold_id="final"):
        points = np.asarray(order)
        score_fold = None if fold_id == "final" else fold_id
        scope = {"producer_node": "knn", "partition": "test", "fold_id": score_fold}
        point_ids = [identity.to_wire(int(index)) for index in points]
        units = [{"level": "sample", "id": sample_id} for sample_id in point_ids]
        block = {**scope, "values": prediction[points, None].tolist(), "target_names": ["y"]}

        # Direct probability rows are in storage order with reversed columns.
        # DAG emits reduced rows and distributions on the same ordered axes.
        evidence_order = np.sort(points) if fold_id == "final" else points
        class_order = slice(None, None, -1) if fold_id == "final" else slice(None)
        evidence_ids = [identity.to_wire(int(index)) for index in evidence_order]
        classes = classifier.classes_[class_order].tolist()
        if bad_axis == "duplicate_sample":
            evidence_ids[-1] = evidence_ids[0]
        elif bad_axis == "substituted_sample":
            evidence_ids[-1] = identity.to_wire(4)
        elif bad_axis == "duplicate_class":
            classes[-1] = classes[0]

        frame = {
            "regression_targets": [{"unit_ids": units, "level": "sample", "values": truth[points, None].tolist(), "target_names": ["y"]}],
            "classification_probabilities": [{
                **scope, "sample_ids": evidence_ids, "class_labels": classes, "point_is_class_label": True,
                "values": probabilities[evidence_order, class_order].tolist(),
            }],
        }
        reports = [
            report("validation", "fold0", validation_accuracy),
            report("test", score_fold, accuracy_score(truth[points], prediction[points])),
        ]
        if fold_id == "final":
            frame["predictions"] = [{**block, "sample_ids": point_ids}]
        else:
            # Feed the exact reduced scope. The consumer must join the subset
            # as supplied without trying to reconstruct an ensemble.
            frame["aggregated_predictions"] = [{**block, "unit_ids": units, "level": "sample"}]
            reports.append(report("validation", "avg", validation_accuracy))
        result = _scores_to_run_result(
            {"reports": reports},
            data.name,
            type(classifier).__name__,
            metric="accuracy",
            task_type="binary_classification",
            producer="knn",
            results=[frame],
            identity=identity,
        )
        _attach_repetition_prediction_context(result, data)
        return result.predictions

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
        "result_metadata": {"class_labels": [3, 7, 10]},
        "val_score": 0.8,
    }
    pooled, fold_mean = TabReportManager._validation_report({("0", "val"): row}, "roc_auc", "multiclass_classification")
    assert pooled == pytest.approx(1.0)
    assert fold_mean == pytest.approx(0.8)


def _test_row(predictions, fold_id="final"):
    (row,) = [row for row in predictions.iter_entries(fold_id=fold_id) if row["partition"] == "test"]
    return row


def _display_scores(predictions):
    return predictions.top(1, rank_partition="test", display_partition="test", display_metrics=["accuracy", "roc_auc"])[0]


def _csv_scores(row):
    _, contents = TabReportManager.generate_best_score_tab_report({"test": row})
    return next(csv.DictReader(StringIO(contents)))


def test_native_classification_projection_supplies_probabilities_to_public_display(projected_predictions):
    row = _test_row(projected_predictions)
    assert row["result_metadata"]["class_labels"] == [3, 7]
    np.testing.assert_array_equal(row["y_proba"], [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.6, 0.4]])

    displayed = _display_scores(projected_predictions)
    assert displayed["accuracy"] == pytest.approx(0.75)
    assert displayed["roc_auc"] == pytest.approx(1.0)


def test_partition_csv_scores_auc_from_probabilities_and_accuracy_from_labels(projected_predictions):
    row = _test_row(projected_predictions)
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


def test_classification_projection_follows_the_dataset_order_for_repetition_groups(project_predictions):
    """The engine gives rows 3, 2, 1, 0. Each label and probability moves with its sample."""
    predictions = project_predictions((3, 2, 1, 0))
    row = _test_row(predictions)
    aggregated = predictions.top(
        1,
        rank_partition="test",
        display_partition="test",
        display_metrics=["accuracy"],
        by_repetition="specimen",
    )[0]

    assert aggregated["accuracy"] == pytest.approx(2 / 3)
    assert row["sample_indices"] == [0, 1, 2, 3]
    np.testing.assert_array_equal(row["y_true"], [3, 3, 7, 7])
    np.testing.assert_array_equal(row["y_pred"], [3, 3, 7, 3])
    np.testing.assert_array_equal(row["y_proba"][:, 1], [0.1, 0.2, 0.9, 0.4])
    wire_ids = ["heldout-a", "heldout-b", "heldout-c", "heldout-d"]
    assert row["metadata"]["physical_sample_id"] == wire_ids
    assert row["metadata"]["specimen"] == ["a", "a", "b", "c"]


@pytest.mark.parametrize("bad_axis", ["duplicate_sample", "substituted_sample", "duplicate_class"])
def test_classification_projection_refuses_invalid_axes(project_predictions, bad_axis):
    with pytest.raises(ValueError, match="exact sample and class axes"):
        project_predictions(bad_axis=bad_axis)


@pytest.mark.parametrize("fold_id", ["avg", "w_avg"])
def test_ensemble_projection_keeps_the_native_subset_in_dataset_order(project_predictions, fold_id):
    predictions = project_predictions((3, 1), fold_id=fold_id)
    row = _test_row(predictions, fold_id)

    assert row["sample_indices"] == [1, 3]
    np.testing.assert_array_equal(row["y_true"], [3, 7])
    np.testing.assert_array_equal(row["y_pred"], [3, 3])
    assert row["result_metadata"]["class_labels"] == [3, 7]
    assert row["scores"]["test"]["accuracy"] == 0.5
    np.testing.assert_allclose(row["y_proba"][:, 1], [0.2, 0.4])
    assert row["metadata"]["specimen"] == ["a", "c"]
    assert row["metadata"]["physical_sample_id"] == ["heldout-b", "heldout-d"]


@pytest.mark.parametrize("consumer", ["display", "csv"])
def test_unscored_auc_is_unavailable_without_probabilities(projected_predictions, consumer):
    row = _test_row(projected_predictions)
    row["y_proba"] = None

    if consumer == "display":
        assert _display_scores(projected_predictions).get("roc_auc") is None
    else:
        assert _csv_scores(row).get("AUC") in (None, "")


def test_persisted_auc_still_displays_without_probability_arrays(projected_predictions):
    row = _test_row(projected_predictions)
    row["y_proba"] = None
    row["scores"]["test"]["roc_auc"] = 0.875

    assert _display_scores(projected_predictions)["roc_auc"] == pytest.approx(0.875)
    assert float(_csv_scores(row)["AUC"]) == pytest.approx(0.875)


def test_public_prediction_result_uses_real_probabilities_in_all_views(projected_predictions):
    from nirs4all.data.predictions import PredictionResult

    row = _test_row(projected_predictions)
    single = PredictionResult(row)
    partitioned = PredictionResult(train=None, val=None, test=row, task_type=row["task_type"])
    for names in (["accuracy", "roc_auc"], None):
        for scores in (single.eval_score(names), partitioned.eval_score(names)["test"]):
            assert scores["accuracy"] == pytest.approx(0.75)
            assert scores["roc_auc"] == pytest.approx(1.0)


def test_hard_labels_alone_do_not_report_an_auc(projected_predictions):
    from nirs4all.core.metrics import eval_multi
    from nirs4all.data.predictions import PredictionResult

    row = _test_row(projected_predictions)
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
