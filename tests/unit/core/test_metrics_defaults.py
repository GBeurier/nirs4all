"""Tests for metrics defaults and new metrics."""

import numpy as np
import pytest

from nirs4all.controllers.models.components.score_calculator import ScoreCalculator
from nirs4all.core import metrics as evaluator
from nirs4all.core.metrics import HIGHER_IS_BETTER_METRICS, infer_ascending, is_higher_better
from nirs4all.core.task_type import TaskType


@pytest.mark.parametrize("labels, predictions, task_type", [
    (["Tauro", "Renzo", "Tauro"], ["Tauro", "Renzo", "Renzo"], "binary_classification"),
    (["Tauro", "Renzo", "Torino"], ["Tauro", "Renzo", "Renzo"], "multiclass_classification"),
])
def test_public_class_label_metrics_preserve_string_identities(labels, predictions, task_type):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    scores = evaluator.eval_multi(np.asarray(labels), np.asarray(predictions), task_type)
    assert scores["accuracy"] == pytest.approx(accuracy_score(labels, predictions))
    assert scores["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(labels, predictions))
    assert scores["f1"] == pytest.approx(f1_score(labels, predictions, average="weighted"))


def test_binary_numeric_probabilities_keep_threshold_behavior():
    scores = evaluator.eval_multi(np.asarray([0, 1, 0, 1]), np.asarray([0.1, 0.9, 0.2, 0.8]), "binary_classification")
    assert scores["accuracy"] == 1
    assert scores["roc_auc"] == 1


class TestMetricsDefaults:
    """Test suite for metrics defaults."""

    def test_get_default_metrics_regression(self):
        """Test default metrics list for regression."""
        defaults = evaluator.get_default_metrics("regression")
        expected = ['r2', 'rmse', 'mse', 'sep', 'mae', 'rpd', 'bias', 'consistency', 'nrmse', 'nmse', 'nmae', 'pearson_r', 'spearman_r']
        assert set(defaults) == set(expected)

    def test_get_default_metrics_classification(self):
        """Test default metrics list for classification."""
        defaults = evaluator.get_default_metrics("multiclass_classification")
        expected = ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision', 'recall', 'balanced_recall', 'f1', 'specificity']
        assert set(defaults) == set(expected)

    def test_get_default_metrics_binary(self):
        """Test default metrics list for binary classification."""
        defaults = evaluator.get_default_metrics("binary_classification")
        expected = ['accuracy', 'balanced_accuracy', 'precision', 'balanced_precision', 'recall', 'balanced_recall', 'f1', 'specificity', 'roc_auc', 'jaccard']
        assert set(defaults) == set(expected)

    def test_new_metrics_calculation(self):
        """Test calculation of new metrics."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.1, 4.9])

        # RMSE approx 0.1
        # Range = 4.0
        # Mean = 3.0
        # Std = 1.414

        # NRMSE = RMSE / Range = 0.1 / 4.0 = 0.025
        nrmse = evaluator.eval(y_true, y_pred, "nrmse")
        assert 0.02 < nrmse < 0.03

        # Consistency = 1 - (RMSE / Std)
        consistency = evaluator.eval(y_true, y_pred, "consistency")
        assert 0.9 < consistency < 1.0

        # Bias = mean(y_pred - y_true)
        bias = evaluator.eval(y_true, y_pred, "bias")
        assert abs(bias) < 0.1

    def test_eval_list(self):
        """Test eval_list returns correct number of metrics."""
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.1, 2.1])
        metrics = ["rmse", "mae", "r2"]

        scores = evaluator.eval_list(y_true, y_pred, metrics)
        assert len(scores) == 3
        assert all(isinstance(s, float) for s in scores)


@pytest.mark.parametrize("label", [0, 1])
def test_binary_report_accepts_probabilities_of_rows_from_one_class(label: int) -> None:
    truth = np.full(6, label)
    positive = np.array([0.1, 0.2, 0.6, 0.7, 0.4, 0.9])
    expected = np.mean((positive > 0.5) == label)
    for scores in (positive, np.column_stack([1 - positive, positive])):
        report = evaluator.eval_multi(truth, scores, "binary_classification")
        assert report["accuracy"] == pytest.approx(expected)
        assert np.isnan(report["roc_auc"])


def test_singleton_prediction_report_preserves_defined_scores() -> None:
    truth = np.array([[1.0, 3.0]])
    predicted = np.array([[1.25, 3.25]])
    report = evaluator.prediction_scores(truth, predicted, ["rmse", "r2", "r2_score", "mae"])
    assert report == {"rmse": 0.25, "r2": None, "r2_score": None, "mae": 0.25}
    assert np.isnan(evaluator.eval(truth, predicted, "r2"))


@pytest.mark.parametrize("value", [2.0, 39.1])
def test_r2_is_undefined_for_a_constant_truth(value: float) -> None:
    """The rounded mean of ten times 39.1 is not 39.1, and gave an R2 of -5e27."""
    truth = np.full(10, value)
    for predicted in (truth, truth + 0.5):
        report = evaluator.prediction_scores(truth, predicted, ["rmse", "r2"])
        assert report == {"rmse": pytest.approx(predicted[0] - value), "r2": None}
        assert np.isnan(evaluator.eval(truth, predicted, "r2"))
        assert np.isnan(evaluator.eval_multi(truth, predicted, "regression")["r2"])
    two_targets = np.column_stack([truth, np.arange(10.0)])
    assert evaluator.prediction_scores(two_targets, two_targets, ["r2"]) == {"r2": None}


def test_multi_target_regression_metrics_average_per_target() -> None:
    y_true = np.asarray([[0.0, 100.0], [1.0, 110.0], [2.0, 120.0], [3.0, 130.0]])
    y_pred = np.asarray([[0.0, 110.0], [1.0, 120.0], [2.0, 130.0], [3.0, 140.0]])

    assert evaluator.eval(y_true, y_pred, "rmse") == pytest.approx(5.0)
    assert evaluator.eval(y_true, y_pred, "r2") == pytest.approx(0.6)
    scores = evaluator.eval_multi(y_true, y_pred, "regression")
    assert scores["rmse"] == pytest.approx(5.0)
    assert scores["r2"] == pytest.approx(0.6)

    partitions = {"train": y_true, "val": y_true, "test": y_true}
    predictions = {"train": y_pred, "val": y_pred, "test": y_pred}
    assert ScoreCalculator().calculate(partitions, predictions, TaskType.REGRESSION).val == pytest.approx(5.0)


def test_multi_target_regression_rejects_missing_prediction_columns() -> None:
    y_true = np.ones((4, 3))
    y_pred = np.ones((4, 1))

    with pytest.raises(ValueError, match="Target shape mismatch"):
        evaluator.eval(y_true, y_pred, "rmse")


class TestMetricDirection:
    """Tests for the centralized metric direction functions."""

    @pytest.mark.parametrize("metric", [
        "rmse", "mse", "mae", "mape", "log_loss", "nrmse", "nmse", "nmae",
        "bias", "sep", "hamming_loss",
    ])
    def test_lower_is_better_metrics(self, metric):
        assert is_higher_better(metric) is False
        assert infer_ascending(metric) is True

    @pytest.mark.parametrize("metric", [
        "r2", "accuracy", "balanced_accuracy", "f1", "precision", "recall",
        "auc", "roc_auc", "kappa", "cohen_kappa", "rpd", "rpiq",
        "specificity", "matthews_corrcoef", "mcc", "jaccard",
        "f1_micro", "f1_macro", "precision_micro", "recall_macro",
        "explained_variance", "pearson_r", "spearman_r", "consistency",
    ])
    def test_higher_is_better_metrics(self, metric):
        assert is_higher_better(metric) is True
        assert infer_ascending(metric) is False

    def test_case_insensitive(self):
        assert is_higher_better("R2") is True
        assert is_higher_better("RMSE") is False
        assert infer_ascending("Balanced_Accuracy") is False

    def test_unknown_metric_defaults_to_lower_is_better(self):
        assert is_higher_better("unknown_metric") is False
        assert infer_ascending("unknown_metric") is True

    def test_metric_metadata_consistency(self):
        """Ensure METRIC_METADATA in pipeline/run.py is consistent with centralized direction."""
        from nirs4all.pipeline.run import METRIC_METADATA

        for metric_name, meta in METRIC_METADATA.items():
            if metric_name == "default":
                continue
            assert is_higher_better(metric_name) == meta["higher_is_better"], (
                f"Mismatch for '{metric_name}': is_higher_better={is_higher_better(metric_name)} "
                f"but METRIC_METADATA says higher_is_better={meta['higher_is_better']}"
            )


def test_jaccard_score_alias_uses_same_ranking_direction():
    assert is_higher_better("jaccard_score")
    assert infer_ascending("jaccard_score") == infer_ascending("jaccard")


def test_regression_descriptive_population_sep_and_range_normalization() -> None:
    truth = np.array([2.0, 3.0, 6.0, 9.0])
    prediction = np.array([[4.0], [2.0], [6.0], [12.0]])
    # Residuals are 2, -1, 0, 3. SSE is 14 and centred SSE is 10.
    # The target mean is 5, range is 7, and centred sum of squares is 30.
    rmse = np.sqrt(14.0 / 4.0)
    expected = {
        "SEP": np.sqrt(10.0 / 4.0),
        "rpd": np.sqrt(30.0 / 10.0),
        "nrmse": rmse / 7.0,
        "nmse": 14.0 / 30.0,
        "nmae": 1.5 / 7.0,
        "consistency": 1.0 - np.sqrt(14.0 / 30.0),
        "root_mean_squared_error": rmse,
        "median_absolute_error": 1.5,
    }
    scores = evaluator.eval(truth, prediction, list(expected))
    assert list(scores) == list(expected)
    assert all(isinstance(value, float) for value in scores.values())
    assert scores == pytest.approx(expected)


def test_regression_signed_correlations_with_unequal_ties() -> None:
    truth = np.array([1.0, 2.0, 2.0, 4.0, 6.0])
    prediction = np.array([8.0, 4.0, 5.0, 4.0, 1.0])
    # The centred average ranks have dot product -8.75 and squared norms 9.5.
    scores = evaluator.eval_multi(truth, prediction, "regression")
    assert scores["pearson_r"] == pytest.approx(np.corrcoef(truth, prediction)[0, 1])
    assert scores["spearman_r"] == pytest.approx(-35.0 / 38.0)


def test_regression_multi_target_descriptive_metrics_average_after_normalizing() -> None:
    truth = np.array([[2.0, 100.0], [3.0, 120.0], [6.0, 170.0], [9.0, 210.0]])
    prediction = truth + np.array([[2.0, 0.0], [-1.0, 8.0], [0.0, 0.0], [3.0, 0.0]])
    # The targets have residual SSEs 14 and 64, ranges 7 and 110,
    # and population residual variances 2.5 and 12.
    scores = evaluator.eval(truth, prediction, ["nrmse", "nmae", "sep"])
    assert scores == pytest.approx({
        "nrmse": (np.sqrt(14.0 / 4.0) / 7.0 + 4.0 / 110.0) / 2.0,
        "nmae": (1.5 / 7.0 + 2.0 / 110.0) / 2.0,
        "sep": (np.sqrt(2.5) + np.sqrt(12.0)) / 2.0,
    })


def test_regression_metric_entrypoints_preserve_failure_contracts() -> None:
    truth = np.array([1.0, 3.0, 6.0])
    prediction = np.array([2.0, 3.0, 8.0])
    assert evaluator.eval_list(truth, prediction, ["mae", "unknown_metric", "max_error"]) == [1.0, None, 2.0]
    with pytest.raises(ValueError, match="Unsupported metric: unknown_metric"):
        evaluator.eval(truth, prediction, ["mae", "unknown_metric"])
    with pytest.raises(ValueError, match="Length mismatch"):
        evaluator.eval(truth, prediction[:-1], "mae")
    truth[1] = np.nan
    with pytest.raises(ValueError, match="Error calculating mae"):
        evaluator.eval(truth, prediction, "mae")


def test_classification_entrypoints_distinguish_weighted_observed_and_union_averages() -> None:
    from sklearn import metrics as reference

    truth = np.array([3, 10, 3, 3, 91, 3, 10, 3, 10, 3])
    prediction = np.array([3, 10, 3, 10, 10, 7, 10, 3, 3, 3])
    expected = {
        "accuracy": reference.accuracy_score(truth, prediction),
        "balanced_accuracy": 4 / 9,
        "precision": reference.precision_score(truth, prediction, average="weighted", zero_division=0),
        "recall": reference.recall_score(truth, prediction, average="weighted", zero_division=0),
        "f1": reference.f1_score(truth, prediction, average="weighted", zero_division=0),
        "balanced_precision": reference.precision_score(truth, prediction, average="macro", zero_division=0),
        "balanced_recall": 1 / 3,
        "specificity": (3 / 4 + 9 / 10 + 5 / 7 + 1) / 4,
        "hamming_loss": reference.hamming_loss(truth, prediction),
        "matthews_corrcoef": reference.matthews_corrcoef(truth, prediction),
        "cohen_kappa": reference.cohen_kappa_score(truth, prediction),
        "jaccard": reference.jaccard_score(truth, prediction, average="weighted", zero_division=0),
    }
    names = list(expected)
    scores = evaluator.eval(truth, prediction, names)
    assert list(scores) == names
    assert scores == pytest.approx(expected)
    requested = ["balanced_recall", "hamming_loss", "missing_metric", "balanced_accuracy", "balanced_recall"]
    listed = evaluator.eval_list(truth, prediction, requested)
    assert listed[2] is None
    assert [listed[i] for i in (0, 1, 3, 4)] == pytest.approx([1 / 3, 0.4, 4 / 9, 1 / 3])
    with pytest.raises(ValueError, match="Unsupported metric: missing_metric"):
        evaluator.eval(truth, prediction, ["f1", "missing_metric"])

    all_scores = evaluator.eval_multi(truth[:, None], prediction[:, None], "multiclass_classification")
    assert {name: all_scores[name] for name in names} == pytest.approx(expected)
    assert all_scores["recall_macro"] == pytest.approx(1 / 3)
    assert all_scores["f1_micro"] == pytest.approx(expected["accuracy"])
    assert "roc_auc" not in all_scores  # This is a label vector, not a multiclass score matrix.


def test_binary_specificity_uses_the_union_when_predictions_include_a_third_label() -> None:
    truth = np.array([3, 3, 3, 3, 10, 10])
    prediction = np.array([3, 3, 7, 10, 10, 10])
    expected = (1 + 5 / 6 + 3 / 4) / 3

    assert evaluator.eval(truth, prediction, "specificity") == pytest.approx(expected)
    assert evaluator.eval_list(truth, prediction, ["specificity"]) == pytest.approx([expected])
    scores = evaluator.eval_multi(truth, prediction, "binary_classification")
    assert scores["specificity"] == pytest.approx(expected)
    assert scores["balanced_accuracy"] == pytest.approx(3 / 4)
    assert scores["balanced_recall"] == pytest.approx(1 / 2)


@pytest.mark.parametrize(
    ("alias", "metric"),
    [("F1_SCORE", "f1"), ("MCC", "matthews_corrcoef"), ("JACCARD_SCORE", "jaccard"), ("KAPPA", "cohen_kappa")],
)
def test_classification_aliases_preserve_value_and_direction(alias: str, metric: str) -> None:
    truth = np.array([3, 3, 3, 3, 10, 10])
    prediction = np.array([3, 10, 3, 3, 10, 3], dtype=float)
    expected = evaluator.eval(truth, prediction, metric)

    assert evaluator.eval(truth, prediction, alias) == pytest.approx(expected)
    assert evaluator.eval_list(truth, prediction, [alias, metric]) == pytest.approx([expected, expected])
    assert is_higher_better(alias) and is_higher_better(metric)
    assert not infer_ascending(alias)


def test_binary_probability_entrypoints_keep_raw_scores_and_strict_threshold() -> None:
    from sklearn import metrics as reference

    truth = np.array([0, 1, 1, 0, 1, 0])
    probability = np.array([0.50, 0.50, 0.20, 0.49, 0.80, 0.95])
    hard = np.array([0, 0, 0, 0, 1, 1])
    auc = reference.roc_auc_score(truth, probability)
    accuracy = reference.accuracy_score(truth, hard)
    loss = reference.log_loss(truth, probability)

    assert auc != reference.roc_auc_score(truth, hard)
    assert evaluator.eval(truth, probability, ["accuracy", "AUC", "log_loss"]) == pytest.approx(
        {"accuracy": accuracy, "AUC": auc, "log_loss": loss}
    )
    assert evaluator.eval_list(truth, probability, ["log_loss", "accuracy", "roc_auc"]) == pytest.approx([loss, accuracy, auc])
    scores = evaluator.eval_multi(truth[:, None], probability[:, None], "BINARY_CLASSIFICATION")
    assert scores["accuracy"] == pytest.approx(accuracy)
    assert scores["roc_auc"] == pytest.approx(auc)
    assert scores["specificity"] == pytest.approx(2 / 3)
    assert is_higher_better("AUC") and not infer_ascending("AUC")
    assert not is_higher_better("LOG_LOSS") and infer_ascending("LOG_LOSS")


@pytest.mark.parametrize(
    ("task", "classes", "truth", "probabilities", "observed_probabilities", "accuracy"),
    [
        pytest.param(
            "binary_classification",
            ["vert", "noir"],
            ["vert", "noir", "noir", "vert"],
            [[0.50, 0.50], [0.40, 0.60], [0.10, 0.90], [0.80, 0.20]],
            [0.50, 0.60, 0.90, 0.80],
            1.0,
            id="binary",
        ),
        pytest.param(
            "multiclass_classification",
            ["vert", "noir", "ambré"],
            ["ambré", "vert", "noir", "ambré", "vert", "noir"],
            [
                [0.10, 0.20, 0.70],
                [0.60, 0.30, 0.10],
                [0.10, 0.80, 0.10],
                [0.20, 0.10, 0.70],
                [0.35, 0.50, 0.15],
                [0.20, 0.70, 0.10],
            ],
            [0.70, 0.60, 0.80, 0.70, 0.35, 0.70],
            5 / 6,
            id="multiclass",
        ),
    ],
)
def test_probability_entrypoints_use_explicit_text_column_order(
    task, classes, truth, probabilities, observed_probabilities, accuracy
) -> None:
    labels = np.asarray(truth)
    scores = np.asarray(probabilities)
    loss = -np.log(observed_probabilities).mean()

    assert evaluator.eval(labels, scores, ["accuracy", "log_loss"], class_labels=classes) == pytest.approx(
        {"accuracy": accuracy, "log_loss": loss}
    )
    assert evaluator.eval_list(labels, scores, ["log_loss", "accuracy"], class_labels=classes) == pytest.approx(
        [loss, accuracy]
    )
    assert evaluator.eval_multi(labels, scores, task, class_labels=classes)["accuracy"] == pytest.approx(accuracy)


def test_explicit_binary_vocabulary_keeps_endpoint_probabilities_and_undefined_auc() -> None:
    truth = np.ones(4, dtype=int)
    probability = np.array([0.0, 1.0, 1.0, 1.0])

    assert np.isnan(evaluator.eval(truth, probability, "roc_auc", class_labels=[0, 1]))
    accuracy, auc = evaluator.eval_list(truth, probability, ["accuracy", "roc_auc"], class_labels=[0, 1])
    assert accuracy == pytest.approx(3 / 4)
    assert np.isnan(auc)
    scores = evaluator.eval_multi(truth, probability, "binary_classification", class_labels=[0, 1])
    assert scores["accuracy"] == pytest.approx(3 / 4)
    assert np.isnan(scores["roc_auc"])


def test_multiclass_hard_labels_with_a_predicted_only_class_omit_auc() -> None:
    truth = np.array([3, 3, 3, 3, 10, 10])
    prediction = np.array([3, 3, 7, 10, 10, 10])

    scores = evaluator.eval_multi(truth, prediction, "multiclass_classification")
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert "roc_auc" not in scores


def test_multiclass_task_uses_macro_specificity_with_two_labels() -> None:
    truth = np.array([3, 3, 3, 3, 10, 10])
    prediction = np.array([3, 10, 3, 3, 10, 3])

    binary = evaluator.eval_multi(truth, prediction, "binary_classification")
    multiclass = evaluator.eval_multi(truth, prediction, "multiclass_classification")
    assert binary["specificity"] == pytest.approx(3 / 4)
    assert multiclass["specificity"] == pytest.approx((3 / 4 + 1 / 2) / 2)


def test_probability_vector_accepts_noncontiguous_integer_vocabulary() -> None:
    truth = np.array([41, 7, 41, 7])
    probability_of_seven = np.array([0.10, 0.90, 0.20, 0.80])

    assert evaluator.eval_list(
        truth, probability_of_seven, ["accuracy", "roc_auc"], class_labels=[41, 7]
    ) == pytest.approx([1.0, 1.0])


def test_binary_specificity_uses_explicit_hard_label_order() -> None:
    truth = np.array(["vert", "vert", "vert", "vert", "noir", "noir"])
    prediction = np.array(["vert", "noir", "vert", "vert", "noir", "vert"])

    assert evaluator.eval(truth, prediction, "specificity", class_labels=["vert", "noir"]) == pytest.approx(3 / 4)
    assert evaluator.eval(truth, prediction, "specificity", class_labels=["noir", "vert"]) == pytest.approx(1 / 2)


def test_scalar_rmse_uses_methods_primitive_for_each_target(monkeypatch) -> None:
    from n4m.metrics import scoring

    primitive = scoring.rmse
    calls = []

    def observe_rmse(y_true, y_pred):
        calls.append((np.asarray(y_true).size, np.asarray(y_pred).size))
        return primitive(y_true, y_pred)

    monkeypatch.setattr(scoring, "rmse", observe_rmse)
    truth = np.array([[0.0, 100.0], [1.0, 110.0], [2.0, 120.0], [3.0, 130.0]])
    prediction = truth + [0.0, 10.0]

    assert evaluator.eval(truth, prediction, "rmse") == pytest.approx(5.0)
    assert calls == [(4, 4), (4, 4)]
