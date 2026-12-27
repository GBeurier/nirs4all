"""Cross-owner conformance through the public Core diagnostics facade."""

import importlib.util
import math

import n4a
import nirs4all_core
import pytest

pytestmark = pytest.mark.skipif(
    any(importlib.util.find_spec(package) is None for package in ("numpy", "n4m", "dag_ml")),
    reason="Optional NumPy, Methods and DAG-ML diagnostics dependencies required",
)


def test_diagnostics_are_reexported_by_n4a():
    assert n4a.regression_diagnostics is nirs4all_core.regression_diagnostics
    assert n4a.classification_diagnostics is nirs4all_core.classification_diagnostics


def test_regression_reduces_target_metrics_uniformly_and_preserves_signed_ties():
    # In the first target the rank-2 ties reverse with the two extreme ranks.
    truth = [[1, 100], [2, 200], [2, 300], [3, 400]]
    predicted = [[3, 110], [2, 220], [2, 330], [1, 440]]
    result = n4a.regression_diagnostics(truth, predicted)
    assert result == pytest.approx(
        {
            "bias": 12.5,
            "consistency": (-1 + 1 - math.sqrt(0.06)) / 2,
            "explained_variance": (-3 + 0.99) / 2,
            "mae": 13,
            "mape": (2 / 3 + 0.1) / 2,
            "max_error": 21,
            "median_ae": 13,
            "mse": 376,
            "nmae": (1 / 2 + 25 / 300) / 2,
            "nmse": (4 + 0.06) / 2,
            "nrmse": (math.sqrt(2) / 2 + math.sqrt(750) / 300) / 2,
            "pearson_r": 0,
            "r2": (-3 + 0.94) / 2,
            "rmse": (math.sqrt(2) + math.sqrt(750)) / 2,
            "rpd": (0.5 + 10) / 2,
            "sep": (math.sqrt(2) + math.sqrt(125)) / 2,
            "spearman_r": 0,
        },
        abs=1e-14,
    )
    reversed_ranks = n4a.regression_diagnostics([1, 2, 2, 3], [[3], [2], [2], [1]])
    assert reversed_ranks["spearman_r"] == pytest.approx(-1)
    assert reversed_ranks["pearson_r"] == pytest.approx(-1)


@pytest.mark.parametrize("predicted", [[2, 2, 2], [1, 2, 3]], ids=["exact", "imperfect"])
def test_regression_constant_target_keeps_undefined_metrics(predicted):
    result = n4a.regression_diagnostics([2, 2, 2], predicted)
    for name in ("pearson_r", "spearman_r"):
        assert math.isnan(result[name])
    for name in ("nmse", "nmae", "nrmse"):
        assert result[name] == math.inf
    assert result["consistency"] == 0
    assert result["r2"] == (predicted == [2, 2, 2])
    assert result["explained_variance"] == result["r2"]


@pytest.mark.parametrize("label_type", ["utf8", "signed-unsigned"])
def test_classification_hard_labels_preserve_order_and_exact_identities(label_type):
    import numpy as np

    if label_type == "utf8":
        low, high = "Thé vert n° 12", "抹茶"
        truth = np.array([low, low, high, high], dtype=object)
        predicted = [low, high, high, high]
    else:
        low, high = (1 << 63) - 2, (1 << 63) - 1
        truth = np.array([low, low, high, high], dtype=np.int64)
        predicted = np.array([low, high, high, high], dtype=np.uint64)
    result = n4a.classification_diagnostics(truth, predicted)
    # Confusion matrix in sorted class order is [[1, 1], [0, 2]].
    assert result == pytest.approx(
        {
            "accuracy": 3 / 4,
            "balanced_accuracy": 3 / 4,
            "cohen_kappa": 1 / 2,
            "f1": 11 / 15,
            "f1_macro": 11 / 15,
            "f1_micro": 3 / 4,
            "hamming_loss": 1 / 4,
            "jaccard": 7 / 12,
            "matthews_corrcoef": 1 / math.sqrt(3),
            "precision": 5 / 6,
            "precision_macro": 5 / 6,
            "precision_micro": 3 / 4,
            "recall": 3 / 4,
            "recall_macro": 3 / 4,
            "recall_micro": 3 / 4,
            "specificity": 1 / 2,
        }
    )


def test_classification_single_label_reports_undefined_kappa():
    result = n4a.classification_diagnostics(["thé", "thé"], ["thé", "thé"])
    assert result["accuracy"] == 1
    assert result["matthews_corrcoef"] == 0
    assert math.isnan(result["cohen_kappa"])


def test_probabilities_use_explicit_column_order_and_first_maximum():
    result = n4a.classification_diagnostics(
        ["vert", "noir", "noir", "vert"],
        [[0.5, 0.5], [0.4, 0.6], [0.1, 0.9], [0.8, 0.2]],
        prediction_kind="probabilities",
        class_labels=["vert", "noir"],
    )
    assert result["accuracy"] == 1
    assert result["roc_auc"] == 1
    assert result["log_loss"] == pytest.approx(-math.log(0.5 * 0.6 * 0.9 * 0.8) / 4)


def test_probability_vocabulary_keeps_an_unobserved_column():
    truth = ["noir", "vert", "noir", "vert"]
    probabilities = [[0.25, 0.25, 0.5], [0.5, 0.4, 0.1], [0.1, 0.2, 0.7], [0.3, 0.5, 0.2]]
    result = n4a.classification_diagnostics(
        truth,
        probabilities,
        prediction_kind="probabilities",
        class_labels=["autre", "vert", "noir"],
    )
    assert result["accuracy"] == 3 / 4
    assert result["balanced_accuracy"] == 3 / 4
    assert result["recall_macro"] == 1 / 2  # The predicted-only label adds a zero.
    assert result["log_loss"] == pytest.approx(-math.log(0.5 * 0.4 * 0.7 * 0.5) / 4)
    with pytest.raises(ValueError, match="vocabulary"):
        n4a.classification_diagnostics(truth, probabilities, prediction_kind="probabilities")


def test_raw_binary_scores_support_negative_values_and_half_credit_for_ties():
    result = n4a.classification_diagnostics(
        ["vert", "noir", "noir", "vert"],
        [-3.0, -1.0, -1.0, -1.0],
        prediction_kind="binary_scores",
        class_labels=["vert", "noir"],
    )
    # Each positive wins one pair and ties one pair with a negative.
    assert result == {"roc_auc": 3 / 4}


@pytest.mark.parametrize("role", ["regression", "classification"])
@pytest.mark.parametrize("operand", ["truth", "prediction"])
def test_masks_are_refused_before_array_conversion(role, operand):
    import numpy as np

    fn = getattr(n4a, f"{role}_diagnostics")
    observed = [1, 2, 2]
    masked = np.ma.array(observed, mask=[False, True, False])
    args = (masked, observed) if operand == "truth" else (observed, masked)
    with pytest.raises(ValueError, match="observed rows"):
        fn(*args)


@pytest.mark.parametrize("value", [0.25, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("operand", ["truth", "prediction"])
def test_hard_labels_refuse_continuous_or_nonfinite_values(value, operand):
    args = ([0, value], [0, 1]) if operand == "truth" else ([0, 1], [0, value])
    with pytest.raises(ValueError, match="finite integers or strings"):
        n4a.classification_diagnostics(*args)


@pytest.mark.parametrize("as_array", [False, True], ids=["list", "object-array"])
def test_classification_refuses_mixed_label_types_before_casting(as_array):
    import numpy as np

    labels = [1, "thé"]
    if as_array:
        labels = np.array(labels, dtype=object)
    with pytest.raises(ValueError, match="integers or strings|different types"):
        n4a.classification_diagnostics(labels, labels)


def test_classification_refuses_different_label_families():
    with pytest.raises(ValueError, match="different types"):
        n4a.classification_diagnostics([1, 2], ["1", "2"])


def test_classification_refuses_byte_labels_mixed_with_unicode():
    import numpy as np

    with pytest.raises(ValueError, match="integers or strings"):
        n4a.classification_diagnostics(np.array([b"a", b"b"]), np.array(["a", "b"]))


@pytest.mark.parametrize("as_array", [False, True], ids=["list", "object-array"])
def test_integral_float_labels_do_not_round_neighboring_integer_identities(as_array):
    import numpy as np

    low, high = 1 << 53, (1 << 53) + 1
    truth = [low, high, 0.0]
    predicted = [high, low, 0.0]
    if as_array:
        truth = np.array(truth, dtype=object)
        predicted = np.array(predicted, dtype=object)
    assert n4a.classification_diagnostics(truth, predicted)["accuracy"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("role", "truth", "predicted", "message"),
    [
        ("regression", [], [], "non-empty"),
        ("regression", [1, 2], [1], "Length mismatch"),
        ("regression", [[1, 2], [2, 3]], [1, 2], "Target shape mismatch"),
        ("regression", [1, 2], [[[1]], [[2]]], "vector or matrix"),
        ("classification", [1, 2], [1], "Length mismatch"),
        ("classification", [1, 2], [[1, 2], [2, 1]], "one class label"),
        ("classification", [[1, 2], [2, 1]], [1, 2], "one class label"),
    ],
)
def test_invalid_shapes_are_refused(role, truth, predicted, message):
    with pytest.raises(ValueError, match=message):
        getattr(n4a, f"{role}_diagnostics")(truth, predicted)


@pytest.mark.parametrize(
    ("kind", "predicted", "message"),
    [
        ("probabilities", [[0.4, 0.4], [0.3, 0.7]], "sum to 1"),
        ("probabilities", [[-0.1, 1.1], [0.3, 0.7]], "finite and in"),
        ("probabilities", [[math.nan, math.nan], [0.3, 0.7]], "finite and in"),
        ("binary_scores", [[0.4, 0.6], [0.3, 0.7]], "one column"),
        ("binary_scores", [0, -math.inf], "NaN or Inf"),
    ],
)
def test_scores_refuse_invalid_numeric_contracts(kind, predicted, message):
    from n4m import N4MError

    with pytest.raises((ValueError, N4MError), match=message):
        n4a.classification_diagnostics(["a", "b"], predicted, prediction_kind=kind)


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_regression_refuses_nonfinite_values(invalid):
    from n4m import N4MError

    with pytest.raises((ValueError, N4MError)):
        n4a.regression_diagnostics([1, 2], [1, invalid])


def test_multioutput_classification_is_the_mean_of_the_targets():
    truth = [["a", "b"], ["b", "b"], ["a", "b"]]
    labels = [["a", "b"], ["a", "a"], ["a", "b"]]
    report = n4a.classification_diagnostics(truth, labels)
    assert report["accuracy"] == pytest.approx(4 / 6)
    # Recalls: 1 and 0 in the first target, 2/3 in the second, whose rows hold one class.
    # All cells together would give 3/4.
    assert report["balanced_accuracy"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert "roc_auc" not in report
    score, _ = n4a.validation_diagnostics(
        [{"truth": truth, "predicted": labels, "sample_ids": [13, 8, 2]}],
        task="classification", metric="balanced_accuracy",
    )
    assert score == report["balanced_accuracy"]
    # Two folds with the class lists of the run give the same score.
    folds = [{"truth": truth[rows], "predicted": labels[rows], "class_labels": ["a", "b"]} for rows in (slice(2), slice(2, 3))]
    assert n4a.validation_diagnostics(folds, task="classification", metric="balanced_accuracy")[0] == score
    with pytest.raises(ValueError, match="one class label"):
        n4a.classification_diagnostics(truth, [[1, 0], [1, 0], [1, 0]], prediction_kind="probabilities")
    with pytest.raises(ValueError, match="one class label"):
        n4a.classification_diagnostics(truth, [["a", "a", "b"]] * 3)


def test_a_constant_prediction_loses_when_targets_differ_in_prevalence():
    import numpy as np

    metrics = pytest.importorskip("sklearn.metrics")
    row = np.arange(10)
    truth = np.column_stack([row == 0, row != 9]).astype(int)
    constant = np.tile([0, 1], (10, 1))
    model = np.column_stack([row < 3, row < 7]).astype(int)
    references = {"accuracy": metrics.accuracy_score, "balanced_accuracy": metrics.balanced_accuracy_score,
                  "f1": lambda *pair: metrics.f1_score(*pair, average="weighted")}
    for predicted, expected in ((constant, 1 / 2), (model, 8 / 9)):
        report = n4a.classification_diagnostics(truth, predicted)
        assert report["balanced_accuracy"] == pytest.approx(expected)
        for name, reference in references.items():
            assert report[name] == pytest.approx(np.mean([reference(truth[:, k], predicted[:, k]) for k in (0, 1)]))
    # All cells together rank the constant prediction first.
    assert metrics.balanced_accuracy_score(truth.ravel(), constant.ravel()) == pytest.approx(0.9)
    assert metrics.balanced_accuracy_score(truth.ravel(), model.ravel()) == pytest.approx(0.8)


@pytest.mark.parametrize("second", (["a", "c"], ["c", "a"]))
def test_validation_folds_with_different_class_lists_pool_by_label(second):
    """The reference gives an unseen class zero probability, as cross_val_predict does."""
    import numpy as np

    metrics = pytest.importorskip("sklearn.metrics")
    first = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4]])
    by_label = {"a": np.array([0.9, 0.35, 0.25]), "c": np.array([0.1, 0.65, 0.75])}
    truth = (["a", "b", "b"], ["a", "c", "b"])
    folds = [
        {"truth": truth[0], "predicted": ["a", "b", "a"], "probabilities": first, "class_labels": ["a", "b"]},
        {"truth": truth[1], "predicted": ["a", "c", "c"],
         "probabilities": np.column_stack([by_label[name] for name in second]), "class_labels": second},
    ]
    dense = np.zeros((6, 3))
    dense[:3, :2] = first
    dense[3:, 0], dense[3:, 2] = by_label["a"], by_label["c"]
    observed = [*truth[0], *truth[1]]

    pooled, mean = nirs4all_core.validation_diagnostics(folds, task="multiclass_classification", metric="balanced_accuracy")
    assert pooled == pytest.approx(metrics.balanced_accuracy_score(observed, ["a", "b", "a", "a", "c", "c"]))
    assert mean is None
    pooled, _ = nirs4all_core.validation_diagnostics(folds, task="multiclass_classification", metric="roc_auc")
    assert pooled == pytest.approx(metrics.roc_auc_score(observed, dense, multi_class="ovr", average="weighted"))


def test_a_class_seen_only_in_validation_counts_as_errors():
    metrics = pytest.importorskip("sklearn.metrics")
    truth, predicted = list("abcabcab"), list("abaabbab")
    folds = [{"truth": truth, "predicted": predicted, "class_labels": ["a", "b"]}]
    for metric, score in (("accuracy", metrics.accuracy_score), ("balanced_accuracy", metrics.balanced_accuracy_score)):
        pooled, _ = nirs4all_core.validation_diagnostics(folds, task="multiclass_classification", metric=metric)
        assert pooled == pytest.approx(score(truth, predicted))


def test_validation_folds_refuse_columns_that_do_not_match_their_class_list():
    import numpy as np

    folds = [
        {"truth": ["a", "b"], "predicted": ["a", "b"], "probabilities": np.full((2, 2), 0.5), "class_labels": ["a", "b"]},
        {"truth": ["a", "c"], "predicted": ["a", "c"], "probabilities": np.full((2, 3), 1 / 3), "class_labels": ["a", "c"]},
    ]
    with pytest.raises(ValueError, match="columns must match"):
        nirs4all_core.validation_diagnostics(folds, task="multiclass_classification", metric="roc_auc")


def test_the_first_class_label_is_the_negative_one_of_the_specificity():
    truth, predicted = list("aaaabbbb"), list("aaabaabb")
    for labels, expected in ((["a", "b"], 3 / 4), (["b", "a"], 2 / 4)):
        assert n4a.classification_diagnostics(truth, predicted, class_labels=labels)["specificity"] == expected


@pytest.mark.parametrize("columns", [[[0.9, 0.1], [0.8, 0.2], [0.3, 0.7]], [[0.1], [0.2], [0.7]]])
def test_rows_of_one_class_have_an_accuracy_and_no_auc(columns):
    for label, accuracy in ((0, 2 / 3), (1, 1 / 3)):
        scores = n4a.classification_diagnostics([label] * 3, columns, prediction_kind="probabilities", class_labels=[0, 1])
        assert scores["accuracy"] == pytest.approx(accuracy)
        assert math.isnan(scores["roc_auc"])
    with pytest.raises(ValueError, match="complete class_labels"):
        n4a.classification_diagnostics([0] * 3, columns, prediction_kind="probabilities")
