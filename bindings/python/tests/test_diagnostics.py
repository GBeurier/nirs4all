"""Cross-owner conformance through the shared diagnostics request."""

import importlib.util
import math

from nirs4all_core._metrics import diagnostics
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None or importlib.util.find_spec("nirs4all_core._native") is None,
    reason="NumPy and the native extension required",
)


@pytest.mark.parametrize("predicted", [[2, 2, 2], [1, 2, 3]], ids=["exact", "imperfect"])
def test_regression_constant_target_keeps_undefined_metrics(predicted):
    result = diagnostics(dict(task="regression", truth=[2, 2, 2], predicted=predicted))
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
    result = diagnostics(dict(task="classification", truth=truth, predicted=predicted))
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


@pytest.mark.parametrize("role", ["regression", "classification"])
@pytest.mark.parametrize("operand", ["truth", "prediction"])
def test_masks_are_refused_before_array_conversion(role, operand):
    import numpy as np

    observed = [1, 2, 2]
    masked = np.ma.array(observed, mask=[False, True, False])
    args = (masked, observed) if operand == "truth" else (observed, masked)
    with pytest.raises(ValueError, match="observed rows"):
        diagnostics(dict(task=role, truth=args[0], predicted=args[1]))


@pytest.mark.parametrize("value", [0.25, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("operand", ["truth", "prediction"])
def test_hard_labels_refuse_continuous_or_nonfinite_values(value, operand):
    args = ([0, value], [0, 1]) if operand == "truth" else ([0, 1], [0, value])
    with pytest.raises(ValueError):
        diagnostics(dict(task="classification", truth=args[0], predicted=args[1]))


@pytest.mark.parametrize("as_array", [False, True], ids=["list", "object-array"])
def test_classification_refuses_mixed_label_types_before_casting(as_array):
    import numpy as np

    labels = [1, "thé"]
    if as_array:
        labels = np.array(labels, dtype=object)
    with pytest.raises(ValueError, match="integers or strings|different types"):
        diagnostics(dict(task="classification", truth=labels, predicted=labels))


def test_classification_refuses_different_label_families():
    with pytest.raises(ValueError, match="different types"):
        diagnostics(dict(task="classification", truth=[1, 2], predicted=['1', '2']))


def test_classification_refuses_byte_labels_mixed_with_unicode():
    import numpy as np

    with pytest.raises(ValueError, match="integers or strings"):
        diagnostics(dict(task="classification", truth=np.array([b'a', b'b']), predicted=np.array(['a', 'b'])))


@pytest.mark.parametrize("as_array", [False, True], ids=["list", "object-array"])
def test_integral_float_labels_do_not_round_neighboring_integer_identities(as_array):
    import numpy as np

    low, high = 1 << 53, (1 << 53) + 1
    truth = [low, high, 0.0]
    predicted = [high, low, 0.0]
    if as_array:
        truth = np.array(truth, dtype=object)
        predicted = np.array(predicted, dtype=object)
    assert diagnostics(dict(task="classification", truth=truth, predicted=predicted))["accuracy"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("role", "truth", "predicted", "message"),
    [
        ("regression", [], [], "non-empty"),
        ("regression", [1, 2], [1], "Length mismatch"),
        ("regression", [[1, 2], [2, 3]], [1, 2], "Target shape mismatch"),
        ("regression", [1, 2], [[[1]], [[2]]], "real numeric values"),
        ("classification", [1, 2], [1], "Length mismatch"),
        ("classification", [1, 2], [[1, 2], [2, 1]], "one class label"),
        ("classification", [[1, 2], [2, 1]], [1, 2], "one class label"),
    ],
)
def test_invalid_shapes_are_refused(role, truth, predicted, message):
    with pytest.raises(ValueError, match=message):
        diagnostics(dict(task=role, truth=truth, predicted=predicted))


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_regression_refuses_nonfinite_values(invalid):
    with pytest.raises(ValueError):
        diagnostics(dict(task="regression", truth=[1, 2], predicted=[1, invalid]))


def test_strided_targets():
    import numpy as np

    truth = np.arange(16).reshape(4, 4)[:, ::2]
    predictions = truth + [1, 2]
    report = diagnostics(dict(task="regression", truth=truth, predicted=predictions, metric='rmse'))
    assert report == {"rmse": 1.5}


def test_one_column_of_probabilities():
    import numpy as np

    scores = diagnostics(dict(task="classification", truth=['a', 'b'], predicted=np.array([[0.5], [0.5]]), prediction_kind='probabilities', class_labels=np.array(['a', 'b'])))
    assert scores["roc_auc"] == 0.5


def test_boolean_probability_arrays_reach_methods_as_zero_and_one():
    import numpy as np

    truth = np.array([0, 1, 1, 0])
    decisions = np.array([False, True, True, True])
    for kind in ("probabilities", "binary_scores"):
        def scores(values):
            return diagnostics(dict(task="classification", truth=truth, predicted=values, prediction_kind=kind))

        np.testing.assert_equal(scores(decisions), scores(decisions.astype(float)))
