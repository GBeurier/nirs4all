"""The scores of the predictions of a user: the values that Core gives for arrays, and the arrays that it refuses."""

import importlib.util
import math

import pytest
from nirs4all_core._predictions import predictions

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("numpy") is None or importlib.util.find_spec("nirs4all_core._native") is None,
    reason="NumPy and the native extension required",
)


def scores(predicted, measured, **options):
    """The value and the reason of each score."""
    table = predictions(predicted, measured=measured, **options).scores()
    return dict(zip(table["metric"], table["value"], strict=True)), dict(zip(table["metric"], table["reason"], strict=True))


@pytest.mark.parametrize("predicted", [[2, 2, 2], [1, 2, 3]], ids=["exact", "imperfect"])
def test_regression_constant_target_keeps_undefined_metrics(predicted):
    """A score without a value says why, and the others stay."""
    values, reasons = scores(predicted, [2, 2, 2])
    for name in ("pearson_r", "spearman_r"):
        assert math.isnan(values[name]) and reasons[name] == "all the measured values or all the predictions are equal"
    for name in ("nmse", "nmae", "nrmse", "consistency", "r2", "explained_variance"):
        assert math.isnan(values[name]) and reasons[name] == "all the measured values are equal"
    assert values["rmse"] == pytest.approx(0 if predicted == [2, 2, 2] else math.sqrt(2 / 3))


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
    values, reasons = scores(predicted, truth)
    for name in ("roc_auc", "log_loss"):
        assert math.isnan(values.pop(name)) and reasons[name] == "the model gives no probabilities of the classes"
    # Confusion matrix in sorted class order is [[1, 1], [0, 2]].
    assert values == pytest.approx(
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


@pytest.mark.parametrize("operand", ["measured", "predicted"])
@pytest.mark.parametrize("missing", ["mask", "nan"])
def test_a_missing_value_is_left_out_and_counted(operand, missing):
    import numpy as np

    values = np.array([1.0, 2.0, 4.0])
    holed = np.ma.array(values, mask=[False, True, False]) if missing == "mask" else np.array([1.0, math.nan, 4.0])
    sides = {"measured": values + [0, 0, 1], "predicted": values} | {operand: holed + [0, 0, 1] if operand == "measured" else holed}
    given = predictions(sides["predicted"], ["a", "b", "c"], measured=sides["measured"])
    assert given.score("rmse") == pytest.approx(math.sqrt(1 / 2))
    assert set(given.scores()["count"]) == {2}
    if operand == "predicted":  # A model that gave nothing for a measured sample says so beside its scores.
        assert given.unpredicted == [{"sample_id": "b", "reason": "no prediction was given"}]
        assert any("1 of 3 measured values" in told and told.endswith(": b") for told in given.warnings)


@pytest.mark.parametrize("operand", ["measured", "predicted"])
@pytest.mark.parametrize("invalid", [math.inf, -math.inf])
def test_an_infinite_value_gives_no_error(operand, invalid):
    sides = {"measured": [1.0, 2.0], "predicted": [1.0, 2.0]} | {operand: [1.0, invalid]}
    values, reasons = scores(sides["predicted"], sides["measured"])
    for name in ("mse", "rmse", "mae", "r2", "bias"):
        assert math.isnan(values[name]) and reasons[name] == "its value is too large for a number"


@pytest.mark.parametrize("operand", ["measured", "predicted"])
def test_a_missing_class_is_not_a_class(operand):
    sides = {"measured": ["a", "b"], "predicted": ["a", "b"]} | {operand: ["a", math.nan]}
    given = predictions(sides["predicted"], measured=sides["measured"])
    assert set(given.scores()["count"]) == {1}
    assert given.score("accuracy") == 1


def test_a_number_and_its_text_are_the_same_class():
    """Classes are their names."""
    assert scores(["1", "2", "2"], [1, 2, 1])[0]["accuracy"] == pytest.approx(2 / 3)


def test_numbers_are_classes_when_the_user_names_them():
    assert "rmse" in scores([0, 1, 1], [0, 1, 0])[0]
    assert scores([0, 1, 1], [0, 1, 0], classes=[0, 1])[0]["accuracy"] == pytest.approx(2 / 3)


def test_a_label_in_bytes_is_the_class_of_its_text():
    """The same rule as in a dataset."""
    import numpy as np

    assert scores(np.array(["a", "b"]), np.array([b"a", b"b"]))[0]["accuracy"] == 1


def test_the_text_nan_is_a_missing_class():
    given = predictions(["a", "b", "a"], measured=["a", math.nan, "a"])
    assert given.classes == ["a", "b"]
    assert given.score("accuracy") == 1


def test_integral_float_labels_do_not_round_neighboring_integer_identities():
    import numpy as np

    low, high = 1 << 53, (1 << 53) + 1
    truth, predicted = (np.array(labels, dtype=object) for labels in ([low, high, 0.0], [high, low, 0.0]))
    assert scores(predicted, truth)[0]["accuracy"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("truth", "predicted", "message"),
    [
        ([], [], "no row|empty"),
        ([1, 2], [1], "different lengths: 1, 2 rows"),
        ([[1, 2], [2, 3]], [1, 2], "each column names its own"),
        ([1, 2], [[[1]], [[2]]], "`predicted` has 3 dimensions"),
        (["a", "b"], ["a"], "different lengths: 1, 2 rows"),
        (["a", "b"], [["a", "b"], ["b", "a"]], "each column names its own"),
    ],
)
def test_invalid_shapes_are_refused(truth, predicted, message):
    with pytest.raises(ValueError, match=message):
        predictions(predicted, measured=truth).scores()


def test_strided_targets():
    import numpy as np

    truth = np.arange(16).reshape(4, 4)[:, ::2]
    assert predictions(truth + [1, 2], measured=truth).score("rmse") == 1.5


def test_one_column_of_probabilities():
    import numpy as np

    values, _ = scores(["b", "b"], ["a", "b"], probabilities=np.array([[0.5], [0.5]]), classes=np.array(["b"]))
    assert values["roc_auc"] == 0.5


def test_boolean_probability_arrays_reach_methods_as_zero_and_one():
    import numpy as np

    decisions = np.array([[True, False], [False, True], [False, True], [False, True]])
    found = [scores([0, 1, 1, 1], [0, 1, 1, 0], probabilities=values, classes=[0, 1])[0] for values in (decisions, decisions.astype(float))]
    np.testing.assert_equal(found[0], found[1])
    # One of the two pairs of classes is in order, and the other one is a tie.
    assert found[0]["roc_auc"] == 0.75


@pytest.mark.parametrize("probabilities", [
    [[-0.125, 1.125], [0.5, 0.5]],
    [[0.5, 0.75], [0.5, 0.5]],
    [[0.5, math.nan], [0.5, 0.5]],
], ids=["negative", "sum", "nan"])
def test_values_that_are_no_probabilities_are_refused(probabilities):
    with pytest.raises(ValueError, match="probabilit"):
        predictions(["a", "b"], measured=["a", "b"], probabilities=probabilities, classes=["a", "b"]).scores()


def test_two_columns_of_one_class_are_refused():
    with pytest.raises(ValueError, match="class"):
        predictions(["a", "b"], measured=["a", "b"], probabilities=[[0.5, 0.5], [0.5, 0.5]], classes=["a", "a"]).scores()
