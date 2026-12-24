"""Prediction-time scoring consumes the frozen owner target domain."""

import json
from dataclasses import asdict

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer

from nirs4all.api.result import PredictResult
from nirs4all.data._targets.encoders import FlexibleLabelEncoder
from nirs4all.pipeline.dagml.prediction_targets import attach_categorical_scoring_context
from nirs4all.pipeline.dagml.target_capture import CategoricalTargetTransform


def _prediction(transformer, count):
    return attach_categorical_scoring_context(PredictResult(y_pred=np.zeros(count)),
                                             {"estimator": LogisticRegression(), "y_transform": transformer})


def test_scoring_targets_preserve_missing_masks_and_original_values(monkeypatch):
    cut = float(np.float32(.1))
    transformer = CategoricalTargetTransform(roles.RangeDiscretizer(edges=[cut]).fit([[-1.], [1.]]))
    result = _prediction(transformer, 5)
    raw = np.array([.1, np.nan, np.inf, 1.e100, -.5])
    original = raw.copy()
    monkeypatch.setattr(roles.RangeDiscretizer, "fit", lambda *args, **kwargs: pytest.fail("score projection fitted bins"))
    monkeypatch.setattr(FunctionTransformer, "fit", lambda *args, **kwargs: pytest.fail("score projection fitted input encoder"))
    projected = result.scoring_targets(raw)
    assert projected["task_type"] == "binary_classification"
    assert projected["target_space"] == "categorical_class_ids"
    # Training fits 64-bit targets without rounding, so 0.1 stays below the
    # 32-bit cut and 1e100 is an ordinary value of the upper class.
    finite = np.isfinite(raw)
    np.testing.assert_array_equal(projected["validity_mask"], finite)
    np.testing.assert_array_equal(projected["values"][finite], (raw[finite] >= cut).astype(float))
    assert np.isnan(projected["values"][~finite]).all()
    single = _prediction(transformer, 1).scoring_targets(np.array([.1], dtype=np.float32))
    np.testing.assert_array_equal(single["values"], [1.])
    np.testing.assert_array_equal(raw, original)
    assert projected["fitted_on_prediction_cohort"] is False
    assert "_categorical_scoring_transform" not in asdict(result)
    json.dumps(result.metadata)


def test_scoring_context_is_frozen_and_respects_explicit_mask():
    transformer = CategoricalTargetTransform(roles.RangeDiscretizer(edges=[0.]).fit([[-1.], [1.]]))
    result = _prediction(transformer, 2)
    transformer.transformer.set_params(edges=[99.]).fit([[-1.], [1.]])
    projected = result.scoring_targets(np.array([[1.], [-1.]]), np.array([[True], [False]]))
    assert projected["values"][0, 0] == 1.
    assert np.isnan(projected["values"][1, 0])
    with pytest.raises(ValueError, match="align with every prediction"):
        result.scoring_targets([1.])
    with pytest.raises(ValueError, match="original target shape"):
        result.scoring_targets([[1.], [-1.]], [True, False])


def test_scoring_reuses_original_label_encoder_without_admitting_unseen_labels():
    transformer = CategoricalTargetTransform(roles.RangeDiscretizer(edges=[.5]).fit([[0.], [1.]]))
    transformer.input_transformer_ = FlexibleLabelEncoder().fit(np.array(["a", "b"]))
    result = _prediction(transformer, 3)
    projected = result.scoring_targets(np.array(["a", "new", "b"]))
    np.testing.assert_array_equal(projected["values"][[0, 2]], [0., 1.])
    np.testing.assert_array_equal(projected["validity_mask"], [True, False, True])
    np.testing.assert_array_equal(transformer.input_transformer_.classes_, ["a", "b"])


def test_prediction_record_without_fitted_context_cannot_fallback_to_raw_targets():
    result = PredictResult(y_pred=np.ones(2), metadata={"scoring_target_projection": {"target_space": "categorical_class_ids"}})
    with pytest.raises(ValueError, match="original captured predictor"):
        result.scoring_targets([1., 2.])
    assert PredictResult(y_pred=np.ones(2)).scoring_targets([1., 2.]) is None


def test_class_targets_of_different_sizes_keep_one_list_each():
    """The artifact of a 1.10.0 archive: one classifier for a target of three classes and a target of two."""
    x = np.arange(12.0).reshape(-1, 1)
    estimator = KNeighborsClassifier(1).fit(x, np.column_stack([np.arange(12) % 3, np.arange(12) % 2]))
    result = attach_categorical_scoring_context(PredictResult(y_pred=estimator.predict(x)), {"estimator": estimator})
    assert result.__dict__["_prediction_class_axis"] == [[0, 1, 2], [0, 1]]
    assert result.y_proba is None
