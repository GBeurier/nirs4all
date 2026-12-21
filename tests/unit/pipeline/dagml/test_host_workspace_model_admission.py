"""Measure the concrete owner model behind normalized training descriptors."""

from unittest.mock import patch

import pytest
from sklearn.ensemble import AdaBoostRegressor
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.model_selection import KFold

from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline


def test_host_workspace_admits_training_controls_on_measured_sgd():
    descriptor = {
        "model": SGDRegressor(random_state=7, shuffle=False, max_iter=2, tol=None),
        "model_params": {"alpha": 0.02},
        "train_params": {"eta0": 0.01},
        "refit_params": {"warm_start": True, "warm_start_fold": "fold1", "max_iter": 3},
        "fit_inputs": {},
        "name": "warm-start",
    }
    assert check_host_pipeline([KFold(3), descriptor]) == set()
    assert descriptor["model"].max_iter == 2


@pytest.mark.parametrize("model", ["third_party.models.Ridge", {"class": "third_party.models.Ridge"}])
def test_host_workspace_refuses_unresolved_model_without_deserializing(model):
    with (
        patch("nirs4all.pipeline.steps.parser.deserialize_component", side_effect=AssertionError("unexpected import")),
        pytest.raises(ValueError, match="requires a measured scikit-learn or Methods estimator"),
    ):
        check_host_pipeline([{"model": model, "name": "unmeasured"}])


@pytest.mark.parametrize("field", ["model_params", "train_params", "refit_params"])
def test_host_workspace_refuses_nested_estimator_substitution(field):
    class UnmeasuredRidge(Ridge):
        pass

    descriptor = {"model": AdaBoostRegressor(), field: {"estimator": UnmeasuredRidge()}}
    with pytest.raises(ValueError, match="fixed components without nested estimators"):
        check_host_pipeline([descriptor])
