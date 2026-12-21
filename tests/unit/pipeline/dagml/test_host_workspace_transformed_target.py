"""Admission of concrete, measured scikit-learn target transforms."""

import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline


class UnmeasuredScaler(StandardScaler):
    """Provide an otherwise sklearn-compatible transformer outside the inventory."""


class UnmeasuredRidge(Ridge):
    """Provide an otherwise sklearn-compatible regressor outside the inventory."""


def test_transformed_target_accepts_concrete_components_and_inert_phase_controls():
    model = TransformedTargetRegressor(regressor=Ridge(), transformer=StandardScaler())
    assert check_host_pipeline([model]) == set()
    assert check_host_pipeline([{"model": model, "train_params": {"regressor__alpha": 2}, "refit_params": {"regressor__alpha": 3}}]) == set()


@pytest.mark.parametrize(
    ("role", "reason"),
    [
        ("regressor", "measured scikit-learn or Methods estimator"),
        ("transformer", "requires transforms and invertible target processing"),
        ("callback", "no callbacks"),
        ("nested_callback", "inert structural operator parameters"),
    ],
)
def test_transformed_target_refuses_unmeasured_components_and_callbacks(role, reason):
    def identity(value):
        return value

    model = TransformedTargetRegressor(
        regressor=UnmeasuredRidge() if role == "regressor" else Ridge(),
        transformer={
            "transformer": UnmeasuredScaler(),
            "nested_callback": FunctionTransformer(func=identity, inverse_func=identity),
            "callback": None,
        }.get(role, StandardScaler()),
        func=identity if role == "callback" else None,
    )
    with pytest.raises(ValueError, match=reason):
        check_host_pipeline([model])


@pytest.mark.parametrize(
    ("control", "override"),
    [
        ("model_params", {"transformer": "unmeasured.target.Transformer"}),
        ("train_params", {"regressor": None}),
        ("refit_params", {"func": None}),
        ("finetune_params", {"model_params": {"regressor": ["unmeasured.target.Regressor"]}}),
    ],
)
def test_transformed_target_refuses_replaced_component_selectors(control, override):
    model = TransformedTargetRegressor(regressor=Ridge(), transformer=StandardScaler())
    with pytest.raises(ValueError, match="cannot replace|fixed components"):
        check_host_pipeline([{"model": model, control: override}])
