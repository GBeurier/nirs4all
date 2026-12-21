"""Measure concrete AutoTransfer generator candidates without loading recipes."""

import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

from nirs4all.operators.transforms.scalers import StandardNormalVariate
from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline
from nirs4all.pipeline.dagml_bridge import _step_to_dsl


def _step(*candidates, **options):
    return {"auto_transfer_preproc": {"preprocessing_spec": {"_or_": list(candidates), **options}}}


def test_generated_transfer_admits_measured_concrete_candidates(monkeypatch) -> None:
    def deserialize(*args, **kwargs):
        pytest.fail("Workspace admission must not deserialize a constructor")

    monkeypatch.setattr("nirs4all.pipeline.config.component_serialization.deserialize_component", deserialize)
    step = _step(StandardScaler(copy=False, with_std=False), RobustScaler(quantile_range=(20.0, 80.0)), StandardNormalVariate(), pick=2)
    assert {"sdk-auto-transfer", "nirs4all.operators.transforms.scalers"} <= check_host_pipeline([step, Ridge()])
    recipe = _step_to_dsl(step)["preprocessing"]["params"]["config"]["preprocessing_spec"]
    assert recipe["pick"] == 2
    assert recipe["_or_"][0]["params"] == {"copy": False, "with_std": False}
    assert recipe["_or_"][1]["params"] == {"quantile_range": [20.0, 80.0]}


class _UnmeasuredScaler(StandardScaler):
    pass


@pytest.mark.parametrize("candidate", [
    pytest.param(StandardScaler, id="class"),
    pytest.param({"class": "third_party.Preprocessing"}, id="constructor-document"),
    pytest.param(_UnmeasuredScaler(), id="unmeasured-subclass"),
    pytest.param(FunctionTransformer(func=str.lower), id="callback-parameter"),
    pytest.param(FunctionTransformer(kw_args={"class": "third_party.Preprocessing"}), id="nested-constructor"),
    pytest.param(RobustScaler(quantile_range=("third_party.callback", 80.0)), id="dotted-reference"),
])
def test_generated_transfer_refuses_open_ended_candidates(candidate, monkeypatch) -> None:
    def deserialize(*args, **kwargs):
        pytest.fail("Workspace admission must not deserialize a constructor")

    monkeypatch.setattr("nirs4all.pipeline.config.component_serialization.deserialize_component", deserialize)
    with pytest.raises(ValueError, match="measured AutoTransfer"):
        check_host_pipeline([_step(candidate), Ridge()])
