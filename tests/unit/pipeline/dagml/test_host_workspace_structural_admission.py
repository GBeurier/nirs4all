"""Verify that structural admission measures the actual executable leaves."""

from pathlib import Path

import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from nirs4all.operators.filters.base import SampleFilter
from nirs4all.operators.filters.native import NativeRoleFilter
from nirs4all.operators.transforms.scalers import StandardNormalVariate
from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline, installation


def separation(**criterion):
    return [GroupKFold(3), {"branch": criterion}, {"merge": "concat"}, Ridge()]


def test_separation_and_tag_require_measured_routes():
    role = roles.SpectralQualityFilter(max_value=1.5)
    tagged = {"tag": NativeRoleFilter(role, tag_name="quality")}
    assert check_host_pipeline([tagged, Ridge()]) == {"sdk-tags"}
    assert check_host_pipeline([tagged, *separation(by_tag="quality", steps=[StandardScaler()])]) == {"sdk-separation", "sdk-tags"}
    assert check_host_pipeline(separation(by_filter=role, steps=[StandardScaler()])) == {"sdk-separation"}
    assert check_host_pipeline(separation(by_metadata="site", steps={"east": [StandardScaler()], "west": [StandardScaler()]})) == {"sdk-separation"}

    measured = installation({"sdk-separation", "sdk-tags", "sdk-repetition"})
    assert {
        "filter_routing.py", "run_paths.py", "detect.py", "tag.py", "steps.py", "native.py", "repetition.py",
    }.issubset({Path(entry["path"]).name for entry in measured["components"]})
    assert len({entry["path"] for entry in measured["components"]}) == len(measured["components"])


def test_separation_does_not_skip_unmeasured_filters_or_branch_callbacks(monkeypatch):
    class UnmeasuredFilter(SampleFilter):
        def get_mask(self, X, y=None):
            raise AssertionError("admission executed an unmeasured filter")

    def forbidden(*args, **kwargs):
        raise AssertionError("admission resolved an unmeasured filter")

    monkeypatch.setattr("nirs4all.pipeline.config.component_serialization.deserialize_component", forbidden)
    with pytest.raises(ValueError, match="measured Methods tag filters"):
        check_host_pipeline([{"tag": {"class": "third_party.Filter"}}, Ridge()])
    with pytest.raises(ValueError, match="measured Methods branch and tag filters"):
        check_host_pipeline(separation(by_filter=UnmeasuredFilter(), steps=[StandardScaler()]))
    with pytest.raises(ValueError, match="requires transforms"):
        check_host_pipeline(separation(by_metadata="site", steps=[FunctionTransformer(forbidden)]))
    with pytest.raises(ValueError, match="inert structural operator parameters"):
        check_host_pipeline([{"feature_augmentation": [FunctionTransformer(forbidden)]}, Ridge()])


@pytest.mark.parametrize("keyword", ["rep_to_pp", "rep_to_sources"])
def test_repetition_reuses_the_config_and_refuses_unsupported_compositions(keyword):
    recipe = [{keyword: {"column": "sample", "expected_reps": 2}}, GroupKFold(3), Ridge()]
    assert check_host_pipeline(recipe) == {"sdk-repetition"}
    with pytest.raises(ValueError, match="transforms"):
        check_host_pipeline([recipe[0], *recipe])
    with pytest.raises(ValueError, match="inert repetition configuration"):
        check_host_pipeline([{keyword: {"column": lambda value: value}}, Ridge()])


def test_augmentation_admits_declared_owner_classes_but_never_constructs_user_classes():
    class UnmeasuredScaler(StandardScaler):
        def __init__(self):
            raise AssertionError("admission constructed an unmeasured class")

    recipe = [{"feature_augmentation": [[StandardScaler, StandardNormalVariate]], "action": "replace"}, Ridge()]
    assert check_host_pipeline(recipe) == {
        "nirs4all.operators.transforms.concat", "nirs4all.operators.transforms.scalers",
    }
    with pytest.raises(ValueError, match="requires measured transform classes"):
        check_host_pipeline([{"feature_augmentation": [[StandardScaler, UnmeasuredScaler]]}, Ridge()])
