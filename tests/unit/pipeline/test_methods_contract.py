"""Tests for fit requirements from the installed Methods manifest."""

import pytest
from n4m.roles import manifest

from nirs4all.pipeline.dagml.methods_contract import effective_inputs, missing_inputs


@pytest.mark.methods
def test_parameter_dependent_fit_input() -> None:
    descriptor = next(method for method in manifest()["methods"] if method["method_id"] == "preprocessing.orthogonalization.epo")
    params = {"differences": "regression"}

    assert effective_inputs(descriptor, {"differences": "groups"})["y"] == "optional"
    assert effective_inputs(descriptor, {})["y"] == "required"
    assert effective_inputs(descriptor, params)["y"] == "required"
    assert missing_inputs(descriptor, params, set()) == ["y"]
    assert missing_inputs(descriptor, params, {"y"}) == []
