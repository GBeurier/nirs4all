"""The one host of Python that Core sees, and the members that run its operators."""

import json

import pytest
from nirs4all_core.methods import UnsupportedRecipe
from sklearn.linear_model import Ridge

from nirs4all.hosts import PythonHost, SklearnHost


class Network:
    """A model of a library that has its own member."""


class Networks:
    def __init__(self):
        self.calls = []

    def owns(self, operator):
        return operator is Network or isinstance(operator, Network)

    def reference(self, operator, role=None):
        return f"python:{__name__}.Network"

    def __call__(self, fields, x, y, state):
        self.calls.append(json.loads(fields)["operator"])
        return "{}", None


def call(name):
    return json.dumps({"action": "describe", "operator": name, "rows": {}, "handle": None, "task": {"role": None, "seed": None}})


def test_each_operator_goes_to_the_member_of_its_library():
    networks = Networks()
    host = PythonHost([networks, SklearnHost()])
    recipe = host.recipe([{"model": Network()}, {"model": Ridge(alpha=2)}])
    assert recipe == [{"model": f"python:{__name__}.Network"}, {"model": {"class": "python:sklearn.linear_model.Ridge", "params": {"alpha": 2}}}]
    assert host(call(f"{__name__}.Network"), None, None, None) == ("{}", None)
    assert json.loads(host(call("sklearn.linear_model.Ridge"), None, None, None)[0])["operator"]["roles"] == ["regressor"]
    assert networks.calls == [f"{__name__}.Network"]


def test_a_name_in_a_text_recipe_finds_its_member():
    networks = Networks()
    host = PythonHost([networks, SklearnHost()])
    host(call(f"{__name__}.Network"), None, None, None)
    assert networks.calls == [f"{__name__}.Network"]
    assert json.loads(host(call("no.such.Model"), None, None, None)[0]) == {"operator": None}


def test_an_operator_without_member_is_not_supported_yet():
    with pytest.raises(UnsupportedRecipe, match="Network"):
        PythonHost().recipe([{"model": Network()}])
    with pytest.raises(UnsupportedRecipe, match="Network"):
        PythonHost().recipe([{"model": {"class": f"{__name__}.Network"}}])
