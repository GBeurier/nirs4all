"""The recipe generators of DAG-ML on recipes that hold Python objects.

DAG-ML tests the order, the draws and the constraints. These tests cover what the binding adds:
the objects, their comparison, the default seed and the pages.
"""

from dataclasses import dataclass

import numpy as np
import pytest
from nirs4all_core._generator import expand_recipe, generate_variants, get_keyword_registry


@dataclass(frozen=True)
class Label:
    name: str


def test_objects_come_back_as_they_are():
    class Opaque:
        def __repr__(self):
            raise AssertionError("the binding wrote the object as text")

    leaves = {"range": (-2, 4), "integer": np.int64(11), "flag": np.bool_(True), "opaque": Opaque(), "class": Opaque}
    model = Opaque()
    spec = {"model": {"_or_": [model, model]}, "leaves": leaves}
    rows = generate_variants(spec, random_state=13)
    assert [row["model"] is model for row in rows] == [True, True]
    assert all(row["leaves"][name] is leaf for row in rows for name, leaf in leaves.items())
    variant = expand_recipe([{"_or_": [model]}])["variants"][0]
    assert variant["choices"][0]["_or_"] is model


def test_the_keys_of_the_placeholders_can_be_user_keys():
    spec = {"\x00nirs4all-slot": 0, "\x00nirs4all-key:0": "text", 3: {"_or_": [1, 2]}}
    assert generate_variants(spec) == [{**spec, 3: value} for value in (1, 2)]


def test_constraints_compare_objects_as_python_does():
    left, right, reference = Label("a"), Label("a"), Label("a")
    rows = generate_variants({"_or_": [left, right, "B", "C"], "pick": 2, "_mutex_": [[reference, "B"]]})
    assert rows == [[left, right], [left, "C"], [right, "C"], ["B", "C"]]
    assert rows[0][0] is left and rows[0][1] is right
    three = np.int64(3)
    (row,) = generate_variants({"_or_": [three, 3, 10], "pick": 2, "_exclude_": [[3, 10]]})
    assert row[0] is three and row[1] == 3
    assert generate_variants({"_or_": [("x", "y"), "B", "C"], "pick": 2, "_mutex_": [[["x", "y"], "B"]]}) == [[("x", "y"), "C"], ["B", "C"]]
    oil = {"oil", "grain"}
    assert generate_variants({"_or_": [oil, "B", "C"], "pick": 2, "_mutex_": [[set(oil), "B"]]}) == [[oil, "C"], ["B", "C"]]
    unhashable = type("Unhashable", (), {"__eq__": lambda self, other: True, "__hash__": None})()
    with pytest.raises(TypeError, match="unhashable"):
        generate_variants({"_or_": [unhashable, "B"], "pick": 2, "_mutex_": [[unhashable, "B"]]})


def test_a_tuple_is_a_list_for_the_generator_and_one_value_as_a_choice():
    assert generate_variants({"_or_": ("A", "B"), "pick": (1, 2)}) == [["A"], ["B"], ["A", "B"]]
    assert generate_variants({"_or_": ("A", "B", "C"), "_weights_": (1, 2, 0), "count": 1}, random_state=0) == ["B"]
    drawn = {"_sample_": {"distribution": "choice", "values": ("A", "B"), "num": 4}}
    assert generate_variants(drawn, random_state=0) == ["B", "B", "A", "B"]
    pair = ("x", "y")
    assert generate_variants({"_or_": [pair, "C"], "pick": 1})[0][0] is pair
    with pytest.raises(ValueError, match="Range specification"):
        generate_variants({"_range_": (1, 3)})
    with pytest.raises(ValueError, match="mixed dict"):
        generate_variants({"x": 1, "_or_": [object()]})


@pytest.mark.parametrize("number", [int, np.int64, np.float32])
def test_a_range_takes_the_numbers_of_numpy(number):
    assert generate_variants({"_range_": [number(1), number(5), number(2)]}) == [1, 3, 5]
    assert generate_variants({"_range_": {"from": number(1), "to": number(5), "step": 2}}) == [1, 3, 5]
    assert generate_variants({"_log_range_": {"from": number(1), "to": number(100), "num": 3}}) == pytest.approx([1, 10, 100])


def test_draws_warn_the_python_caller_and_require_integer_seeds():
    spec = {"_or_": list(range(20)), "count": 4}
    with pytest.warns(UserWarning):
        generate_variants(spec)
    with pytest.raises(ValueError, match="seed must be an integer"):
        generate_variants(spec, random_state="run")


def test_many_variants_are_read_by_page():
    assert generate_variants({"_range_": [1, 600]}) == list(range(1, 601))


def test_keywords_come_from_dag_ml():
    words = {word["name"]: word for word in get_keyword_registry()}
    assert words["_or_"]["place"] == "generator" and words["_or_"]["text"]


def test_the_variants_are_told_in_words() -> None:
    told = expand_recipe([{"model": "Ridge", "alpha": {"_or_": [0.1, 1.0]}}], changes=True)
    assert told["first"] == ["Ridge(alpha=0.1)"]
    assert told["variants"][1]["changes"] == ["step 1 (Ridge): alpha 1.0, was 0.1"]
    assert len(expand_recipe({"_range_": [1, 50]}, random_state=9, sample=4)["variants"]) == 4
