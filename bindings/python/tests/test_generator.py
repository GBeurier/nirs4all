"""The recipe generators of DAG-ML on recipes that hold Python objects.

DAG-ML tests the order, the draws and the constraints. These tests cover what the binding adds:
the objects, their comparison, the default seed and the pages.
"""

from dataclasses import dataclass

import numpy as np
import pytest
from nirs4all_core.generator import (
    count_combinations,
    describe_variants,
    expand_spec,
    expand_spec_iter,
    expand_spec_with_choices,
    recipe_keywords,
    recipe_warnings,
    resolve_presets,
)


@dataclass(frozen=True)
class Label:
    name: str


def _views(spec):
    return (
        expand_spec(spec, seed=13),
        list(expand_spec_iter(spec, seed=13)),
        [value for value, _ in expand_spec_with_choices(spec, seed=13)],
    )


def test_objects_come_back_as_they_are():
    class Opaque:
        def __repr__(self):
            raise AssertionError("the binding wrote the object as text")

    leaves = {"range": (-2, 4), "integer": np.int64(11), "flag": np.bool_(True), "opaque": Opaque(), "class": Opaque}
    model = Opaque()
    spec = {"model": {"_or_": [model, model]}, "leaves": leaves}
    assert count_combinations(spec) == 2
    for rows in _views(spec):
        assert [row["model"] is model for row in rows] == [True, True]
        assert all(row["leaves"][name] is leaf for row in rows for name, leaf in leaves.items())
    assert expand_spec_with_choices(spec)[0][1][0]["_or_"] is model


def test_the_keys_of_the_placeholders_can_be_user_keys():
    spec = {"\x00nirs4all-slot": 0, "\x00nirs4all-key:0": "text", 3: {"_or_": [1, 2]}}
    assert expand_spec(spec) == [{**spec, 3: value} for value in (1, 2)]


def test_constraints_compare_objects_as_python_does():
    left, right, reference = Label("a"), Label("a"), Label("a")
    for rows in _views({"_or_": [left, right, "B", "C"], "pick": 2, "_mutex_": [[reference, "B"]]}):
        assert rows == [[left, right], [left, "C"], [right, "C"], ["B", "C"]]
        assert rows[0][0] is left and rows[0][1] is right
    three = np.int64(3)
    (row,) = expand_spec({"_or_": [three, 3, 10], "pick": 2, "_exclude_": [[3, 10]]})
    assert row[0] is three and row[1] == 3
    assert expand_spec({"_or_": [("x", "y"), "B", "C"], "pick": 2, "_mutex_": [[["x", "y"], "B"]]}) == [[("x", "y"), "C"], ["B", "C"]]
    oil = {"oil", "grain"}
    assert expand_spec({"_or_": [oil, "B", "C"], "pick": 2, "_mutex_": [[set(oil), "B"]]}) == [[oil, "C"], ["B", "C"]]
    unhashable = type("Unhashable", (), {"__eq__": lambda self, other: True, "__hash__": None})()
    with pytest.raises(TypeError, match="unhashable"):
        expand_spec({"_or_": [unhashable, "B"], "pick": 2, "_mutex_": [[unhashable, "B"]]})


def test_a_tuple_is_a_list_for_the_generator_and_one_value_as_a_choice():
    assert expand_spec({"_or_": ("A", "B"), "pick": (1, 2)}) == [["A"], ["B"], ["A", "B"]]
    assert expand_spec({"_or_": ("A", "B", "C"), "_weights_": (1, 2, 0), "count": 1}, seed=0) == ["B"]
    drawn = {"_sample_": {"distribution": "choice", "values": ("A", "B"), "num": 4}}
    assert expand_spec(drawn, seed=0) == ["B", "B", "A", "B"]
    pair = ("x", "y")
    assert expand_spec({"_or_": [pair, "C"], "pick": 1})[0][0] is pair
    with pytest.raises(ValueError, match="Range specification"):
        expand_spec({"_range_": (1, 3)})
    with pytest.raises(ValueError, match="mixed dict"):
        expand_spec({"x": 1, "_or_": [object()]})


@pytest.mark.parametrize("number", [int, np.int64, np.float32])
def test_a_range_takes_the_numbers_of_numpy(number):
    assert expand_spec({"_range_": [number(1), number(5), number(2)]}) == [1, 3, 5]
    assert expand_spec({"_range_": {"from": number(1), "to": number(5), "step": 2}}) == [1, 3, 5]
    assert expand_spec({"_log_range_": {"from": number(1), "to": number(100), "num": 3}}) == pytest.approx([1, 10, 100])


def test_a_draw_without_seed_is_the_draw_of_the_default_seed_and_says_so():
    spec = {"_or_": list(range(20)), "count": 4}
    with pytest.warns(UserWarning, match="the seed 91 is used"):
        drawn = expand_spec(spec)
    assert drawn == expand_spec(spec, seed=91) != expand_spec(spec, seed=1)
    with pytest.warns(UserWarning, match="the seed 91 is used"):
        sample = list(expand_spec_iter({"_range_": [1, 600]}, sample_size=5))
    assert len(set(sample)) == 5
    with pytest.raises(ValueError, match="seed must be an integer"):
        expand_spec(spec, seed="run")


def test_many_variants_are_read_by_page():
    assert expand_spec({"_range_": [1, 600]}) == list(range(1, 601))


def test_the_rules_of_a_run_and_the_mappings_to_keep():
    grid = {"model": {"class": "A", "params": {"z": 1}}, "_grid_": {"b": [1, 2]}}
    params = [value["model"]["params"] for value, _ in expand_spec_with_choices(grid, recipe=True)]
    assert params == [{"z": 1, "b": 1}, {"z": 1, "b": 2}]
    assert count_combinations(grid, recipe=True) == 2
    kept = {**grid, "seed": {"_or_": [1, 2]}}
    options = {"recipe": True, "keep": lambda node: "_grid_" in node}
    assert [value for value, _ in expand_spec_with_choices(kept, **options)] == [{**grid, "seed": 1}, {**grid, "seed": 2}]
    assert count_combinations(kept, **options) == 2
    chain = {"_chain_": list("abcdef"), "count": 2}
    assert [value for value, _ in expand_spec_with_choices(chain, seed=5, recipe=True)] == ["a", "b"]


def test_presets_warnings_and_keywords_come_from_dag_ml():
    model = Label("model")
    recipe = {"_preset_": "pls", "n": 3}
    assert resolve_presets(recipe, {"pls": {"model": model, "n": {"_range_": [1, 5]}}}) == {"model": model, "n": 3}
    with pytest.raises(ValueError, match="absent"):
        resolve_presets({"_preset_": "absent"}, {})
    assert "'x' not in choices" in recipe_warnings({"_or_": ["a", "b"], "_mutex_": [["x", "a"]]})[0]
    words = {word["name"]: word for word in recipe_keywords()}
    assert words["_or_"]["place"] == "generator" and words["_or_"]["text"]


def test_the_variants_are_told_in_words() -> None:
    class Scale:
        def __repr__(self) -> str:
            return "Scale(copy=True)"

    class Ridge:
        pass

    told = describe_variants([{"_or_": [Scale(), None]}, {"model": Ridge, "alpha": {"_or_": [0.1, 1.0]}}])
    assert told["first"] == ["Scale(copy=True)", "Ridge(alpha=0.1)"]
    alpha, scale = "step 2 (Ridge): alpha 1.0, was 0.1", "step 1: no step, was Scale(copy=True)"
    assert told["variants"] == [[], [alpha], [scale], [scale, alpha]]
    assert len(describe_variants({"_range_": [1, 50]}, seed=9, sample_size=4)["variants"]) == 4
