"""Compatibility checks for Python objects crossing the generator boundary."""

from dataclasses import dataclass

import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler

from nirs4all.pipeline.config._generator.strategies import registry
from nirs4all.pipeline.config._generator.utils import random_choice_with_seed, shuffle_with_seed
from nirs4all.pipeline.config.generator import (
    ExpansionStrategy,
    apply_all_constraints,
    apply_exclude_constraint,
    apply_mutex_constraint,
    apply_requires_constraint,
    count_combinations,
    expand_spec,
    expand_spec_iter,
    expand_spec_with_choices,
    register_strategy,
    sample_with_seed,
)


def _expanded_views(spec):
    with_choices = expand_spec_with_choices(spec, seed=13)
    return (
        expand_spec(spec, seed=13),
        list(expand_spec_iter(spec, seed=13)),
        [value for value, _ in with_choices],
    )


def test_nested_host_objects_remain_the_original_python_leaves():
    class Opaque:
        def __str__(self):
            raise AssertionError("an opaque generator leaf was stringified")

        __repr__ = __str__

    def callback():
        raise AssertionError("the generator executed a callable leaf")

    opaque = Opaque()
    feature_range = (-2, 4)
    integer, fraction, flag = np.int64(11), np.float32(0.125), np.bool_(True)
    model = MinMaxScaler(feature_range=feature_range)
    metadata = {
        "feature_range": feature_range,
        "integer": integer,
        "fraction": fraction,
        "flag": flag,
        "opaque": opaque,
        "callback": callback,
    }
    spec = {"recipe": {"model": {"_or_": [model, model]}, "metadata": metadata}}

    assert count_combinations(spec) == 2
    for rows in _expanded_views(spec):
        assert len(rows) == 2
        for row in rows:
            assert row["recipe"]["model"] is model
            for name, leaf in metadata.items():
                assert row["recipe"]["metadata"][name] is leaf
    for _, choices in expand_spec_with_choices(spec, seed=13):
        assert choices[0]["_or_"] is model


def test_pick_tuple_is_an_inclusive_size_range():
    spec = {"_or_": ["A", "B", "C"], "pick": (1, 2)}
    expected = [["A"], ["B"], ["C"], ["A", "B"], ["A", "C"], ["B", "C"]]

    assert count_combinations(spec) == 6
    assert _expanded_views(spec) == (expected, expected, expected)


def test_reserved_projection_keys_are_literal_in_nested_input_mappings():
    slot_key = "\x00nirs4all-slot"
    escaped_key = "\x00nirs4all-key:0"
    opaque = object()
    spec = {"envelope": {slot_key: 0, escaped_key: "literal", "user": {"_or_": [opaque, opaque]}}}

    assert count_combinations(spec) == 2
    for rows in _expanded_views(spec):
        assert len(rows) == 2
        for row in rows:
            envelope = row["envelope"]
            assert list(envelope) == [slot_key, escaped_key, "user"]
            assert envelope[slot_key] == 0
            assert envelope[escaped_key] == "literal"
            assert envelope["user"] is opaque


def test_constraints_preserve_duplicate_estimator_occurrences_and_distinct_instances():
    repeated = MinMaxScaler()
    same_parameters = MinMaxScaler()
    other = MinMaxScaler(feature_range=(2, 4))
    spec = {
        "_or_": [repeated, repeated, same_parameters, other],
        "pick": 2,
        "_exclude_": [[repeated, other]],
    }
    expected = [
        (repeated, repeated),
        (repeated, same_parameters),
        (repeated, same_parameters),
        (same_parameters, other),
    ]

    assert count_combinations(spec) == 6
    for rows in _expanded_views(spec):
        assert len(rows) == len(expected)
        for pair, (left, right) in zip(rows, expected, strict=True):
            assert len(pair) == 2
            assert pair[0] is left
            assert pair[1] is right
    for (_, choices), (left, right) in zip(expand_spec_with_choices(spec), expected, strict=True):
        assert choices[0]["_or_"][0] is left
        assert choices[0]["_or_"][1] is right


def test_constraints_use_python_scalar_equality_without_losing_identity():
    numpy_three = np.int64(3)
    spec = {"_or_": [numpy_three, 3, 10], "pick": 2, "_exclude_": [[3, 10]]}

    assert count_combinations(spec) == 3
    for rows in _expanded_views(spec):
        assert len(rows) == 1
        assert rows[0][0] is numpy_three
        assert type(rows[0][1]) is int
        assert rows[0][1] == 3


def test_constraints_compare_equal_host_objects_but_preserve_occurrences():
    @dataclass(frozen=True)
    class Label:
        name: str

    left, right, reference = (Label("tag") for _ in range(3))
    spec = {"_or_": [left, right, "B", "C"], "pick": 2, "_mutex_": [[reference, "B"]]}
    assert count_combinations(spec) == 6
    for rows in _expanded_views(spec):
        assert rows == [[left, right], [left, "C"], [right, "C"], ["B", "C"]]
        assert rows[0][0] is rows[1][0] is left
        assert rows[0][1] is rows[2][0] is right
    nested = {
        "_or_": [{"_or_": [[left, "B"], [right, "C"], ["B", "C"]]}],
        "_mutex_": [[reference, "B"]],
    }
    for rows in _expanded_views(nested):
        assert rows == [[right, "C"], ["B", "C"]]
        assert rows[0][0] is right


@pytest.mark.parametrize("as_tuple", [False, True])
def test_constraints_normalize_list_and_tuple_only_for_comparison(as_tuple):
    pair = ("x", ("inner",))
    unhashable = ["x", ["inner"]]
    choice, reference = (pair, unhashable) if as_tuple else (unhashable, pair)
    spec = {"_or_": [choice, "B", "C"], "pick": 2, "_mutex_": [[reference, "B"]]}
    assert count_combinations(spec) == 3
    for rows in _expanded_views(spec):
        assert rows == [[choice, "C"], ["B", "C"]]
        if as_tuple:
            assert rows[0][0] is pair


def test_constraints_compare_equal_sets_and_preserve_the_original_set():
    choice = {"oil", "grain"}
    spec = {"_or_": [choice, "B", "C"], "pick": 2, "_mutex_": [[set(choice), "B"]]}
    for rows in _expanded_views(spec):
        assert rows == [[choice, "C"], ["B", "C"]]
        assert rows[0][0] is choice


def test_constraints_refuse_unhashable_opaque_members_only_when_compared():
    @dataclass
    class Label:
        name: str

    choice, reference = Label("tag"), Label("tag")
    spec = {"_or_": [choice, "B", "C"], "_mutex_": [[reference, "B"]]}
    assert expand_spec(spec)[0] is choice
    assert count_combinations({**spec, "pick": 2}) == 3
    with pytest.raises(TypeError, match="unhashable type"):
        expand_spec({**spec, "pick": 2})


def test_registered_strategy_delegates_to_python_callbacks(monkeypatch: pytest.MonkeyPatch):
    # There is no public unregister API. Keep other strategies and caches intact.
    monkeypatch.setattr(registry, "_strategy_classes", registry._strategy_classes.copy())
    monkeypatch.setattr(registry, "_strategy_instances", registry._strategy_instances.copy())
    opaque = object()
    calls = []

    class HostChoices(ExpansionStrategy):
        keywords = frozenset({"_host_choices_"})

        @classmethod
        def handles(cls, node):
            return cls.keywords <= node.keys()

        def expand(self, node, seed=None, expand_nested=None):
            calls.append(("expand", seed))
            return [
                {"leaf": opaque, "value": option}
                for option in expand_nested(node["_host_choices_"])
            ]

        def count(self, node, count_nested=None):
            calls.append(("count", None))
            return count_nested(node["_host_choices_"])

    register_strategy(HostChoices)
    spec = {"container": {"_host_choices_": {"_or_": [8, 9]}}}

    assert count_combinations(spec) == 2
    assert calls == [("count", None)]
    eager = expand_spec(spec, seed=13)
    streamed = list(expand_spec_iter(spec, seed=13))
    with_choices = expand_spec_with_choices(spec, seed=13)
    assert calls == [("count", None), ("expand", 13), ("expand", 13), ("expand", 13)]
    for rows in (eager, streamed, [value for value, _ in with_choices]):
        assert [row["container"]["value"] for row in rows] == [8, 9]
        assert all(row["container"]["leaf"] is opaque for row in rows)
    for value, choices in with_choices:
        assert list(choices[0]) == ["_unknown_"]
        assert choices[0]["_unknown_"]["value"] == value["container"]["value"]
        assert choices[0]["_unknown_"]["leaf"] is opaque


def test_host_container_tuples_are_distinct_from_opaque_tuple_values():
    tag = ("oil", "grain")
    spec = {"_or_": (tag, "C", "D"), "pick": 2, "_mutex_": ((tuple("oil grain".split()), "C"),)}
    assert count_combinations(spec) == 3
    for rows in _expanded_views(spec):
        assert rows == [[tag, "D"], ["C", "D"]]
        assert rows[0][0] is tag
    assert expand_spec({"_or_": ("A", "B", "C"), "_weights_": (1, 2, 0), "count": 1}, seed=0) == ["B"]
    assert expand_spec({"_sample_": {"distribution": "choice", "values": ("A", "B"), "num": 4}}, seed=0) == ["B", "B", "A", "B"]
    with pytest.raises(ValueError, match="Range specification"):
        expand_spec({"_range_": (1, 3)})


def test_an_opaque_choice_cannot_erase_sibling_fields():
    with pytest.raises(ValueError, match="mixed dict"):
        expand_spec({"x": 1, "_or_": [object()]})


def test_direct_constraints_filter_literal_members_and_preserve_rows():
    first = {"_or_": [1, 2]}
    second = {"_or_": [1, 2]}
    reference = {"_or_": (1, 2)}
    keep = [first, "keep"]
    equal_row = [second, "keep"]
    blocked = [first, "block"]
    longer = [first, "keep", "extra"]
    missing = [second]
    empty = []
    rows = [keep, equal_row, blocked, longer, missing, empty, keep]

    mutex = [[reference, "block"], ["unknown"]]
    requires = [[reference, "keep"], ["ignored"], []]
    exclude = [["extra", reference, "keep", "keep"]]
    assert apply_mutex_constraint(rows, mutex) == [keep, equal_row, longer, missing, empty, keep]
    assert apply_requires_constraint(rows, requires) == [keep, equal_row, longer, empty, keep]
    assert apply_exclude_constraint(rows, exclude) == [keep, equal_row, blocked, missing, empty, keep]
    filtered = apply_all_constraints(rows, mutex, requires, exclude)
    assert len(filtered) == 4
    assert all(row is expected for row, expected in zip(filtered, [keep, equal_row, empty, keep], strict=True))
    assert apply_all_constraints(rows) is rows
    assert apply_mutex_constraint(rows, [[]]) == []
    assert apply_exclude_constraint([empty, keep], [[]])[0] is keep
    assert apply_exclude_constraint([], [[reference]]) == []
    assert apply_mutex_constraint([[2, 1], [0, 2]], [[1, 2]]) == [[0, 2]]
    assert apply_requires_constraint([[4]], [[4, 5]]) == []


def test_direct_weighted_sampling_preserves_occurrences_and_seed_contracts():
    @dataclass(frozen=True)
    class Label:
        name: str

    first, second = Label("A"), Label("A")
    population = [first, second, "C", "D"]
    weighted = sample_with_seed(population, 3, seed=3, weights=[2, 1, 3, 1])
    assert len(weighted) == 3 and weighted[0] is first and weighted[1] == "C" and weighted[2] is second
    assert sample_with_seed(list("ABCD"), 3, seed=42, weights=[0, 0, 0, 0]) == list("ABD")
    numpy_weights = list(np.array([3, 1, 1, 1], dtype=np.float32))
    assert sample_with_seed(list("ABCD"), np.int64(3), seed=42, weights=numpy_weights) == list("BAC")
    assert sample_with_seed(list("ABCD"), 3, seed=42, weights=[0, 1, 0, 0]) == list("BAD")
    assert sample_with_seed(list("ABCD"), 8, seed=42, weights=[3, 1, 1, 1]) == list("ABCD")
    assert sample_with_seed(list("ABCD"), 4, seed=42) == list("ADBC")
    assert shuffle_with_seed(list("ABCD"), seed=42) == list("CBDA")
    assert random_choice_with_seed(list("ABCD"), seed=42, weights=[3, 1, 1, 1]) == "B"


def test_direct_weighted_seed_bounds_leave_noop_and_python_sampling_intact():
    population = list("ABCD")
    weights = [3, 1, 1, 1]
    assert sample_with_seed(population, 3, seed=-42, weights=weights) == list("BAC")
    for seed in (True, 42.0, "run"):
        with pytest.raises(ValueError, match="seed must be an integer"):
            sample_with_seed(population, 3, seed=seed, weights=weights)
    large_seed = 2**100 + 42
    with pytest.raises(ValueError):
        sample_with_seed(population, 3, seed=large_seed, weights=weights)
    assert sample_with_seed(population, 4, seed=large_seed, weights=weights) == population
    assert sample_with_seed(population, 0, seed=large_seed, weights=[]) == []
    assert len(sample_with_seed(population, 3, seed=large_seed)) == 3


@pytest.mark.parametrize("weights", [[1, -1, 1], [1, float("inf"), 1], [1, float("nan"), 1], [True, 1, 1], [1e308, 1e308, 1], [1]])
def test_direct_active_weighted_sampling_refuses_invalid_weights(weights):
    with pytest.raises(ValueError):
        sample_with_seed(["A", "B", "C"], 2, seed=42, weights=weights)
