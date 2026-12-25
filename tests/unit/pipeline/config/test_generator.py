"""The functions that the SDK adds to the generators of Core: presets, batches and views of an expansion."""

import pytest

from nirs4all.pipeline.config.generator import (
    batch_iter,
    clear_presets,
    diff_configs,
    expand_spec,
    has_nested_generator_keywords,
    is_generator_node,
    list_presets,
    print_expansion_tree,
    register_preset,
    resolve_presets_recursive,
    summarize_configs,
    to_dataframe,
    unregister_preset,
)


@pytest.fixture
def presets():
    clear_presets()
    yield
    clear_presets()


def test_a_preset_is_registered_replaced_and_removed(presets):
    definition = {"_range_": [2, 4]}
    register_preset("components", definition)
    definition["_range_"].append(2)
    with pytest.raises(ValueError, match="already exists"):
        register_preset("components", {})
    recipe = {"model": "PLS", "n_components": {"_preset_": "components"}}
    resolved = resolve_presets_recursive(recipe)
    assert resolved == {"model": "PLS", "n_components": {"_range_": [2, 4]}}
    resolved["n_components"]["_range_"].append(9)
    assert resolve_presets_recursive(recipe)["n_components"] == {"_range_": [2, 4]}

    register_preset("components", 3, overwrite=True)
    assert resolve_presets_recursive(recipe) == {"model": "PLS", "n_components": 3}
    assert list_presets() == ["components"]
    assert unregister_preset("components") and not unregister_preset("components")
    with pytest.raises(ValueError, match="components"):
        resolve_presets_recursive(recipe)


def test_generators_are_found_at_any_depth():
    assert is_generator_node({"_or_": [1], "pick": 1})
    assert not is_generator_node({"pick": 1}) and not is_generator_node(["_or_"])
    assert has_nested_generator_keywords([{"a": [{"_log_range_": [1, 2, 3]}]}])
    loop: dict = {}
    loop["self"] = loop
    assert not has_nested_generator_keywords(loop)


def test_batches_hold_the_variants_in_order():
    assert list(batch_iter({"_range_": [1, 7]}, batch_size=3)) == [[1, 2, 3], [4, 5, 6], [7]]


def test_the_views_of_an_expansion():
    configs = expand_spec({"model": {"_grid_": {"name": ["PLS", "RF"], "n": [5, 10]}}})
    frame = to_dataframe(configs)
    assert list(frame.columns) == ["config_index", "model.name", "model.n"]
    assert frame["model.n"].tolist() == [5, 10, 5, 10]
    assert to_dataframe([1, 2])["value"].tolist() == [1, 2]

    assert diff_configs(configs[0], configs[3]) == {"model.name": ("PLS", "RF"), "model.n": (5, 10)}
    assert diff_configs({"a": 1, "b": 2}, {"a": 1, "c": [3]}) == {"b": (2, None), "c": (None, [3])}
    assert diff_configs(1, 2) == {"root": (1, 2)} and diff_configs(configs, configs) == {}

    summary = summarize_configs([config["model"] for config in configs], max_unique=1)
    assert summary["count"] == 4
    assert summary["keys"]["n"] == {"count": 4, "unique_count": 2, "unique_values": ["5"], "truncated": True}


def test_the_tree_shows_each_generator_with_its_number_of_variants():
    spec = {"scaler": {"_or_": ["A", {"_or_": ["B", "C"]}]}, "n": {"_range_": [1, 3]}, "fixed": [0]}
    assert print_expansion_tree(spec).splitlines() == [
        "root: dict (9 variants)",
        "├── scaler: _or_ (3 variants)",
        "│   ├── [0]: scalar (1 variants) = A",
        "│   └── [1]: _or_ (2 variants)",
        "│       ├── [0]: scalar (1 variants) = B",
        "│       └── [1]: scalar (1 variants) = C",
        "├── n: _range_ (3 variants) = [1, 3]",
        "└── fixed: list (1 variants)",
        "    └── [0]: scalar (1 variants) = 0",
    ]
