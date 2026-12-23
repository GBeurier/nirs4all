"""Sibling-form parameter sweep: {operator, <gen_kw>, "param": name} -> nested params sweep.

Regression coverage for the ergonomic step-level form

    {"model": {"class": P}, "_range_": [2, 20, 2], "param": "n_components"}

which must expand to one variant per generated value with the named param injected into the
operator's ``params`` (equivalent to the canonical nested form).
"""

from nirs4all.pipeline.config.generator import (
    count_combinations,
    expand_spec,
    expand_spec_with_choices,
)

P = "sklearn.cross_decomposition.PLSRegression"


def test_string_model_sweep_has_the_same_labels_and_expansion_as_class_dict():
    from nirs4all.pipeline.config import PipelineConfigs

    string_spec = [{"_or_": ["nirs4all.operators.transforms.StandardNormalVariate", None]},
                   {"model": P, "_range_": [2, 6, 2], "param": "n_components"}]
    dict_spec = [string_spec[0], {**string_spec[1], "model": {"class": P}}]
    string_configs = PipelineConfigs(string_spec, "sweep")
    dict_configs = PipelineConfigs(dict_spec, "sweep")
    assert string_configs.expansion_count == 6
    assert string_configs.steps == dict_configs.steps
    assert string_configs.names == dict_configs.names


def test_string_model_grid_and_zip_match_count_and_choice_expansion():
    for keyword in ("_grid_", "_zip_"):
        spec = {keyword: {"n_components": [2, 4]}, "model": P}
        expected = {**spec, "model": {"class": P}}
        assert expand_spec(spec) == expand_spec(expected)
        assert expand_spec_with_choices(spec) == expand_spec_with_choices(expected)
        assert count_combinations(spec) == 2


def test_sibling_range_sweep_expands_per_value():
    spec = {"model": {"class": P}, "_range_": [2, 20, 2], "param": "n_components"}
    out = expand_spec(spec)
    assert len(out) == 10
    assert out[0] == {"model": {"class": P, "params": {"n_components": 2}}}
    assert out[-1] == {"model": {"class": P, "params": {"n_components": 20}}}


def test_sibling_sweep_count_matches_expand():
    spec = {"model": {"class": P}, "_range_": [2, 20, 2], "param": "n_components"}
    assert count_combinations(spec) == len(expand_spec(spec))


def test_sibling_sweep_equivalent_to_nested():
    sibling = {"model": {"class": P}, "_range_": [2, 20, 2], "param": "n_components"}
    nested = {"model": {"class": P, "params": {"n_components": {"_range_": [2, 20, 2]}}}}
    assert expand_spec(sibling) == expand_spec(nested)


def test_sibling_sweep_tracks_choices():
    spec = {"model": {"class": P}, "_range_": [3, 9, 3], "param": "n_components"}
    choices = [c for _, c in expand_spec_with_choices(spec)]
    assert choices == [[{"_range_": 3}], [{"_range_": 6}], [{"_range_": 9}]]


def test_sibling_sweep_top_level_class_dict():
    spec = {"class": P, "_range_": [3, 9, 3], "param": "n_components"}
    out = expand_spec(spec)
    assert out == [{"class": P, "params": {"n_components": v}} for v in (3, 6, 9)]


def test_sibling_sweep_merges_existing_params():
    spec = {"model": {"class": P, "params": {"scale": False}},
            "_range_": [1, 3], "param": "n_components"}
    out = expand_spec(spec)
    assert out[0]["model"]["params"] == {"scale": False, "n_components": 1}
    assert len(out) == 3


def test_sibling_log_range_sweep():
    spec = {"model": {"class": "sklearn.linear_model.Ridge"},
            "_log_range_": [0.001, 1, 4], "param": "alpha"}
    out = expand_spec(spec)
    assert [v["model"]["params"]["alpha"] for v in out] == [0.001, 0.01, 0.1, 1.0]


def test_param_key_without_generator_is_untouched():
    # No generation keyword -> not a sweep; the literal 'param' key is preserved.
    spec = {"model": {"class": P}, "param": "n_components"}
    assert expand_spec(spec) == [spec]


def test_nested_form_unaffected():
    nested = {"model": {"class": P, "params": {"n_components": {"_range_": [2, 20, 2]}}}}
    assert len(expand_spec(nested)) == 10


def test_or_unaffected():
    assert expand_spec({"_or_": ["A", "B", "C"]}) == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Param-map form: {<_grid_|_zip_>: {param: values, ...}, model: {class}}
# The generator's value *is* the operator's parameter set (no separate `param`).
# ---------------------------------------------------------------------------


def test_grid_over_model_expands_to_cartesian_product():
    spec = {"_grid_": {"n_components": [5, 10, 15], "scale": [True, False]},
            "model": {"class": P}}
    out = expand_spec(spec)
    assert len(out) == 6
    assert count_combinations(spec) == 6
    assert out[0] == {"model": {"class": P, "params": {"n_components": 5, "scale": True}}}
    assert out[-1] == {"model": {"class": P, "params": {"n_components": 15, "scale": False}}}


def test_grid_over_model_equivalent_to_nested():
    sibling = {"_grid_": {"n_components": [5, 10], "scale": [True, False]},
               "model": {"class": P}}
    nested = {"model": {"class": P,
                        "params": {"_grid_": {"n_components": [5, 10], "scale": [True, False]}}}}
    assert expand_spec(sibling) == expand_spec(nested)


def test_zip_over_model_pairs_by_position():
    spec = {"_zip_": {"n_components": [5, 10, 15], "scale": [True, False, True]},
            "model": {"class": P}}
    out = expand_spec(spec)
    assert len(out) == 3
    assert count_combinations(spec) == 3
    assert [(v["model"]["params"]["n_components"], v["model"]["params"]["scale"]) for v in out] == [
        (5, True), (10, False), (15, True)
    ]


def test_grid_over_model_count_matches_expand():
    spec = {"_grid_": {"a": [1, 2], "b": ["x", "y", "z"]}, "model": {"class": P}}
    assert count_combinations(spec) == len(expand_spec(spec)) == 6


def test_grid_over_top_level_class_dict():
    spec = {"_grid_": {"n_components": [3, 6]}, "class": P}
    out = expand_spec(spec)
    assert out == [{"class": P, "params": {"n_components": v}} for v in (3, 6)]


def test_grid_over_model_tracks_choices():
    spec = {"_grid_": {"n_components": [5, 10]}, "model": {"class": P}}
    choices = [c for _, c in expand_spec_with_choices(spec)]
    assert choices == [
        [{"_grid_": {"n_components": 5}}],
        [{"_grid_": {"n_components": 10}}],
    ]


def test_grid_with_static_params_left_unchanged():
    # The owner of the expansion returns this shape as it is, and DAG-ML runs the sorted grid itself.
    # PipelineConfigs moves the other shapes into the params, see the tests below.
    spec = {"_grid_": {"n_components": [5, 10]},
            "model": {"class": P, "params": {"scale": False}}}
    assert expand_spec(spec) == [spec]
    assert count_combinations(spec) == 1


def test_pure_grid_node_unaffected():
    # A bare _grid_ node (no operator) still expands to param dicts as before.
    assert expand_spec({"_grid_": {"x": [1, 2], "y": ["A", "B"]}}) == [
        {"x": 1, "y": "A"}, {"x": 1, "y": "B"}, {"x": 2, "y": "A"}, {"x": 2, "y": "B"},
    ]


def test_grid_over_raw_model_class_via_pipelineconfigs():
    # The DOCUMENTED step-level form uses a RAW class object (not a {"class": ...} dict):
    #     {"_grid_": {...}, "model": PLSRegression}
    # PipelineConfigs normalizes the raw class to a {"class": ...} dict *before* generator
    # expansion runs, so _normalize_param_grid still fires and the grid expands to one model
    # per combination. This pins the documented end-to-end path (raw class -> 6 variants),
    # complementing the {"class": ...}-dict unit cases above.
    from sklearn.cross_decomposition import PLSRegression

    from nirs4all.pipeline.config import PipelineConfigs

    spec = [{"_grid_": {"n_components": [5, 10, 15], "scale": [True, False]}, "model": PLSRegression}]
    pc = PipelineConfigs(spec, "grid_raw_class")
    assert len(pc.steps) == 6


RIDGE = "sklearn.linear_model.Ridge"


def _params(*steps, **options):
    from nirs4all.pipeline.config import PipelineConfigs

    return [config[-1]["model"].get("params", {}) for config in PipelineConfigs(list(steps), **options).steps]


def _fixed(**sweep):
    return {"model": {"class": RIDGE, "params": {"max_iter": 50, "alpha": 9.0}}, **sweep}


def test_unsorted_grid_keeps_the_fixed_params():
    sweep = {"_grid_": {"fit_intercept": [True, False], "alpha": [0.1, 1.0]}}
    assert _params(_fixed(**sweep)) == [
        {"max_iter": 50, "fit_intercept": True, "alpha": 0.1},
        {"max_iter": 50, "fit_intercept": True, "alpha": 1.0},
        {"max_iter": 50, "fit_intercept": False, "alpha": 0.1},
        {"max_iter": 50, "fit_intercept": False, "alpha": 1.0},
    ]


def test_zip_keeps_the_fixed_params():
    assert _params(_fixed(_zip_={"alpha": [0.1, 1.0], "tol": [0.01, 0.02]})) == [
        {"max_iter": 50, "alpha": 0.1, "tol": 0.01}, {"max_iter": 50, "alpha": 1.0, "tol": 0.02},
    ]


def test_sampled_grid_draws_the_same_variants_with_and_without_fixed_params():
    for seed in ({}, {"_seed_": 7}):
        sweep = {"_grid_": {"tol": [0.1, 0.2, 0.3, 0.4], "copy_X": [True, False]}, "count": 3, **seed}
        drawn = _params({"model": {"class": RIDGE}, **sweep}, random_state=3)
        assert len(drawn) == 3
        assert _params(_fixed(**sweep), random_state=3) == [{"max_iter": 50, "alpha": 9.0, **params} for params in drawn]


def test_sorted_grid_beside_fixed_params_is_left_to_dagml_unless_another_generator_expands():
    from nirs4all.pipeline.config import PipelineConfigs

    step = _fixed(_grid_={"alpha": [0.1, 1.0], "tol": [0.01, 0.02]})
    alone = PipelineConfigs([step])
    assert len(alone.steps) == 1 and "_grid_" in alone.steps[0][0]
    assert alone.names == ["config_7662cced"]  # The name in SDK 1.10.0.
    expanded = [
        {"max_iter": 50, "alpha": 0.1, "tol": 0.01}, {"max_iter": 50, "alpha": 0.1, "tol": 0.02},
        {"max_iter": 50, "alpha": 1.0, "tol": 0.01}, {"max_iter": 50, "alpha": 1.0, "tol": 0.02},
    ]
    scalers = {"_or_": ["sklearn.preprocessing.MinMaxScaler", "sklearn.preprocessing.StandardScaler"]}
    assert _params(scalers, step) == expanded * 2


def test_unsorted_grid_in_a_branch_moves_and_a_sorted_one_stays():
    from nirs4all.pipeline.config.pipeline_config import _sweep_over_fixed_params

    native, moved = _fixed(_grid_={"alpha": [1.0]}), _fixed(_zip_={"alpha": [1.0]})
    branch = {"branch": [[native], [moved]]}
    result = _sweep_over_fixed_params(branch, True)["branch"]
    assert result == [[native], [{"model": {"class": RIDGE, "params": {"max_iter": 50, "_or_": [{"_zip_": {"alpha": [1.0]}}]}}}]]
