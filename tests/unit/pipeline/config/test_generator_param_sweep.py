"""Sweeps of the parameters of an operator, as ``PipelineConfigs`` expands them.

DAG-ML expands them. ``PipelineConfigs`` keeps a grid that DAG-ML can run itself beside a model
with fixed ``params``, and normalizes the operators before the expansion.
"""

from nirs4all.pipeline.config import PipelineConfigs

P = "sklearn.cross_decomposition.PLSRegression"


def test_string_model_sweep_has_the_same_labels_and_expansion_as_class_dict():
    string_spec = [{"_or_": ["n4m:preprocessing.scatter.snv", None]},
                   {"model": P, "_range_": [2, 6, 2], "param": "n_components"}]
    dict_spec = [string_spec[0], {**string_spec[1], "model": {"class": P}}]
    string_configs = PipelineConfigs(string_spec, "sweep")
    dict_configs = PipelineConfigs(dict_spec, "sweep")
    assert string_configs.expansion_count == 6
    assert string_configs.steps == dict_configs.steps
    assert string_configs.names == dict_configs.names


def test_grid_over_raw_model_class_via_pipelineconfigs():
    from sklearn.cross_decomposition import PLSRegression

    spec = [{"_grid_": {"n_components": [5, 10, 15], "scale": [True, False]}, "model": PLSRegression}]
    pc = PipelineConfigs(spec, "grid_raw_class")
    assert len(pc.steps) == 6


RIDGE = "sklearn.linear_model.Ridge"


def _params(*steps, **options):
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


def test_a_sorted_grid_in_a_branch_stays_and_another_sweep_expands():
    native, swept = _fixed(_grid_={"alpha": [1.0]}), _fixed(_zip_={"alpha": [1.0]})
    scalers = {"_or_": ["sklearn.preprocessing.MinMaxScaler", "sklearn.preprocessing.StandardScaler"]}
    configs = PipelineConfigs([scalers, {"branch": [[native], [swept]]}]).steps
    kept, expanded = configs[1][1]["branch"]
    assert len(configs) == 2
    assert kept[0]["_grid_"] == {"alpha": [1.0]} and kept[0]["model"]["params"] == {"max_iter": 50, "alpha": 9.0}
    assert "_zip_" not in expanded[0] and expanded[0]["model"]["params"] == {"max_iter": 50, "alpha": 1.0}


def test_a_generator_inside_the_fixed_params_expands_beside_a_kept_grid():
    step = {"model": {"class": RIDGE}, "train_params": {"batch": {"_or_": [1, 2]}}, "_grid_": {"alpha": [0.1, 1.0]}}
    step["model"]["params"] = {"max_iter": 50}
    configs = [config[0] for config in PipelineConfigs([step], expand_native_grids=False).steps]
    assert [config["train_params"] for config in configs] == [{"batch": 1}, {"batch": 2}]
    assert all(config["_grid_"] == {"alpha": [0.1, 1.0]} for config in configs)
