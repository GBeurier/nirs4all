"""The shared n4m.Selector recipe resolves to supervised native Methods."""

from __future__ import annotations

import json

import numpy as np
import pytest

from nirs4all.controllers.transforms.transformer import TransformerMixinController
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
from nirs4all.pipeline.steps.parser import StepParser

pytest.importorskip("n4m.feature_selection")


@pytest.mark.parametrize("extension", ["json", "yaml"])
@pytest.mark.parametrize(
    "method,method_params",
    [
        ("selection.spa", {"m_min": 5, "m_max": 5, "elimination": False}),
        ("selection.random_frog", {"top_k": 5, "n_iterations": 8, "initial_size": 6, "seed": 7}),
    ],
)
def test_selector_recipe_files_fit_training_only(
    tmp_path,
    extension: str,
    method: str,
    method_params: dict[str, int],
) -> None:
    from n4m.roles import method_class

    rows = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(rows * bands / 11) + np.cos(rows / 3 + bands / 7) + rows * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    node = {
        "class": "n4m.Selector",
        "params": {
            "method": method,
            "n_components": 2,
            "method_params": method_params,
        },
    }
    recipe = {"pipeline": [node]}
    path = tmp_path / f"selector.{extension}"
    if extension == "json":
        path.write_text(json.dumps(recipe), encoding="utf-8")
    else:
        import yaml

        path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    config = PipelineConfigs(str(path))
    resolved = StepParser().parse(config.steps[0][0]).operator
    from n4m.feature_selection import Selector

    assert isinstance(resolved, Selector)
    assert resolved.get_params(deep=False) == node["params"]
    assert TransformerMixinController._uses_y(resolved)
    resolved.fit(X[:28], y[:28])
    direct = method_class(method)(n_components=2, **method_params).fit(X[:28], y[:28])
    np.testing.assert_array_equal(resolved.selected_indices_, direct.selected_indices_)
    np.testing.assert_allclose(resolved.transform(X[28:]), X[28:, np.sort(direct.selected_indices_)], rtol=0, atol=0)
    if method == "selection.spa":
        leaked = method_class(method)(n_components=2, **method_params).fit(X, y)
        assert not np.array_equal(leaked.selected_indices_, resolved.selected_indices_)


def test_selector_recipe_resolves_inside_feature_branch() -> None:
    from n4m.feature_selection import Selector

    node = {
        "class": "n4m.Selector",
        "params": {
            "method": "selection.wvc",
            "n_components": 2,
            "method_params": {"top_k": 5, "normalize": False},
        },
    }
    config = PipelineConfigs(
        {
            "pipeline": [
                {
                    "branch": {
                        "selected": [node],
                        "original": [{"class": "n4m.SNV"}],
                    }
                },
                {"merge": "features"},
            ]
        }
    )
    branch = config.steps[0][0]["branch"]["selected"][0]
    resolved = StepParser().parse(branch).operator
    assert isinstance(resolved, Selector)
    assert resolved.get_params(deep=False) == node["params"]


def test_selector_empty_method_params_remains_json_object() -> None:
    node = {
        "class": "n4m.Selector",
        "params": {
            "method": "selection.cars",
            "n_components": 2,
            "method_params": {},
        },
    }
    config = PipelineConfigs({"pipeline": [node]})
    assert config.steps[0][0] == node
    assert json.loads(json.dumps(config.steps[0][0]))["params"]["method_params"] == {}


@pytest.mark.parametrize("method", ["spa_select", "random_frog_select", "wvc_select", "cars_select", "iriv_select"])
def test_selector_refuses_unknown_operator(method) -> None:
    with pytest.raises(ValueError, match="unknown operator"):
        StepParser().parse({"class": "n4m.Selector", "params": {"method": method}})


def test_direct_selector_instances_follow_catalog_dispatch() -> None:
    from n4m.feature_selection import Selector

    from nirs4all.pipeline.config.component_serialization import serialize_component

    with pytest.raises(ValueError, match="unknown operator"):
        StepParser().parse(Selector("spa_select"))
    selector = Selector("selection.spa")
    assert StepParser().parse({"preprocessing": selector}).operator is selector
    serialized = serialize_component(selector)
    assert serialized["class"] == "n4m.Selector"
    assert StepParser().parse(serialized).operator.get_params() == selector.get_params()


@pytest.mark.parametrize("recipe", [False, True])
@pytest.mark.parametrize("method,components,params", [
    ("selection.ga", 2, {"seed": 7, "n_evaluations": 40, "population_size": 8}),
    ("selection.spa", 0, {"n_components": 2}),
])
def test_generic_selector_matches_methods(recipe, method, components, params) -> None:
    from n4m.feature_selection import Selector

    rng = np.random.default_rng(0)
    X = rng.normal(size=(28, 16))
    y = X[:, 0] + X[:, 1] + 0.1 * rng.normal(size=(2, 28))[1]
    direct = Selector(method, components, params)
    step = {"class": "n4m.Selector", "params": direct.get_params(deep=False)} if recipe else direct
    if components == 0:
        with pytest.raises(ValueError, match="n_components must be a positive integer"):
            direct.fit(X, y)
        with pytest.raises(ValueError, match="n_components must be a positive integer"):
            StepParser().parse(step).operator.fit(X, y)
    else:
        expected = direct.fit(X, y).selected_indices_
        np.testing.assert_array_equal(expected, [0, 1, 11, 13])
        np.testing.assert_array_equal(StepParser().parse(step).operator.fit(X, y).selected_indices_, expected)
