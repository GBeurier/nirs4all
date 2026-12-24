"""Strict loading of serialized ``engine="native"`` recipes."""

from __future__ import annotations

import json

import pytest
import yaml
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

STEPS = [
    {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3, "shuffle": False}},
    {"model": {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 1, "scale": True}}},
]
DATASET = {"X": [[1.0], [2.0], [3.0]], "y": [1.0, 2.0, 3.0], "sample_ids": ["a", "b", "c"]}


def _assert_loaded(steps):
    assert isinstance(steps[0], KFold) and steps[0].n_splits == 3 and steps[0].shuffle is False
    assert isinstance(steps[1]["model"], PLSRegression)
    assert steps[1]["model"].n_components == 1 and steps[1]["model"].scale is True


@pytest.mark.parametrize("key", ["pipeline", "steps"])
def test_accepts_wrapper_mapping_string_and_files(tmp_path, key):
    definition = {key: STEPS}
    json_path = tmp_path / "recipe.json"
    json_path.write_text(json.dumps(definition))
    yaml_path = tmp_path / "recipe.yaml"
    yaml_path.write_text(yaml.safe_dump(definition))

    for source in (definition, json.dumps(definition), json_path, str(json_path), yaml_path, STEPS):
        _assert_loaded(PipelineConfigs.load_native_steps(source))


def test_serialized_step_detection_excludes_live_objects():
    assert PipelineConfigs.is_serialized_steps(STEPS)
    assert not PipelineConfigs.is_serialized_steps([KFold(n_splits=3), {"model": PLSRegression(n_components=1)}])
    assert not PipelineConfigs.is_serialized_steps({"pipeline": STEPS})


@pytest.mark.parametrize("field", ["random_state", "parameters", "search", "targets", "name"])
def test_refuses_root_parameters(tmp_path, field):
    definition = {"pipeline": STEPS, field: {"must": "not disappear"}}
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(definition))
    for source in (definition, path):
        with pytest.raises(ValueError, match="root parameters must be explicit run options"):
            PipelineConfigs.load_native_steps(source)


@pytest.mark.parametrize("definition", [{"pipeline": STEPS, "steps": STEPS}, {"nodes": [], "edges": [], "interface": {}}])
def test_refuses_ambiguous_or_missing_steps_key(definition):
    with pytest.raises(ValueError, match="exactly one pipeline/steps key"):
        PipelineConfigs.load_native_steps(definition)


def test_refuses_generator_keywords():
    with pytest.raises(NotImplementedError, match="generated recipes"):
        PipelineConfigs.load_native_steps({"pipeline": [{"_or_": [1, 2]}]})


def test_refuses_unimportable_step_reference():
    with pytest.raises(ValueError, match="Could not deserialize component"):
        PipelineConfigs.load_native_steps([{"class": "nirs4all_missing_module.Missing"}])


@pytest.fixture
def captured_native_run(monkeypatch):
    import nirs4all.api.native_archive_training as native

    seen = {}
    sentinel = object()

    def capture(actual_pipeline, _dataset, **_kwargs):
        seen["pipeline"] = actual_pipeline
        return sentinel

    monkeypatch.setattr(native, "run_native_methods_archive", capture)
    return seen, sentinel


def test_run_loads_serialized_native_recipe(tmp_path, captured_native_run):
    from nirs4all.api.run import run

    seen, sentinel = captured_native_run
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps({"pipeline": STEPS}))

    assert run(path, DATASET, engine="native", verbose=0) is sentinel
    _assert_loaded(seen["pipeline"])


def test_run_refuses_native_root_parameters_before_execution(captured_native_run):
    from nirs4all.api.run import run

    seen, _sentinel = captured_native_run
    with pytest.raises(ValueError, match="root parameters"):
        run({"pipeline": STEPS, "random_state": 7}, DATASET, engine="native", verbose=0)
    assert seen == {}


def test_run_keeps_live_native_pipeline_identity(captured_native_run):
    from nirs4all.api.run import run

    seen, sentinel = captured_native_run
    splitter, model = KFold(n_splits=3), PLSRegression(n_components=1)
    pipeline = [splitter, {"model": model}]

    assert run(pipeline, DATASET, engine="native", verbose=0) is sentinel
    assert seen["pipeline"] is pipeline
    assert seen["pipeline"][0] is splitter and seen["pipeline"][1]["model"] is model


def test_yaml_numbers_with_two_readings_are_refused_and_boolean_words_are_kept(tmp_path):
    recipe = "random_state: 7\npipeline:\n  - class: sklearn.preprocessing.StandardScaler\n    params: {{with_mean: no, with_std: {}}}\n"
    path = tmp_path / "recipe.yaml"
    for value in ("010", "1_000", "1:30"):
        path.write_text(recipe.format(value))
        for source in (str(path), recipe.format(value)):
            with pytest.raises(ValueError, match=f"ambiguous YAML value '{value}'"):
                PipelineConfigs(source)
    path.write_text(recipe.format("yes"))
    for source in (str(path), recipe.format("yes")):
        assert PipelineConfigs._load_steps(source)[0]["params"] == {"with_mean": False, "with_std": True}
        assert PipelineConfigs._extract_random_state(source) == 7
