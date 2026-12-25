"""Regression witnesses for the reviewed October configuration audit."""

import pytest
from sklearn.linear_model import Ridge

from nirs4all.optimization.optuna import OptunaManager
from nirs4all.pipeline.config import PipelineConfigs
from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component
from nirs4all.pipeline.config.generator import count_combinations, expand_spec


@pytest.mark.parametrize("spec,expected_count", [
    ({"_or_": ["A", "B"], "pick": 3}, 0),
    ({"_or_": ["A", "B"], "pick": 2, "_mutex_": [["A", "B"]]}, 1),
])
def test_audit_local_minor_zero_generator_variants_are_rejected(spec, expected_count):
    assert count_combinations([spec]) == expected_count
    assert expand_spec([spec]) == []
    with pytest.raises(ValueError, match="Generator expansion produced no pipeline configurations"):
        PipelineConfigs([spec])


@pytest.mark.parametrize("steps", [[], [Ridge()], [{"branch": [[{"_or_": ["A", "B"], "pick": 3}]]}]])
def test_audit_local_minor_non_generator_and_branch_bypass_contracts_remain(steps):
    assert not PipelineConfigs._has_gen_keys(steps)
    config = PipelineConfigs(steps)
    assert len(config.steps) == 1
    assert config.generator_choices == [[]]
    assert not config.has_configurations


@pytest.mark.parametrize("shape", ["list", "steps", "pipeline"])
def test_validator_accepts_loader_pipeline_forms(tmp_path, shape):
    import json

    from nirs4all.config.validator import validate_config_file, validate_pipeline_config

    steps = [{"class": "sklearn.linear_model.Ridge"}]
    config = steps if shape == "list" else {shape: steps}
    path = tmp_path / "pipeline.json"
    path.write_text(json.dumps(config))
    assert validate_pipeline_config(config)[0]
    assert validate_config_file(str(path))[0]
    assert validate_config_file(str(path), config_type="pipeline")[0]


def test_augmentation_count_does_not_trigger_generator_expansion():
    step = {"sample_augmentation": {"count": 2, "transformers": []}}
    assert not PipelineConfigs._has_gen_keys([step])


def test_yaml_mapping_uses_pipeline_list(tmp_path):
    text = "pipeline:\n  - class: sklearn.linear_model.Ridge\n"
    assert len(PipelineConfigs(text).steps[0]) == 1
    path = tmp_path / "pipeline.YAML"
    path.write_text(text)
    assert PipelineConfigs(str(path)).steps == PipelineConfigs(text).steps
    with pytest.raises(ValueError, match="Pipeline YAML must contain"):
        PipelineConfigs("configs/my_pipeline")


@pytest.mark.parametrize("value", ["./x.csv", "../ref/y.csv", ".5", "./ckpt"])
def test_relative_parameter_strings_roundtrip(value):
    assert serialize_component(value) == value
    assert deserialize_component(value) == value


def test_numeric_tuple_range_does_not_become_endpoint_choices():
    step = {"model": Ridge(), "finetune_params": {"model_params": {"alpha": (1, 5), "max_iter": [1, 5]}}}
    params = PipelineConfigs([step]).steps[0][0]["finetune_params"]["model_params"]
    assert params["alpha"] == {"type": "int", "min": 1, "max": 5}
    assert params["max_iter"] == [1, 5]
    import optuna

    trial = optuna.trial.FixedTrial({"alpha": 3, "max_iter": 5})
    sampled, _ = OptunaManager().sample_hyperparameters(trial, {"model_params": params})
    assert sampled == {"alpha": 3, "max_iter": 5}
