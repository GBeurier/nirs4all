"""Keep the generator sample's alternatives intact across SDK normalization."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from nirs4all.pipeline.config.component_serialization import deserialize_component, serialize_component
from nirs4all.pipeline.config.generator import count_combinations, expand_spec
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
from nirs4all.pipeline.dagml.steps import _expand_operator_generators


def test_generator_syntax_recipe_expands_one_model_per_preprocessing_choice() -> None:
    path = Path(__file__).resolve().parents[3] / "examples/pipeline_samples/06_generator_syntax.json"
    steps = json.loads(path.read_text(encoding="utf-8"))["pipeline"]
    assert count_combinations(steps) == 34
    assert [choice["class"] for choice in steps[2]["_or_"]] == [
        "nirs4all.operators.transforms.StandardNormalVariate",
        "n4m:preprocessing.scatter.msc",
        "n4m:preprocessing.baselines.detrend",
    ]
    assert steps[2]["count"] == 2 and steps[2]["_seed_"] == 42
    variants = expand_spec(steps)
    assert variants == expand_spec(steps, seed=7)  # The recipe fixes its own sampling seed.
    assert len(variants) == 34

    # Runtime deserialization changes the representation of bare class references.
    # Check the final operators too: a sibling comment or static grid parameters
    # can change which generator strategy dispatches at that boundary.
    lowered = _expand_operator_generators(deserialize_component(steps))
    normalized = serialize_component(lowered)
    assert normalized == serialize_component(deserialize_component(variants))
    assert normalized == serialize_component(deserialize_component(PipelineConfigs(steps).steps))

    for offset in (0, 17):
        group = variants[offset:offset + 17]
        preprocessing = group[0][2]
        for scaler, target, transform, split, _ in group:
            assert scaler == {"class": "sklearn.preprocessing.MinMaxScaler"}
            assert target == {"y_processing": {"class": "sklearn.preprocessing.StandardScaler"}}
            assert transform == preprocessing
            assert split == {"class": "sklearn.model_selection.ShuffleSplit", "params": {"n_splits": 3, "test_size": 0.25, "random_state": 42}}

        models = [variant[-1]["model"] for variant in group]
        assert [model["class"].split(".")[-1] for model in models] == ["PLSRegression"] * 5 + ["Ridge"] * 5 + ["RandomForestRegressor"] * 4 + ["ElasticNet"] * 3
        assert [model["params"]["n_components"] for model in models[:5]] == [2, 5, 8, 11, 14]
        # LogRangeStrategy publishes 12 significant digits.
        assert [model["params"]["alpha"] for model in models[5:10]] == [float(f"{v:.12g}") for v in np.geomspace(0.001, 100, 5)]
        forest = [model["params"] for model in models[10:14]]
        assert {(p["n_estimators"], p["max_depth"], p["random_state"]) for p in forest} == set(product([50, 100], [5, 10], [42]))
        assert [model["params"] for model in models[14:]] == [{"alpha": 0.1, "l1_ratio": ratio} for ratio in (0.2, 0.5, 0.8)]
    assert variants[0][2] != variants[17][2]
