"""The sample of the generators gives the models that its description counts."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import nirs4all


@pytest.mark.parametrize("seed", [None, 7])
def test_each_preprocessing_meets_the_same_models(seed: int | None) -> None:
    path = Path(__file__).resolve().parents[3] / "examples/pipeline_samples/06_generator_syntax.json"
    steps = json.loads(path.read_text(encoding="utf-8"))["pipeline"]
    variants = nirs4all.generate_variants(steps, random_state=seed)
    assert nirs4all.expand_recipe(steps, stop=0)["total_count"] == len(variants) == 34
    chosen = [variant[2] for variant in variants]
    assert chosen == [chosen[0]] * 17 + [chosen[17]] * 17 and chosen[0] != chosen[17]
    # The step has a seed of its own, so the one of the call does not change the choice.
    assert chosen == [variant[2] for variant in nirs4all.generate_variants(steps, random_state=1)]
    assert all(one in steps[2]["_or_"] for one in chosen)
    for group in (variants[:17], variants[17:]):
        models = [variant[-1]["model"] for variant in group]
        names = [model["class"].rpartition(".")[2] for model in models]
        assert names == ["PLSRegression"] * 5 + ["Ridge"] * 5 + ["RandomForestRegressor"] * 4 + ["ElasticNet"] * 3
        params = [model["params"] for model in models]
        assert [one["n_components"] for one in params[:5]] == [2, 5, 8, 11, 14]
        np.testing.assert_allclose([one["alpha"] for one in params[5:10]], np.geomspace(0.001, 100, 5), rtol=1e-11)
        forests = [(one["n_estimators"], one["max_depth"], one["random_state"]) for one in params[10:14]]
        assert sorted(forests) == list(product([50, 100], [5, 10], [42]))
        assert params[14:] == [{"alpha": 0.1, "l1_ratio": ratio} for ratio in (0.2, 0.5, 0.8)]
        assert all(variant[:2] + variant[3:4] == steps[:2] + steps[3:4] for variant in group)
