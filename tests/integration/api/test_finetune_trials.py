"""The searches of ``finetune_params``: on the result, and read again from the workspace."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import searches

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(3)
X = RNG.normal(size=(48, 12)).cumsum(1)
Y = X[:, 5] * 0.4 + RNG.normal(size=48) * 0.2


def _ridge(space, **options):
    return {"model": Ridge(), "finetune_params": {"n_trials": 5, "sampler": "random", "seed": 3, "model_params": space, **options}}


def _run(path, pipeline, data=(X, Y)):
    return nirs4all.run(pipeline, data, workspace_path=path, save_charts=False, verbose=0)


@pytest.mark.parametrize("space", [{"ridge__alpha": ("float", 0.1, 5.0)}, {"ridge": {"alpha": ("float", 0.1, 5.0)}}], ids=["flat", "nested"])
def test_a_step_parameter_has_one_name(tmp_path, space) -> None:
    model = {**_ridge(space), "model": make_pipeline(StandardScaler(), Ridge())}
    result = _run(tmp_path, [KFold(3), model])
    assert list(result.best.search["params"]) == ["ridge__alpha"]


def test_the_searches_of_every_recipe_are_listed_and_the_best_values_are_those_of_the_best(tmp_path) -> None:
    x = np.random.default_rng(3).normal(size=(30, 5))
    y = 10 * x[:, 0] - x[:, 1]
    steps = [[KFold(3), {"model": Ridge(), "finetune_params": {"sampler": "grid", "n_trials": 2, "model_params": {"alpha": values}}}] for values in ([100.0, 200.0], [0.1, 0.2])]
    with nirs4all.run(steps, (x, y), verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path) as result:
        # One search for each fold and one for the final model, in each recipe.
        runs = [search["run"] for search in searches(result)]
        assert [runs.count(run) for run in dict.fromkeys(runs)] == [4, 4] and result.best.run == runs[-1]
        assert result.best.search["params"] == {"alpha": 0.1}
