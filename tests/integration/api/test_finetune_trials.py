"""The searches of ``finetune_params``: on the result, and read again from the workspace."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all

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
    assert list(result.tuning_best_params) == ["ridge__alpha"]
