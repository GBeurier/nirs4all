"""The searches of ``finetune_params``: on the result, and read again from the workspace."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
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
    assert list(result.tuning_best_params) == ["ridge.alpha"]


def test_the_storage_address_is_not_copied(tmp_path) -> None:
    address = f"sqlite:///{tmp_path}/secret.db"
    result = _run(tmp_path / "workspace", [KFold(3), _ridge({"alpha": ("float_log", 1e-3, 1e2)}, storage=address, study_name="a")])
    assert "secret.db" not in str(result.searches)
