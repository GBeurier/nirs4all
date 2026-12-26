"""Run a declared validation split through the public host and the owner FoldSet."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.operators.models.meta import MetaModel
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.pipeline.dagml.rt import RtError


def _measurements():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(36, 5))
    y = x @ np.arange(1., 6.) + rng.normal(0, .1, 36)
    return x, y


@pytest.mark.parametrize("model", [MetaModel(Ridge()), ResidualModel(base=Ridge(), learner=Ridge())])
def test_declared_validation_cannot_be_consumed_as_stacking_input(tmp_path, model):
    x, y = _measurements()
    with pytest.raises(RtError, match=r"run/unsupported_shape.*inner folds independent"):
        nirs4all.run([{"model": model}], (x, y, {"train": 24, "val": [24, 25]}), workspace_path=tmp_path, verbose=0)


@pytest.mark.parametrize(("split", "steps", "reason"), [
    ({"train": 24, "val": [23, 24]}, [Ridge()], "disjoint"),
    ({"train": 24, "val": []}, [Ridge()], "nonempty"),
])
def test_declared_holdout_conflicts_fail_before_fit(monkeypatch, tmp_path, split, steps, reason):
    x, y = _measurements()
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("fitted a conflicting holdout"))
    with pytest.raises(ValueError, match=reason):
        nirs4all.run(steps, (x, y, split), workspace_path=tmp_path, verbose=0)
