"""Run a declared validation split through the public host and the owner FoldSet."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.meta import MetaModel
from nirs4all.operators.models.residual import ResidualModel


def _measurements():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(36, 5))
    y = x @ np.arange(1., 6.) + rng.normal(0, .1, 36)
    return x, y


def test_tuple_with_validation_alone_does_not_infer_test_or_force_refit(tmp_path: Path):
    x, y = _measurements()
    validation = [27, 24, 25]
    data = (x, y, {"train": 24, "val": validation})
    with nirs4all.run([Ridge()], data, refit=False, workspace_path=tmp_path, verbose=0) as result:
        rows = result.predictions.to_dicts()
    assert {row["partition"] for row in rows} == {"train", "val"}
    assert all(row["fold_id"] != "final" for row in rows)
    row, = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == "fold0"]
    original = np.asarray(validation)[np.asarray(row["sample_indices"]) - 24]
    assert sorted(original) == sorted(validation)
    np.testing.assert_array_equal(np.ravel(row["y_true"]), y[original])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), Ridge().fit(x[:24], y[:24]).predict(x[original]), atol=2e-6, rtol=0)


@pytest.mark.parametrize("model", [MetaModel(Ridge()), ResidualModel(base=Ridge(), learner=Ridge())])
def test_declared_validation_cannot_be_consumed_as_stacking_input(tmp_path, model):
    x, y = _measurements()
    with pytest.raises(ValueError, match=r"run/unsupported_shape.*inner folds independent"):
        nirs4all.run([{"model": model}], (x, y, {"train": 24, "val": [24, 25]}), workspace_path=tmp_path, verbose=0)


@pytest.mark.parametrize(("split", "steps", "reason"), [
    ({"train": 24, "val": [23, 24]}, [Ridge()], "disjoint"),
    ({"train": 24, "val": []}, [Ridge()], "nonempty"),
    ({"train": 24, "val": [27, 28]}, [KFold(2), Ridge()], "second outer splitter"),
])
def test_declared_holdout_conflicts_fail_before_fit(monkeypatch, tmp_path, split, steps, reason):
    x, y = _measurements()
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("fitted a conflicting holdout"))
    with pytest.raises(ValueError, match=reason):
        nirs4all.run(steps, (x, y, split), workspace_path=tmp_path, verbose=0)
