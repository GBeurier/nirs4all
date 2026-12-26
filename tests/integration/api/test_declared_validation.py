"""Run a declared validation split through the public host and the owner FoldSet."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.operators.models.meta import MetaModel
from nirs4all.operators.models.residual import ResidualModel


def _measurements():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(36, 5))
    y = x @ np.arange(1., 6.) + rng.normal(0, .1, 36)
    return x, y


def test_a_meta_model_alone_has_no_predictions_to_read(tmp_path):
    x, y = _measurements()
    with pytest.raises(ValueError, match="no model comes before this merge"):
        nirs4all.run([{"model": MetaModel(Ridge())}], (x, y, {"train": 24, "val": [24, 25]}), workspace_path=tmp_path, verbose=0)


def test_a_residual_model_never_learns_from_the_declared_validation(tmp_path):
    """Its inner folds are made of the training rows. 1.10 refused this recipe."""
    x, y = _measurements()
    predicted = []
    for number, shift in enumerate((0, 1000)):
        changed = y.copy()
        changed[[24, 25]] += shift
        recipe = [{"model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)}]
        result = nirs4all.run(recipe, (x, changed, {"train": 24, "val": [24, 25]}), workspace_path=tmp_path / str(number), verbose=0)
        rows = result.predictions.filter_predictions(partition="val", fold_id="fold0")
        (validation,) = (row for row in rows if row["model_id"] == result.final["model_id"])
        assert sorted(validation["sample_indices"]) == [24, 25]
        predicted.append(np.ravel(validation["y_pred"]))
    np.testing.assert_array_equal(*predicted)


@pytest.mark.parametrize(("split", "steps", "reason"), [
    ({"train": 24, "val": [23, 24]}, [Ridge()], "disjoint"),
    ({"train": 24, "val": []}, [Ridge()], "nonempty"),
])
def test_declared_holdout_conflicts_fail_before_fit(monkeypatch, tmp_path, split, steps, reason):
    x, y = _measurements()
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("fitted a conflicting holdout"))
    with pytest.raises(ValueError, match=reason):
        nirs4all.run(steps, (x, y, split), workspace_path=tmp_path, verbose=0)
