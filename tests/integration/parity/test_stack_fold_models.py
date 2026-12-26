"""New rows of a stack that reads the models of the folds, against the same stack in scikit-learn."""

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models import MetaModel, StackingConfig

RNG = np.random.default_rng(3)
X, NEW = RNG.normal(size=(60, 6)), RNG.normal(size=(8, 6))
Y = X @ np.array([1.0, -2.0, 0.5, 0.0, 0.0, 1.0]) + np.sin(3 * X[:, 0]) + RNG.normal(scale=0.1, size=60)


def bases():
    return [Ridge(5.0), ExtraTreesRegressor(20, random_state=0)]


@pytest.mark.parametrize("rule", ["mean", "weighted_mean", "best_fold"])
def test_new_rows_read_the_fold_models(tmp_path, rule):
    split = KFold(3)
    meta = MetaModel(Ridge(0.1), stacking_config=StackingConfig(test_aggregation=rule))
    with nirs4all.run([split, *bases(), {"model": meta}], (X, Y), workspace_path=tmp_path / "workspace") as result:
        path = result.export(tmp_path / "stack.n4a")

    states = nirs4all.inspect_n4a(path)["training"]["outcome"]["execution_bundle"]["refit_artifacts"]
    folds = [state.get("fold_id") for state in states]
    # The two base models of each fold, or the best fold of each one, then the final models.
    assert (len(folds) - folds.count(None), folds.count(None)) == (2 if rule == "best_fold" else 6, 3)

    held, new = np.empty((60, 2)), np.empty((8, 2))
    for column, base in enumerate(bases()):
        said, errors = [], []
        for train, out in split.split(X):
            fitted = base.fit(X[train], Y[train])
            held[out, column] = fitted.predict(X[out])
            errors.append(np.sqrt(np.mean((held[out, column] - Y[out]) ** 2)))
            said.append(fitted.predict(NEW))
        weights = {"mean": np.ones(3), "weighted_mean": 1 / np.array(errors), "best_fold": np.array(errors) == min(errors)}[rule]
        new[:, column] = np.average(said, axis=0, weights=weights)
    expected = Ridge(0.1).fit(held, Y).predict(new)
    np.testing.assert_allclose(nirs4all.predict(path, NEW).y_pred.ravel(), expected, atol=1e-9)
