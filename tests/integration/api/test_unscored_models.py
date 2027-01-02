"""A model whose outputs no target scores: `prediction_names` names them."""

from __future__ import annotations

import n4m.roles as roles
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all

RNG = np.random.default_rng(0)
X = RNG.normal(size=(40, 8))
TIMES = np.c_[np.exp(X[:, 0]) + 0.1, (RNG.random(40) > 0.3).astype(float)]
NEW = X[:5] + 0.01


def risk(rows, new):
    """The scaler and the survival model, without a pipeline."""
    scaler = roles.StandardScale().fit(X[rows])
    return np.ravel(roles.PLSCox().fit(scaler.transform(X[rows]), TIMES[rows]).predict(scaler.transform(new)))


def test_a_survival_model_gives_its_risk_for_each_fold_and_predicts(tmp_path):
    folds = KFold(3)
    result = nirs4all.run([folds, roles.StandardScale(), roles.PLSCox()], (X, TIMES), prediction_names=["risk"], save_artifacts=False, verbose=0)
    blocks = result.transformed
    assert [block.prediction_names for block in blocks] == [["risk"]] * 4
    assert blocks[-1].fold_id == "final"
    for block, (train, held) in zip(blocks, folds.split(X), strict=False):
        order = np.argsort([int("".join(filter(str.isdigit, name))) for name in block.sample_ids])
        np.testing.assert_allclose(np.ravel(block.values)[order], risk(train, X[held]), rtol=1e-9)
    everything = np.arange(40)
    np.testing.assert_allclose(np.ravel(result.predict(NEW).predicted), risk(everything, NEW), rtol=1e-12)
    file = result.export(tmp_path / "risk.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(file, NEW).predicted), risk(everything, NEW), rtol=1e-12)
    again = nirs4all.retrain(file, (X[:30], TIMES[:30]))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(again, NEW).predicted), risk(everything[:30], NEW), rtol=1e-12)


@pytest.mark.parametrize("names, model", [(["a", "a"], Ridge()), ([], Ridge()), (["a", "b"], {"_or_": [Ridge(1.0), Ridge(2.0)]})])
def test_the_names_belong_to_one_fixed_model(names, model):
    with pytest.raises(ValueError, match="unique output names and one fixed model"):
        nirs4all.run([KFold(3), model], (X, TIMES), prediction_names=names, save_artifacts=False, verbose=0)


def test_a_model_with_other_outputs_names_the_option():
    with pytest.raises(ValueError, match="prediction_names"):
        nirs4all.run([KFold(3), roles.PLSCox()], (X, TIMES), save_artifacts=False, verbose=0)
