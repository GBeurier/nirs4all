"""The small PyTorch network `structural_mlp` in a recipe."""

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models.pytorch.mlp import structural_mlp

pytest.importorskip("torch")
pytestmark = pytest.mark.torch


def test_a_search_of_the_hidden_units_runs(tmp_path):
    x = np.random.default_rng(0).normal(size=(40, 6))
    y = x[:, 0] - x[:, 1]
    recipe = [KFold(2), {
        "model": structural_mlp, "model_params": {"hidden_units": 8}, "train_params": {"epochs": 60, "lr": 0.02},
        "finetune_params": {"n_trials": 2, "approach": "grouped", "model_params": {"hidden_units": [4, 16]}},
    }]
    result = nirs4all.run(recipe, (x, y), verbose=0, save_artifacts=False, random_state=1)
    assert result.best.score() < 0.5 * y.std()
    path = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(path, x).predicted), np.ravel(result.predict(x).predicted), rtol=1e-6)


def test_the_layers_have_the_asked_sizes():
    layers = structural_mlp((2, 5), hidden_units=3)
    assert [tuple(weights.shape) for weights in layers.parameters()] == [(3, 10), (3,), (1, 3), (1,)]
    with pytest.raises(ValueError, match="from 1 to 128"):
        structural_mlp((1, 5), hidden_units=0)
