"""Arrays and actions that a run refuses before a fit."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all


def test_run_rejects_mismatched_tuple_row_counts(tmp_path):
    x = np.arange(60, dtype=np.float64).reshape(15, 4)
    y = np.arange(12, dtype=np.float64)
    project = tmp_path / "project"
    with pytest.raises(ValueError, match="X and y must have the same number of rows"):
        nirs4all.run([KFold(3), PLSRegression(n_components=2)], (x, y, {"train": 10}), workspace_path=project)
    assert not project.exists()


def test_an_unknown_feature_augmentation_action_is_refused_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(PLSRegression, "fit", lambda *args, **kwargs: pytest.fail("unexpected model fit"))
    x = np.random.default_rng(42).uniform(0.1, 2, (24, 8))
    recipe = [{"feature_augmentation": [MinMaxScaler()], "action": "append"}, KFold(3), {"model": PLSRegression(n_components=2)}]
    with pytest.raises(ValueError, match=r"invalid feature_augmentation action 'append'; must be one of \['add', 'extend', 'replace'\]"):
        nirs4all.run(recipe, (x, x[:, 0]), workspace_path=tmp_path, save_charts=False, verbose=0)
