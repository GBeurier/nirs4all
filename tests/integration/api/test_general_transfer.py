"""Public transfer must freeze captured transforms and train only the new model."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all


def test_transfer_trains_on_the_training_rows_when_the_data_declare_validation_and_test_rows(tmp_path):
    rng = np.random.default_rng(17)
    x, new = rng.normal(size=(60, 6)), rng.normal(size=(60, 6)) + 1
    y, new_y = x[:, 0] + 3, new[:, 1] - 2
    with nirs4all.run([StandardScaler(), Ridge()], (x, y), workspace_path=tmp_path / "source", verbose=0, save_charts=False) as source:
        bundle = source.export(tmp_path / "source.n4a")
    data = {"train_x": new[:30], "train_y": new_y[:30], "val_x": new[30:40], "val_y": new_y[30:40], "test_x": new[40:], "test_y": new_y[40:]}
    with pytest.warns(UserWarning, match="10 rows of .* validation set"):
        result = nirs4all.retrain(bundle, data, mode="transfer", verbose=0, save_charts=False)
    with result:
        exported = result.export(tmp_path / "transfer.n4a")
    scaler = StandardScaler().fit(x)
    expected = Ridge().fit(scaler.transform(new[:30]), new_y[:30]).predict(scaler.transform(x))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(exported, x).y_pred), expected, atol=1e-6)


def test_transfer_keeps_the_fitted_branches_of_a_feature_merge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(8)
    old, new = rng.normal(size=(36, 5)), rng.normal(size=(24, 5)) + 1
    target = 2 * new[:, 3] - new[:, 0]
    with nirs4all.run([KFold(3), {"branch": [[StandardScaler()], [PCA(2)]]}, {"merge": "features"}, {"model": Ridge()}],
                      (old, old[:, 0]), verbose=0, save_charts=False) as first:
        source = first.export(tmp_path / "source.n4a")
    with nirs4all.retrain(source, (new, target), mode="transfer", verbose=0, save_charts=False) as result:
        archive = result.export(tmp_path / "transferred.n4a")
    scaler, pca = StandardScaler().fit(old), PCA(2).fit(old)
    merged, rows = (np.hstack([scaler.transform(x), pca.transform(x)]) for x in (new, old))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, old).y_pred), Ridge().fit(merged, target).predict(rows), rtol=1e-4, atol=1e-5)
