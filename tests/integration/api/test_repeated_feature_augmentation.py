"""Repeated feature augmentation retains CV and captured REFIT semantics."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


@pytest.mark.parametrize("action", ["extend", "add", "replace"])
def test_repeated_channels_cv_and_export_match_independent_oracle(tmp_path, monkeypatch, action):
    import nirs4all
    from nirs4all.data import SpectroDataset

    X = np.random.default_rng(314).normal(size=(39, 6)).astype(np.float32)
    y = 2 * X[:, 0] - X[:, 4] + np.arange(39, dtype=np.float32) * 0.007
    unseen = np.random.default_rng(315).normal(size=(7, 6)).astype(np.float32)
    dataset = SpectroDataset("repeated_channels")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(y)

    def design(train, prediction):
        chains = [[], [StandardScaler()], [RobustScaler()]]
        if action != "extend":
            chains.append([StandardScaler(), RobustScaler()])
        if action == "replace":
            chains = chains[2:]
        train_blocks, predicted_blocks = [], []
        for chain in chains:
            fitted = make_pipeline(*chain, MinMaxScaler()).fit(train)
            train_blocks.append(fitted.transform(train))
            predicted_blocks.append(fitted.transform(prediction))
        return np.hstack(train_blocks), np.hstack(predicted_blocks)

    errors = []
    for train, val in KFold(3).split(X):
        train_X, val_X = design(X[train], X[val])
        predicted = Ridge().fit(train_X, y[train]).predict(val_X)
        errors.extend((predicted - y[val]) ** 2)
    train_X, unseen_X = design(X, unseen)
    expected = Ridge().fit(train_X, y).predict(unseen_X)
    result = nirs4all.run([
        {"feature_augmentation": [StandardScaler], "action": "extend"},
        {"feature_augmentation": [RobustScaler], "action": action},
        MinMaxScaler(), KFold(3), Ridge(),
    ], dataset, workspace_path=tmp_path / "workspace", verbose=0, save_charts=False)
    try:
        np.testing.assert_allclose(result.best.score(), np.sqrt(np.mean(errors)), rtol=1e-5, atol=1e-6)
        archive = result.export(tmp_path / "channels.n4a")
        predicted = nirs4all.predict(archive, unseen)
        np.testing.assert_allclose(np.asarray(predicted.predicted).ravel(), expected, rtol=1e-5, atol=1e-6)
    finally:
        result.close()
