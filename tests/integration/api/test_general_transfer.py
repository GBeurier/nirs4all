"""Public transfer must freeze captured transforms and train only the new model."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import numbers


def test_transfer_trains_on_the_training_rows_when_the_data_declare_validation_and_test_rows(tmp_path):
    rng = np.random.default_rng(17)
    x, new = rng.normal(size=(60, 6)), rng.normal(size=(60, 6)) + 1
    y, new_y = x[:, 0] + 3, new[:, 1] - 2
    with nirs4all.run([StandardScaler(), Ridge()], (x, y), workspace_path=tmp_path / "source", verbose=0, save_charts=False) as source:
        bundle = source.export(tmp_path / "source.n4a")
    data = {"train_x": new[:30], "train_y": new_y[:30], "val_x": new[30:40], "val_y": new_y[30:40], "test_x": new[40:], "test_y": new_y[40:]}
    with pytest.warns(UserWarning, match="learns from 30 of 40 training rows"):
        result = nirs4all.retrain(bundle, data, mode="transfer", verbose=0, save_charts=False)
    with result:
        exported = result.export(tmp_path / "transfer.n4a")
    scaler = StandardScaler().fit(x)
    expected = Ridge().fit(scaler.transform(new[:30]), new_y[:30]).predict(scaler.transform(x))
    np.testing.assert_allclose(numbers(nirs4all.predict(exported, x).predicted), expected, atol=1e-6)


def test_transfer_keeps_the_classes_of_a_classifier(tmp_path):
    rng = np.random.default_rng(4)
    x, new = rng.normal(size=(60, 4)), rng.normal(size=(60, 4)) + 1
    y, new_y = np.where(x[:, 0] > 0, 7, 3), np.where(new[:, 1] > 1, 7, 3)
    options = {"verbose": 0, "save_charts": False}
    source = nirs4all.run([StandardScaler(), LogisticRegression()], (x, y), workspace_path=tmp_path, **options)
    result = nirs4all.retrain(source, (new, new_y), mode="transfer", **options)
    scaler = StandardScaler().fit(x)
    expected = LogisticRegression().fit(scaler.transform(new), new_y)
    for model in (result, result.export(tmp_path / "transfer.n4a")):
        prediction = nirs4all.predict(model, x)
        assert [int(name) for name in prediction.classes] == [3, 7]
        np.testing.assert_array_equal(numbers(prediction.predicted), expected.predict(scaler.transform(x)))
        np.testing.assert_allclose(prediction.probabilities, expected.predict_proba(scaler.transform(x)), atol=1e-6)
        np.testing.assert_allclose(prediction.probabilities.sum(axis=1), 1)


def test_a_full_retraining_keeps_the_empty_steps_of_a_pipeline(tmp_path):
    rng = np.random.default_rng(5)
    x, new = rng.normal(size=(40, 4)), rng.normal(size=(40, 4)) * 3
    y, new_y = x[:, 0], new[:, 1] - new[:, 2]
    model = Pipeline([("scale", StandardScaler()), ("same", "passthrough"), ("none", None), ("ridge", Ridge())])
    options = {"verbose": 0, "save_charts": False}
    source = nirs4all.run([model], (x, y), workspace_path=tmp_path, **options)
    moved = nirs4all.retrain(source, (new, new_y), mode="transfer", **options)
    again = nirs4all.retrain(moved, (new, new_y), mode="full", **options)
    expected = clone(model).fit(new, new_y).predict(x)
    for result in (moved, again):
        np.testing.assert_allclose(numbers(nirs4all.predict(result, x).predicted), expected, atol=1e-6)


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
    np.testing.assert_allclose(numbers(nirs4all.predict(archive, old).predicted), Ridge().fit(merged, target).predict(rows), rtol=1e-4, atol=1e-5)
