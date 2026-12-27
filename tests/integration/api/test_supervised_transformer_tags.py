"""Supervised transform dispatch supports both public sklearn and legacy tags."""

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import SelectFdr, SequentialFeatureSelector
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace import open_workspace
from tests._core_reads import predict_stored


@pytest.mark.parametrize("selector", [
    {"class": "sklearn.feature_selection.SelectFdr"},
    SequentialFeatureSelector(Ridge(), n_features_to_select=2, cv=2),
])
def test_real_pipeline_passes_training_targets_to_selector(tmp_path, monkeypatch, selector):

    rng = np.random.default_rng(88)
    X = rng.normal(size=(40, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    transformer = SelectFdr() if isinstance(selector, dict) else clone(selector)
    transformed = transformer.fit_transform(X[:32], y[:32])
    expected = RidgeClassifier().fit(transformed, y[:32]).predict(transformer.transform(X[32:]))
    original_fit = type(transformer).fit
    fit_calls = []

    def fit_on_training_rows(self, X, y, *args, **kwargs):
        fit_calls.append((np.asarray(X), np.ravel(y)))
        return original_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(type(transformer), "fit", fit_on_training_rows)
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="supervised-transform")
    with nirs4all.run([selector, RidgeClassifier()], (X, y, {"train": 32}),
                      workspace_path=project, verbose=0, save_charts=False) as result:
        row, = result.predictions.filter_predictions(partition="test", fold_id="final")
        np.testing.assert_array_equal(row["sample_indices"], np.arange(32, 40))
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y[32:])
        assert np.isfinite(np.asarray(row["y_pred"])).all()
        assert len(row["y_pred"]) == 8
        np.testing.assert_array_equal(np.asarray(row["y_pred"]).ravel(), expected)
        sample_ids, run_id = row["sample_ids"], result.run_id

    with open_workspace(project) as workspace:
        restored, = workspace.predictions(run_id).filter_predictions(partition="test", fold_id="final")
    assert restored["sample_ids"] == sample_ids
    np.testing.assert_array_equal(restored["sample_indices"], np.arange(32, 40))
    np.testing.assert_array_equal(np.ravel(restored["y_true"]), y[32:])
    np.testing.assert_array_equal(np.ravel(restored["y_pred"]), expected)
    (features, labels), = [call for call in fit_calls if len(call[0]) == 32]
    np.testing.assert_array_equal(features, X[:32])
    np.testing.assert_array_equal(labels, y[:32])


@pytest.mark.parametrize("operator", [PLSRegression(n_components=2), KMeans(n_clusters=3, random_state=19)])
def test_explicit_transform_uses_only_x_scores_in_cv_and_cold_prediction(tmp_path, operator):
    features = np.random.default_rng(42).normal(size=(42, 5))
    labels = 3 * features[:, 0] - 2 * features[:, 2]
    split = KFold(2)

    def oracle(train, test):
        x_step = clone(operator).fit(features[train], labels[train])
        model = Ridge().fit(x_step.transform(features[train]), labels[train])
        return model.predict(x_step.transform(features[test]))

    with nirs4all.run([split, {"preprocessing": operator}, Ridge()], (features, labels),
                      workspace_path=tmp_path, verbose=0, save_charts=False) as run:
        assert run.get_models() == ["Ridge"]
        for fold, (train, test) in enumerate(split.split(features)):
            row, = run.predictions.filter_predictions(partition="val", fold_id=f"fold{fold}")
            np.testing.assert_array_equal(row["sample_indices"], test)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oracle(train, test), atol=1e-6, rtol=0)
        final, = run.predictions.filter_predictions(partition="train", fold_id="final")

    test = np.array([4, 17, 0, 3])
    ids = [f"cold-{index}" for index in test]
    cold = predict_stored(tmp_path, final["run_id"], {"X": features[test], "sample_ids": ids})
    np.testing.assert_array_equal(cold.sample_ids, ids)
    np.testing.assert_allclose(np.ravel(cold.y_pred), oracle(np.arange(len(features)), test), atol=1e-6, rtol=0)
