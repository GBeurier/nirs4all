"""Supervised transform dispatch supports both public sklearn and legacy tags."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import SelectFdr, SequentialFeatureSelector
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import open_workspace
from tests._core_reads import lines, numbers, predict_stored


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
    nirs4all.create_workspace(project, project_id="supervised-transform").close()
    with nirs4all.run([selector, RidgeClassifier()], (X, y, {"train": 32}),
                      workspace_path=project, verbose=0, save_charts=False) as result:
        row, = lines(result, partition="test", fold="refit")
        np.testing.assert_array_equal(row["positions"], np.arange(32, 40))
        np.testing.assert_array_equal(np.asarray(row["measured"]).ravel(), y[32:])
        assert np.isfinite(np.asarray(row["predicted"])).all()
        assert len(row["predicted"]) == 8
        np.testing.assert_array_equal(np.asarray(row["predicted"]).ravel(), expected)
        sample_ids, run_id = row["sample_ids"], result.best.run

    with open_workspace(project) as workspace:
        restored, = lines(workspace.results(run=run_id), partition="test", fold="refit")
    assert list(restored["sample_ids"]) == list(sample_ids)
    np.testing.assert_array_equal(restored["positions"], np.arange(32, 40))
    np.testing.assert_array_equal(np.ravel(restored["measured"]), y[32:])
    np.testing.assert_array_equal(np.ravel(restored["predicted"]), expected)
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
        assert [model.name for model in run.models] == ["Ridge"]
        for fold, (train, test) in enumerate(split.split(features)):
            row, = lines(run, partition="cv", fold=f"fold{fold}")
            np.testing.assert_array_equal(row["positions"], test)
            np.testing.assert_allclose(np.ravel(row["predicted"]), oracle(train, test), atol=1e-6, rtol=0)
        final, = lines(run, partition="train", fold="refit")

    test = np.array([4, 17, 0, 3])
    ids = [f"cold-{index}" for index in test]
    cold = predict_stored(tmp_path, final["run"], {"X": features[test], "sample_ids": ids})
    np.testing.assert_array_equal(cold.sample_ids, ids)
    np.testing.assert_allclose(numbers(cold.predicted), oracle(np.arange(len(features)), test), atol=1e-6, rtol=0)
