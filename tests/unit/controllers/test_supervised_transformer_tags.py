"""Supervised transform dispatch supports both public sklearn and legacy tags."""

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSSVD, PLSRegression
from sklearn.feature_selection import SelectFdr, SelectKBest, SequentialFeatureSelector
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.model_selection import KFold
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.preprocessing import StandardScaler, TargetEncoder

import nirs4all
from nirs4all.controllers.transforms.transformer import TransformerMixinController
from nirs4all.workspace.store import WorkspaceStore


@pytest.mark.parametrize("operator", [
    SelectFdr(), SelectKBest(), SequentialFeatureSelector(Ridge()), PLSSVD(),
    NeighborhoodComponentsAnalysis(), TargetEncoder(),
])
def test_structured_tags_supply_y_to_supervised_operators(operator):
    assert TransformerMixinController._uses_y(operator)


def test_unsupervised_transform_stays_unsupervised():
    assert not TransformerMixinController._requires_y(StandardScaler())


def test_custom_legacy_tags_remain_supported():
    class Legacy:
        def _more_tags(self):
            return {"requires_y": True}

    assert TransformerMixinController._requires_y(Legacy())


def test_opaque_score_callback_still_receives_targets():
    class SelectorWithOpaqueScore:
        score_func = np.add

        def fit(self, X, y=None):
            return self

    assert TransformerMixinController._uses_y(SelectorWithOpaqueScore())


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

    def fit_on_training_rows(self, features, labels, *args, **kwargs):
        np.testing.assert_array_equal(features, X[:32])
        np.testing.assert_array_equal(np.asarray(labels).ravel(), y[:32])
        fit_calls.append(len(features))
        return original_fit(self, features, labels, *args, **kwargs)

    monkeypatch.setattr(type(transformer), "fit", fit_on_training_rows)
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="supervised-transform")
    with nirs4all.run([selector, RidgeClassifier()], (X, y, {"train": 32}), engine="dag-ml",
                      workspace_path=project, verbose=0, save_charts=False) as result:
        row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        np.testing.assert_array_equal(row["sample_indices"], np.arange(32, 40))
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), y[32:])
        assert np.isfinite(np.asarray(row["y_pred"])).all()
        assert len(row["y_pred"]) == 8
        np.testing.assert_array_equal(np.asarray(row["y_pred"]).ravel(), expected)
        sample_ids = row["metadata"]["physical_sample_id"]

    with WorkspaceStore.open_readonly(project) as workspace:
        restored = workspace.get_prediction(row["id"], load_arrays=True)
    assert restored["sample_ids"] == sample_ids
    np.testing.assert_array_equal(restored["sample_indices"], np.arange(32, 40))
    np.testing.assert_array_equal(restored["y_true"].ravel(), y[32:])
    np.testing.assert_array_equal(restored["y_pred"].ravel(), expected)
    assert fit_calls == [32]


@pytest.mark.parametrize("operator", [PLSRegression(n_components=2), KMeans(n_clusters=3, random_state=19)])
def test_explicit_transform_uses_only_x_scores_in_cv_and_cold_prediction(tmp_path, operator):
    features = np.random.default_rng(42).normal(size=(42, 5)).astype(np.float32)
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
            row, = run.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
            np.testing.assert_array_equal(row["sample_indices"], test)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oracle(train, test), atol=1e-6, rtol=0)
        final, = run.predictions.filter_predictions(partition="train", fold_id="final", load_arrays=True)

    test = np.array([4, 17, 0, 3])
    ids = [f"cold-{index}" for index in test]
    cold = nirs4all.predict(chain_id=final["chain_id"], workspace_path=tmp_path,
                           data={"X": features[test], "sample_ids": ids}, trust_host_state=True, verbose=0)
    np.testing.assert_array_equal(cold.sample_ids, ids)
    np.testing.assert_allclose(np.ravel(cold.y_pred), oracle(np.arange(len(features)), test), atol=1e-6, rtol=0)
