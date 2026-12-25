"""Historical source-merge spelling preserves source-local fitted transforms."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from nirs4all.data import SpectroDataset
from nirs4all.pipeline.dagml.detect import _detect_by_source_distinct_preproc_concat, _detect_separation_branch
from nirs4all.pipeline.dagml.rt import RtError
from tests._runner_guard import forbid_pipeline_runner

DOCUMENTED = {"sources": {"strategy": "concat", "sources": ["source_0", "source_1"], "on_incompatible": "error", "output_name": "spectra_and_markers", "preserve_source_info": True}}


@pytest.mark.parametrize("merge", ["concat", {"sources": "concat"}, DOCUMENTED], ids=["concat", "sources", "documented"])
def test_source_merge_matches_independent_fold_local_oracle(tmp_path, merge, monkeypatch):
    import nirs4all

    X = np.random.default_rng(82).normal(size=(36, 8)).astype(np.float32)
    y = 2.5 * X[:, 0] - X[:, 7] + np.arange(36) * 0.001
    dataset = SpectroDataset("sources")
    dataset.add_samples([X[:, :3], X[:, 3:]], {"partition": "train"})
    dataset.add_targets(y)
    pipeline = [KFold(3), {"branch": {"by_source": True,
        "steps": {"source_0": [StandardScaler()], "source_1": [MinMaxScaler()]}}}, {"merge": merge}, {"model": Ridge()}]
    forbid_pipeline_runner(monkeypatch)
    result = nirs4all.run(pipeline, dataset, workspace_path=tmp_path, save_charts=False, verbose=0)
    try:
        expected_errors = []
        for train, validation in KFold(3).split(X):
            first = StandardScaler().fit(X[train, :3])
            second = MinMaxScaler().fit(X[train, 3:])
            # SDK 1.6 concatenates each declared source exactly once. Historical
            # retained-tail fitted wrappers have a separate explicit True test.
            train_second = second.transform(X[train, 3:])
            val_second = second.transform(X[validation, 3:])
            model = Ridge().fit(np.hstack([first.transform(X[train, :3]), train_second]), y[train])
            predicted = model.predict(np.hstack([first.transform(X[validation, :3]), val_second]))
            expected_errors.extend((predicted - y[validation]) ** 2)
        assert result.execution_engine == "dag-ml"
        # cv_best's avg entry scores the pooled OOF rows, not a mean of RMSEs.
        np.testing.assert_allclose(result.cv_best_score, np.sqrt(np.mean(expected_errors)), rtol=1e-5, atol=1e-6)
        assert result.num_predictions > 0
        # All feature sources feed one fitted model and one set of scores.
        points = result.predictions.to_dicts(load_arrays=False)
        assert len({(row["partition"], row["fold_id"]) for row in points}) == len(points)
        from nirs4all.workspace.store import WorkspaceStore

        with WorkspaceStore.open_readonly(tmp_path) as store:
            (chain,) = store.query_chain_summaries().to_dicts()
            assert chain["producer_node"] == "model:source_concat"
            assert len(list(store.iter_prediction_records())) == len(points)
        archive = result.export(tmp_path / "sources.n4a")
        first, second = StandardScaler().fit(X[:, :3]), MinMaxScaler().fit(X[:, 3:])
        second_block = second.transform(X[:, 3:])
        final_X = np.hstack([first.transform(X[:, :3]), second_block])
        final_model = Ridge().fit(final_X, y)
        expected_final = final_model.predict(final_X)
        predicted_final = nirs4all.predict(archive, dataset, verbose=0)
        np.testing.assert_allclose(np.asarray(predicted_final.y_pred).ravel(), expected_final, rtol=1e-5, atol=1e-6)
        unseen_X = np.random.default_rng(83).normal(size=(7, 8)).astype(np.float32)
        unseen_second = second.transform(unseen_X[:, 3:])
        expected_unseen = final_model.predict(np.hstack([first.transform(unseen_X[:, :3]), unseen_second]))
        predicted_unseen = nirs4all.predict(archive, unseen_X, verbose=0)
        np.testing.assert_allclose(np.asarray(predicted_unseen.y_pred).ravel(), expected_unseen, rtol=1e-5, atol=1e-6)
    finally:
        result.close()


def test_historical_retained_source_wrapper_keeps_thirteen_column_oracle(tmp_path):
    """Previously fitted True wrappers retain the explicit historical design."""
    import joblib

    from nirs4all.pipeline.dagml.node_runner import _SourceConcatEstimator

    X = np.random.default_rng(82).normal(size=(36, 8)).astype(np.float32)
    y = 2.5 * X[:, 0] - X[:, 7] + np.arange(36) * 0.001
    for train, validation in KFold(3).split(X):
        first, second = StandardScaler().fit(X[train, :3]), MinMaxScaler().fit(X[train, 3:])
        train_second, val_second = second.transform(X[train, 3:]), second.transform(X[validation, 3:])
        model = Ridge().fit(np.hstack([first.transform(X[train, :3]), train_second, train_second]), y[train])
        expected = model.predict(np.hstack([first.transform(X[validation, :3]), val_second, val_second]))
        old = _SourceConcatEstimator(Ridge(), [[StandardScaler()], [MinMaxScaler()]], preserve_legacy_sources_after_merge=True)
        old.fit([X[train, :3], X[train, 3:]], y[train])
        assert old._model.n_features_in_ == 13
        np.testing.assert_allclose(old.predict(X[validation]), expected, rtol=1e-5, atol=1e-6)
    first, second = StandardScaler().fit(X[:, :3]), MinMaxScaler().fit(X[:, 3:])
    second_block = second.transform(X[:, 3:])
    model = Ridge().fit(np.hstack([first.transform(X[:, :3]), second_block, second_block]), y)
    old = _SourceConcatEstimator(Ridge(), [[StandardScaler()], [MinMaxScaler()]], preserve_legacy_sources_after_merge=True)
    old.fit([X[:, :3], X[:, 3:]], y)
    archive = tmp_path / "historical-thirteen-columns.joblib"
    joblib.dump(old, archive)
    restored = joblib.load(archive)
    assert restored._preserve_legacy_sources_after_merge is True
    assert restored._model.n_features_in_ == 13
    np.testing.assert_allclose(restored.predict(X), model.predict(np.hstack([first.transform(X[:, :3]), second_block, second_block])), rtol=1e-5, atol=1e-6)
    unseen = np.random.default_rng(83).normal(size=(7, 8)).astype(np.float32)
    unseen_second = second.transform(unseen[:, 3:])
    expected_unseen = model.predict(np.hstack([first.transform(unseen[:, :3]), unseen_second, unseen_second]))
    np.testing.assert_allclose(restored.predict(unseen), expected_unseen, rtol=1e-5, atol=1e-6)


def test_source_merge_does_not_admit_extra_unconsumed_options_or_row_separation():
    pipeline = [KFold(3), {"branch": {"by_source": True,
        "steps": {"source_0": [StandardScaler()], "source_1": [MinMaxScaler()]}}},
        {"merge": {"sources": "concat", "predictions": "mean"}}, {"model": Ridge()}]
    assert _detect_by_source_distinct_preproc_concat(pipeline, 2) is None
    row_pipeline = [KFold(3), {"branch": {"by_metadata": "site", "steps": [{"model": Ridge()}]}},
                    {"merge": {"sources": "concat"}}]
    assert _detect_separation_branch(row_pipeline) is None


def test_source_prefix_joined_selector_and_phase_controls(tmp_path, monkeypatch):
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.pipeline import make_pipeline

    import nirs4all

    x = np.random.default_rng(108).normal(size=(36, 8)).astype(np.float32)
    y = (x[:, 0] * 1.5 - x[:, 7]).astype(np.float32)
    data = SpectroDataset("ordered sources")
    data.add_samples([x[:, :3], x[:, 3:]], {"partition": "train"})
    data.add_targets(y)
    branches = {
        "source_1": [MinMaxScaler(feature_range=(2, 4))],
        "source_0": [StandardScaler(with_std=False)],
    }
    pipeline = [
        StandardScaler(with_mean=False), KFold(3),
        {"branch": {"by_source": True, "steps": branches}}, {"merge": "concat"},
        SelectKBest(f_regression, k=3),
        {"model": Ridge(0.1), "name": "joined", "train_params": {"alpha": 3.0}, "refit_params": {"alpha": 7.0}},
    ]
    fits = []
    fit = Ridge.fit

    def observe(self, X, y, **kwargs):
        fits.append((X.shape, self.alpha))
        return fit(self, X, y, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Ridge, "fit", observe)
        with nirs4all.run(pipeline, data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as trained:
            assert fits == [((24, 3), 3.0)] * 3 + [((36, 3), 7.0)]
            assert {row["model_name"] for row in trained.predictions.to_dicts()} == {"joined"}
            artifact = trained.export(tmp_path / "joined.n4a")
    left = make_pipeline(StandardScaler(with_mean=False), StandardScaler(with_std=False))
    right = make_pipeline(StandardScaler(with_mean=False), MinMaxScaler(feature_range=(2, 4)))
    merged = np.hstack([left.fit_transform(x[:, :3]), right.fit_transform(x[:, 3:])])
    model = make_pipeline(SelectKBest(f_regression, k=3), Ridge(7)).fit(merged, y)
    probe = x[::-1] + 1
    expected = model.predict(np.hstack([left.transform(probe[:, :3]), right.transform(probe[:, 3:])]))
    cold = nirs4all.predict(artifact, probe, verbose=0)
    np.testing.assert_allclose(np.ravel(cold.y_pred), expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("requirement", ["_requires_wavelengths", "_requires_source_blocks"])
def test_merged_matrix_cannot_claim_source_local_inputs(requirement):
    from nirs4all.pipeline.dagml.detect import _detect_source_concat_merge
    from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline

    transform = StandardScaler()
    setattr(transform, requirement, True)
    steps = [{"merge_sources": "concat"}, transform, KFold(3), {"model": Ridge()}]
    assert _detect_source_concat_merge(steps, 2) is None
    with pytest.raises(ValueError, match="supported full source concatenation"):
        check_host_pipeline(steps, n_sources=2)


def test_source_merge_before_target_processing_matches_hand_fits(tmp_path):
    """The first step reads each source, and the step after the merge reads the joined row."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import Normalizer

    import nirs4all

    rng = np.random.default_rng(3)
    x, y = rng.normal(2, 1, size=(12, 7)), np.arange(12.0) ** 2
    data = SpectroDataset("ordered sources")
    data.add_samples([x[:, :3], x[:, 3:]], {"partition": "train"})
    data.add_targets(y)
    pipeline = [Normalizer(), {"merge_sources": "concat"}, Normalizer("max"), {"y_processing": MinMaxScaler()}, KFold(3), {"model": Ridge()}]
    with nirs4all.run(pipeline, data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        score = result.cv_best_score
    rows = np.hstack([part / np.linalg.norm(part, axis=1, keepdims=True) for part in (x[:, :3], x[:, 3:])])
    rows /= np.abs(rows).max(axis=1, keepdims=True)
    held_out = cross_val_predict(TransformedTargetRegressor(Ridge(), transformer=MinMaxScaler()), rows, y, cv=KFold(3))
    np.testing.assert_allclose(score, np.sqrt(np.mean((held_out - y) ** 2)), rtol=1e-6)


def test_source_merge_preserves_explicit_transform_parameters():
    from nirs4all.pipeline.dagml.run_paths import _canonical_branch_step

    transform = StandardScaler(with_std=False)
    lowered = _canonical_branch_step({"preprocessing": transform}, "source:0")
    assert lowered["kind"] == "transform"
    assert lowered["params"] == transform.get_params(deep=False)


def test_source_concat_trials_fit_the_declared_recipe_on_inner_training_rows(tmp_path, monkeypatch):
    """The search must score the same feature recipe that the selected model will fit."""
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.model_selection import ShuffleSplit

    import nirs4all

    x = np.random.default_rng(42).standard_normal((36, 8)).astype(np.float32)
    y = (x[:, 0] + x[:, 5] - x[:, 7]).astype(np.float32)
    data = SpectroDataset("two sources")
    data.add_samples([x[:, :3], x[:, 3:]], {"partition": "train"})
    data.add_targets(y)
    steps = [
        {"branch": {"by_source": True, "steps": {
            "source_0": [StandardScaler()], "source_1": [MinMaxScaler(feature_range=(2, 4))],
        }}},
        {"merge": "concat"}, SelectKBest(f_regression, k=3), KFold(3),
        {"model": Ridge(), "finetune_params": {
            "n_trials": 2, "sampler": "grid", "approach": "single", "model_params": {"alpha": [0.1, 1.0]},
        }},
    ]
    seen = []
    fit = Ridge.fit

    def observe(self, X, y, **kwargs):
        seen.append((self.alpha, X.copy(), np.ravel(y).copy()))
        return fit(self, X, y, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Ridge, "fit", observe)
        with nirs4all.run(steps, data, workspace_path=tmp_path / "workspace", verbose=0, random_state=5):
            pass

    def project(train):
        left = StandardScaler().fit(x[train, :3])
        right = MinMaxScaler(feature_range=(2, 4)).fit(x[train, 3:])
        joined = np.hstack([left.transform(x[:, :3]), right.transform(x[:, 3:])])
        return SelectKBest(f_regression, k=3).fit(joined[train], y[train]).transform(joined)

    outer_scopes = [train for train, _ in KFold(3).split(x)] + [np.arange(len(x))]
    assert len(seen) == 3 * len(outer_scopes)
    for index, outer in enumerate(outer_scopes):
        a, b, selected = seen[index * 3:index * 3 + 3]
        inner, held = next(ShuffleSplit(1, test_size=0.2, random_state=42).split(outer))
        train, val = outer[inner], outer[held]
        features = project(train)
        assert sorted([a[0], b[0]]) == [0.1, 1.0]
        errors = {}
        for alpha, actual_x, actual_y in (a, b):
            np.testing.assert_array_equal(actual_y, y[train])
            np.testing.assert_allclose(actual_x, features[train], atol=1e-6, rtol=1e-6)
            prediction = Ridge(alpha).fit(features[train], y[train]).predict(features[val])
            errors[alpha] = np.mean(np.square(prediction - y[val]))
        assert selected[0] == min(errors, key=errors.get)
        np.testing.assert_array_equal(selected[2], y[outer])
        np.testing.assert_allclose(selected[1], project(outer)[outer], atol=1e-6, rtol=1e-6)


def test_source_concat_flat_replay_requires_recorded_layout():
    from nirs4all.pipeline.dagml.node_runner import _SourceConcatEstimator

    estimator = _SourceConcatEstimator(Ridge(), shared_chain_template=[StandardScaler()])
    X = np.random.default_rng(91).normal(size=(9, 8))
    estimator.fit([X[:, :3], X[:, 3:]], X[:, 0])
    np.testing.assert_allclose(estimator.predict(X), estimator.predict([X[:, :3], X[:, 3:]]))
    with pytest.raises(ValueError, match="fitted source layout"):
        estimator.predict(X[:, :-1])
    del estimator._source_widths
    with pytest.raises(ValueError, match="fitted source layout"):
        estimator.predict(X)


def test_joined_sources_keep_the_class_probabilities():
    """The classifier behind a source join reports its probabilities on validation and test rows."""
    import nirs4all

    rng = np.random.default_rng(84)
    X = rng.normal(size=(48, 8)).astype(np.float32)
    y = np.digitize(X[:, 0] + X[:, 7], [-0.6, 0.6])
    dataset = SpectroDataset("source_classes")
    for partition, rows in (("train", slice(0, 36)), ("test", slice(36, None))):
        dataset.add_samples([X[rows, :3], X[rows, 3:]], {"partition": partition})
        dataset.add_targets(y[rows])
    pipeline = [KFold(3), {"branch": {"by_source": True, "steps": [StandardScaler()]}}, {"merge": "concat"}, LogisticRegression()]
    result = nirs4all.run(pipeline, dataset, verbose=0, save_artifacts=False, save_charts=False, plots_visible=False)
    # Scaling each source by itself equals scaling the joined matrix column by column.
    oracle = make_pipeline(StandardScaler(), LogisticRegression())
    row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    np.testing.assert_allclose(row["y_proba"], oracle.fit(X[:36], y[:36]).predict_proba(X[36:]), atol=1e-4)
    for fold, (train, validation) in enumerate(KFold(3).split(X[:36])):
        row, = result.predictions.filter_predictions(partition="val", fold_id=str(fold), load_arrays=True)
        expected = dict(zip(validation, oracle.fit(X[train], y[train]).predict_proba(X[validation]), strict=True))
        np.testing.assert_allclose(row["y_proba"], [expected[int(i)] for i in row["sample_indices"]], atol=1e-4)
