"""Independent target labels survive voting, storage and both replay routes.

Every metric is the mean of the scores of the targets, not multilabel exact match.
Until 1.10.0 a class metric scored all entries of all targets as one vector. That
rewards the difference of prevalence between targets: a constant model won.
"""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from nirs4all.data.ensemble_utils import EnsembleUtils
from tests import _legacy_oracle


def _target_mean(truth, predicted):
    """The mean of the balanced accuracies of the targets, from scikit-learn."""
    return np.mean([balanced_accuracy_score(truth[:, k], predicted[:, k]) for k in range(truth.shape[1])])


def test_hard_voting_keeps_independent_outputs_and_weights():
    first = np.array([[0, 1], [1, 0], [1, 1]])
    second = np.array([[1, 1], [1, 1], [0, 0]])
    third = np.array([[1, 0], [0, 0], [1, 0]])
    np.testing.assert_array_equal(EnsembleUtils.compute_hard_voting([first, second, third]),
                                  [[1, 1], [1, 0], [1, 0]])
    np.testing.assert_array_equal(EnsembleUtils.compute_hard_voting([first, second, third],
                                  np.array([.8, .1, .1])), first)
    assert EnsembleUtils.compute_hard_voting([first[:, 0], second[:, 0]]).shape == (3, 1)
    with pytest.raises(ValueError, match="matching sample and output"):
        EnsembleUtils.compute_hard_voting([first, second[:, 0]])


@pytest.mark.parametrize("estimator_class", [ClassifierChain, MultiOutputClassifier])
@pytest.mark.parametrize("with_test", [False, True])
def test_multioutput_classification_preserves_target_axes(tmp_path, estimator_class, with_test):
    from tests._legacy_store.workspace_store import WorkspaceStore

    X = np.random.default_rng(719).normal(size=(64, 6)).astype("float32")
    y = np.column_stack([X[:, 0] > 0, X[:, 1] > 0]).astype(int)
    dataset = {"train_x": X[:48], "train_y": y[:48], "test_x": X[48:], "test_y": y[48:]} if with_test else (X, y)
    workspace = tmp_path / "workspace"
    _legacy_oracle.run([KFold(2), estimator_class(LogisticRegression())], dataset,
                 workspace_path=workspace, engine="legacy", verbose=0)
    with WorkspaceStore(workspace) as store:
        rows = store.query_predictions().to_dicts()
        assert rows
        for row in rows:
            saved = store.get_prediction(row["prediction_id"], load_arrays=True)
            if saved["y_pred"] is None:
                continue
            truth, actual = np.asarray(saved["y_true"]), np.asarray(saved["y_pred"])
            assert truth.shape == actual.shape
            assert actual.ndim == 2 and actual.shape[1] == 2
            assert set(np.unique(actual)) <= {0, 1}
            assert row["metric"] == "balanced_accuracy"
            # This engine scores with the present metrics of the package, so it has the mean too.
            assert row[f'{row["partition"]}_score'] == pytest.approx(_target_mean(truth, actual))
        for chain_id in {row["chain_id"] for row in rows}:
            chain = store.get_chain(chain_id)
            assert chain is not None
            fold_models = [store.load_artifact(artifact_id) for artifact_id in chain["fold_artifacts"].values()]
            predictions = [model.predict(X[:8]) for model in fold_models]
            expected = EnsembleUtils.compute_hard_voting(predictions)
            direct = store.replay_chain(chain_id, X[:8])
            assert direct.shape == (8, 2)
            np.testing.assert_array_equal(direct, expected)
            archive = store.export_chain(chain_id, tmp_path / f"{chain_id}.n4a")
            replay = _legacy_oracle.predict(archive, X[:8], engine="legacy", verbose=0)
            assert np.asarray(replay.y_pred).shape == (8, 2)
            np.testing.assert_array_equal(replay.y_pred, expected)


def test_multioutput_regression_preserves_axes_and_macro_rmse(tmp_path):
    from sklearn.linear_model import MultiTaskElasticNet

    from tests._legacy_store.workspace_store import WorkspaceStore

    X = np.random.default_rng(221).normal(size=(48, 6)).astype("float32")
    y = np.column_stack([3 * X[:, 0] - X[:, 2], 2 * X[:, 1] + X[:, 3]])
    workspace = tmp_path / "workspace"
    _legacy_oracle.run([KFold(2), MultiTaskElasticNet(alpha=.01)], (X, y),
                 workspace_path=workspace, engine="legacy", verbose=0)
    with WorkspaceStore(workspace) as store:
        rows = store.query_predictions().to_dicts()
        for row in rows:
            saved = store.get_prediction(row["prediction_id"], load_arrays=True)
            if saved["y_pred"] is None:
                continue
            truth, actual = np.asarray(saved["y_true"]), np.asarray(saved["y_pred"])
            assert truth.shape == actual.shape and actual.ndim == 2 and actual.shape[1] == 2
            per_target_rmse = np.sqrt(np.mean((truth - actual) ** 2, axis=0))
            assert row[f'{row["partition"]}_score'] == pytest.approx(np.mean(per_target_rmse))
        for chain_id in {row["chain_id"] for row in rows}:
            direct = store.replay_chain(chain_id, X[:8])
            assert direct.shape == (8, 2)
            archive = store.export_chain(chain_id, tmp_path / f"{chain_id}.n4a")
            replay = _legacy_oracle.predict(archive, X[:8], engine="legacy", verbose=0)
            assert np.asarray(replay.y_pred).shape == (8, 2)
            np.testing.assert_allclose(replay.y_pred, direct, atol=1e-6)


def test_native_multioutput_regression_preserves_axes_and_macro_rmse(tmp_path, monkeypatch):
    """Match saved fold and final arrays to independent per-target sklearn fits."""
    from sklearn.linear_model import MultiTaskElasticNet

    import nirs4all
    from nirs4all.pipeline.storage import WorkspaceStore

    x = np.random.default_rng(221).normal(size=(48, 6))
    y = np.column_stack([3 * x[:, 0] - x[:, 2], 2 * x[:, 1] + x[:, 3]])
    workspace = tmp_path / "workspace"
    archive = tmp_path / "two-target.n4a"
    model = MultiTaskElasticNet(alpha=.01)
    with nirs4all.run(
        [KFold(2), model], (x, y), engine="dag-ml", workspace_path=workspace,
        save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        result.export(archive)
        chain_id = result.best["chain_id"]

    fits = {str(fold): MultiTaskElasticNet(alpha=.01).fit(x[train], y[train])
            for fold, (train, _) in enumerate(KFold(2).split(x))}
    final_model = MultiTaskElasticNet(alpha=.01).fit(x, y)
    with WorkspaceStore.open_readonly(workspace) as store:
        records = list(store.iter_prediction_records())
        assert {record["chain_id"] for record in records} == {chain_id}
        assert {(row["partition"], row["fold_id"]) for row in records} == (
            {(part, fold) for part in ("train", "val") for fold in ("0", "1", "avg", "w_avg")}
            | {("train", "final")}
        )
        assert len(records) == 9
        assert set(store.get_chain(chain_id)["fold_artifacts"]) == {"final"}
        for row in records:
            ids = row["sample_indices"]
            expected, actual = np.asarray(row["y_true"]), np.asarray(row["y_pred"])
            assert expected.shape == actual.shape == (len(ids), 2)
            np.testing.assert_array_equal(expected, y[ids])
            assert row["metric"] == "rmse"
            macro = np.mean(np.sqrt(np.mean((expected - actual) ** 2, axis=0)))
            assert row[f'{row["partition"]}_score'] == pytest.approx(macro, abs=1e-12)
            if row["fold_id"] in fits:
                fold = int(row["fold_id"])
                train, val = tuple(KFold(2).split(x))[fold]
                np.testing.assert_array_equal(np.sort(ids), train if row["partition"] == "train" else val)
                np.testing.assert_allclose(actual, fits[row["fold_id"]].predict(x[ids]), rtol=0, atol=1e-6)
            elif row["fold_id"] == "final":
                np.testing.assert_array_equal(np.sort(ids), np.arange(len(y)))
                np.testing.assert_allclose(actual, final_model.predict(x[ids]), rtol=0, atol=1e-6)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("cold multi-output replay fitted the estimator")

    monkeypatch.setattr(MultiTaskElasticNet, "fit", unexpected_fit)
    order = [7, 0, 4, 1, 6, 2, 5, 3]
    sample_ids = [f"probe-{i}" for i in order]
    data = {"X": x[order], "sample_ids": sample_ids}
    expected = final_model.predict(data["X"])
    direct = nirs4all.predict(chain_id=chain_id, workspace_path=workspace, data=data, trust_host_state=True)
    workspace.rename(tmp_path / "retired-project")
    exported = nirs4all.predict(archive, data=data)
    for replay in (direct, exported):
        assert np.asarray(replay.y_pred).shape == (8, 2)
        assert list(replay.sample_ids) == sample_ids
        np.testing.assert_allclose(replay.y_pred, expected, rtol=0, atol=1e-6)
    np.testing.assert_allclose(exported.y_pred, direct.y_pred, atol=1e-6)


@pytest.mark.parametrize("estimator_class", [ClassifierChain, MultiOutputClassifier])
@pytest.mark.parametrize("with_test", [False, True])
def test_native_multioutput_classification_retains_target_axes_and_mean_score(
    tmp_path, monkeypatch, estimator_class, with_test,
):
    """Require ordered hard labels and the mean of the target scores for the original classifier recipes."""
    import base64

    import nirs4all
    from nirs4all.data import Predictions
    from nirs4all.pipeline.storage import WorkspaceStore
    from nirs4all.pipeline.storage.prediction_export import export_prediction_arrays

    x = np.random.default_rng(719).normal(size=(64, 6)).astype("float32")
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    train = 48 if with_test else len(x)
    data = {"train_x": x[:train], "train_y": y[:train], "test_x": x[train:], "test_y": y[train:]} if with_test else (x, y)
    workspace = tmp_path / "workspace"
    archive = tmp_path / "classifier.n4a"
    with nirs4all.run(
        [KFold(2), estimator_class(LogisticRegression())], data, engine="dag-ml",
        workspace_path=workspace, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        result.export(archive)
        chain_id = result.best["chain_id"]
        for prediction in result.predictions.filter_predictions(partition="val"):
            np.testing.assert_array_equal(Predictions.classification_labels(prediction), prediction["y_pred"])

    folds = tuple(KFold(2).split(x[:train]))
    estimators = [estimator_class(LogisticRegression()).fit(x[fit], y[fit]) for fit, _ in folds]
    fitted = estimator_class(LogisticRegression()).fit(x[:train], y[:train])
    with WorkspaceStore.open_readonly(workspace) as store:
        records = list(store.iter_prediction_records())
        assert {record["chain_id"] for record in records} == {chain_id}
        parts = ("train", "val", "test") if with_test else ("train", "val")
        assert {(row["partition"], row["fold_id"]) for row in records} == (
            {(part, fold) for part in parts for fold in ("0", "1", "avg", "w_avg")}
            | {("train", "final")} | ({("test", "final")} if with_test else set())
        )
        for row in records:
            ids = row["sample_indices"]
            truth, actual = np.asarray(row["y_true"]), np.asarray(row["y_pred"])
            assert actual.shape == truth.shape == (len(ids), 2)
            np.testing.assert_array_equal(Predictions.classification_labels(row), actual)
            np.testing.assert_array_equal(Predictions.classification_labels(row, "y_true"), y[ids])
            np.testing.assert_array_equal(truth, y[ids])
            assert set(np.unique(actual)) <= {0, 1}
            assert row["metric"] == "balanced_accuracy"
            score = _target_mean(truth, actual)
            assert row[f'{row["partition"]}_score'] == pytest.approx(score)
            if row["partition"] == "test" and row["fold_id"] in {"avg", "w_avg"}:
                votes = np.stack([estimator.predict(x[ids]) for estimator in estimators])
                assert np.any(votes[0] != votes[1])
                if row["fold_id"] == "avg":
                    # A tied hard vote selects class zero.
                    np.testing.assert_array_equal(actual, votes.sum(axis=0) > 1)
                else:
                    # Weights come from validation, independently of support or test labels.
                    scores = [
                        _target_mean(y[val], estimator.predict(x[val]))
                        for estimator, (_, val) in zip(estimators, folds, strict=True)
                    ]
                    assert scores == pytest.approx([43 / 48, .8606981254])
                    np.testing.assert_array_equal(actual, np.average(votes, axis=0, weights=scores) > 0.5)
            if row["fold_id"].isdigit():
                fold = int(row["fold_id"])
                indices = {"train": folds[fold][0], "val": folds[fold][1], "test": np.arange(train, len(x))}
                np.testing.assert_array_equal(np.sort(ids), indices[row["partition"]])
                np.testing.assert_array_equal(actual, estimators[fold].predict(x[ids]))
            elif row["fold_id"] == "final":
                indices = np.arange(train) if row["partition"] == "train" else np.arange(train, len(x))
                np.testing.assert_array_equal(np.sort(ids), indices)
                np.testing.assert_array_equal(actual, fitted.predict(x[ids]))

    receipt = export_prediction_arrays(str(workspace), {"format": "parquet", "partition": "val"})
    parquet = tmp_path / "indicators.parquet"
    parquet.write_bytes(base64.b64decode(receipt["content_base64"]))
    expected_by_id = {row["prediction_id"]: row for row in records if row["partition"] == "val"}
    with Predictions.from_parquet(parquet) as portable:
        rows = portable.filter_predictions(partition="val")
        assert {row["id"] for row in rows} == set(expected_by_id)
        for row in rows:
            axis = row["result_metadata"]["dagml_projection"]["classification_axis"]
            assert axis["schema_version"] == 3 and axis["target_names"] == ["y0", "y1"]
            for field in ("y_true", "y_pred"):
                np.testing.assert_array_equal(portable.classification_labels(row, field), expected_by_id[row["id"]][field])
        projection = rows[0]["result_metadata"]["dagml_projection"]
        projection["classification_axis"] = {**projection["classification_axis"], "target_names": ["y1", "y0"]}
        with pytest.raises(ValueError, match="ordered target axis"):
            portable.classification_labels(rows[0])

    def unexpected_fit(*args, **kwargs):
        pytest.fail("cold multi-output replay fitted the classifier")

    monkeypatch.setattr(estimator_class, "fit", unexpected_fit)
    expected = fitted.predict(x[:8])
    direct = nirs4all.predict(chain_id=chain_id, workspace_path=workspace, data=x[:8], trust_host_state=True)
    workspace.rename(tmp_path / "retired-project")
    exported = nirs4all.predict(archive, data=x[:8])
    for replay in (direct, exported):
        assert np.asarray(replay.y_pred).shape == (8, 2)
        np.testing.assert_array_equal(replay.y_pred, expected)


@pytest.mark.parametrize("invalid", ["train", "test"])
def test_a_column_of_three_classes_beside_one_of_two(tmp_path, invalid):
    """Each target has its own classes. SDK 1.10.0 refused this recipe with a splitter."""
    import nirs4all

    x = np.random.default_rng(719).normal(size=(64, 6)).astype("float32")
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    y[0 if invalid == "train" else 60, 1] = 2
    data = {"train_x": x[:48], "train_y": y[:48], "test_x": x[48:], "test_y": y[48:]}
    held_out = np.empty((48, 2))
    for rows, held in KFold(2).split(x[:48]):
        held_out[held] = MultiOutputClassifier(LogisticRegression()).fit(x[rows], y[rows]).predict(x[held])
    with nirs4all.run([KFold(2), MultiOutputClassifier(LogisticRegression())], data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(_target_mean(y[:48], held_out))


@pytest.mark.parametrize("names", [([0, 1, 2], [0, 1]), ([10, 20, 40], [3, 7]), (["c", "a", "b"], ["yes", "no"])], ids=["ordinal", "numbers", "text"])
def test_other_class_codes_train_without_a_splitter(tmp_path, monkeypatch, names):
    """As in 1.10.0. The two targets have different numbers of classes, so they share no class axis."""
    import nirs4all
    from nirs4all.pipeline.storage import WorkspaceStore

    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(719)
    x = rng.normal(size=(90, 6)).astype("float32")
    noisy = x[:, :2] + .8 * rng.normal(size=(90, 2))
    codes = [np.digitize(noisy[:, 0], [-.4, .5]), (noisy[:, 1] > -.6).astype(int)]
    y = np.column_stack([np.array(values)[code] for values, code in zip(names, codes, strict=True)]).astype(object if names[0][0] == "c" else int)
    fitted = [LogisticRegression().fit(x[:60], y[:60, k].tolist()) for k in (0, 1)]
    expected = np.column_stack([model.predict(x[60:]) for model in fitted])
    score = np.mean([balanced_accuracy_score(y[60:, k].tolist(), expected[:, k]) for k in (0, 1)])
    data = {"train_x": x[:60], "train_y": y[:60], "test_x": x[60:], "test_y": y[60:]}
    options = {"workspace_path": tmp_path / "workspace", "save_charts": False, "verbose": 0}

    archive = tmp_path / "model.n4a"
    with nirs4all.run([MultiOutputClassifier(LogisticRegression())], data, **options) as result:
        assert result.best_score == pytest.approx(score, abs=1e-12)
        result.export(archive)
        chain_id = result.best["chain_id"]
    with WorkspaceStore.open_readonly(tmp_path / "workspace") as store:
        stored = [row["test_score"] for row in store.iter_prediction_records() if row["partition"] == "test"]
    assert stored == pytest.approx([score], abs=1e-12)
    for replay in (nirs4all.predict(archive, x[60:]), nirs4all.predict(chain_id=chain_id, workspace_path=tmp_path / "workspace", data=x[60:], trust_host_state=True)):
        np.testing.assert_array_equal(replay.y_pred, expected)
    for mode in ("full", "transfer"):
        plugin = {"plugin": "nirs4all-python-library"} if mode == "transfer" else {}
        with nirs4all.retrain(archive, data, mode=mode, verbose=0, save_charts=False, **plugin) as again:
            assert again.best_score == pytest.approx(score, abs=1e-12)


@pytest.mark.parametrize("models", [[MultiOutputClassifier(LogisticRegression())], [ClassifierChain(LogisticRegression()), MultiOutputClassifier(LogisticRegression())]], ids=["one", "two"])
def test_a_run_says_once_that_probabilities_of_several_targets_are_not_stored(tmp_path, models):
    """Only the classes are stored. No metric is computed from them in place of probabilities."""
    import nirs4all
    from nirs4all.core.metrics import eval as evaluate

    x = np.random.default_rng(719).normal(size=(64, 6)).astype("float32")
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    with pytest.warns(UserWarning) as caught:
        result = nirs4all.run([KFold(2), *models], (x, y), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)
    said = [item for item in caught if "No class probabilities" in str(item.message)]
    assert len(said) == 1 and said[0].filename == __file__
    with result:
        result.export(tmp_path / "model.n4a")
        for row in result.predictions.filter_predictions(load_arrays=True):
            assert np.size(row["y_proba"]) == 0
            assert not any(name.split(":")[0] in {"auc", "roc_auc", "log_loss"} for scores in row["scores"].values() for name in scores)
        for metric in ("auc", "log_loss"):
            assert result.top(3, rank_metric=metric) == []
            assert [entry[metric] for entry in result.top(3, display_metrics=[metric])] == [None] * 3
            with pytest.raises(ValueError, match=f"Error calculating {metric}"):
                evaluate(row["y_true"], row["y_pred"], metric)
    assert nirs4all.predict(tmp_path / "model.n4a", data=x[:8]).y_proba is None


def test_a_classifier_without_probabilities_gives_no_warning(tmp_path, recwarn):
    from sklearn.svm import LinearSVC

    import nirs4all

    x = np.random.default_rng(719).normal(size=(64, 6)).astype("float32")
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    nirs4all.run([KFold(2), MultiOutputClassifier(LinearSVC())], (x, y), workspace_path=tmp_path, save_charts=False, verbose=0).close()
    assert not [item for item in recwarn if "No class probabilities" in str(item.message)]


def _noisy_indicators():
    """Two targets of different frequency: a score of all entries together is not the mean of the two scores."""
    rng = np.random.default_rng(719)
    x = rng.normal(size=(64, 6)).astype("float32")
    y = np.column_stack([x[:, 0] + .8 * rng.normal(size=64) > .3, x[:, 1] + .8 * rng.normal(size=64) > -.6]).astype(int)
    return x, y


def _tuned(**settings):
    values = {"n_trials": 2, "sampler": "grid", "model_params": {"estimator__C": [1e-6, 1.]}, **settings}
    return {"model": MultiOutputClassifier(LogisticRegression()), "finetune_params": values}


@pytest.mark.parametrize("with_test", [False, True], ids=["cv", "test"])
@pytest.mark.parametrize(("shape", "candidates"), [
    ("or", 2), ("forests", 2), ("submitted", 2), ("range", 2), ("tuned", 1), ("tuned_folds", 1), ("tuned_grid", 2), ("no_splitter", 1), ("no_splitter_tuned", 1),
])
def test_every_fit_of_a_run_scores_the_mean_of_the_class_targets(tmp_path, shape, candidates, with_test):
    """The fold, average and final scores are the means of those of scikit-learn on each target."""
    from sklearn.ensemble import RandomForestClassifier

    import nirs4all
    from nirs4all.pipeline import PipelineConfigs
    from nirs4all.pipeline.storage import WorkspaceStore

    def forest(trees=3):
        return RandomForestClassifier(n_estimators=trees, random_state=0)

    logistic = MultiOutputClassifier(LogisticRegression())
    scalers = {"_or_": [StandardScaler(), MinMaxScaler()]}
    pipeline = {
        "or": [scalers, KFold(3), logistic],
        "forests": [scalers, KFold(3), forest()],
        "submitted": PipelineConfigs([scalers, KFold(3), forest()]),
        "range": [KFold(3), {"model": forest(), "n_estimators": {"_range_": [3, 7, 4]}}],
        "tuned": [KFold(3), _tuned()],
        "tuned_folds": [KFold(3), _tuned(approach="single")],
        "tuned_grid": [KFold(3), {"model": forest(), "finetune_params": {"model_params": {"n_estimators": [3, 7]}}}],
        "no_splitter": [logistic],
        "no_splitter_tuned": [_tuned()],
    }[shape]
    x, y = _noisy_indicators()
    train = 48 if with_test else len(x)
    data = {"train_x": x[:train], "train_y": y[:train], "test_x": x[train:], "test_y": y[train:]} if with_test else (x, y)

    def fit(recipe, rows):
        return recipe().fit(x[rows], y[rows])

    recipes = {
        "or": [lambda: make_pipeline(StandardScaler(), MultiOutputClassifier(LogisticRegression())), lambda: make_pipeline(MinMaxScaler(), MultiOutputClassifier(LogisticRegression()))],
        "forests": [lambda: make_pipeline(StandardScaler(), forest()), lambda: make_pipeline(MinMaxScaler(), forest())],
        "range": [forest, lambda: forest(7)],
    }
    recipes.update(submitted=recipes["forests"], tuned_grid=recipes["range"])
    folds = tuple(KFold(3).split(x[:train]))
    choices = recipes.get(shape, [lambda: MultiOutputClassifier(LogisticRegression())])
    scores = []
    for recipe in choices:
        oof = np.empty((train, 2))
        for rows, held in folds:
            oof[held] = fit(recipe, rows).predict(x[held])
        scores.append(_target_mean(y[:train], oof))
    expected = fit(choices[int(np.argmax(scores))], np.arange(train))

    with nirs4all.run(pipeline, data, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        result.export(tmp_path / "model.n4a")
    with WorkspaceStore.open_readonly(tmp_path / "workspace") as store:
        rows = list(store.iter_prediction_records())
    final = [row for row in rows if row["fold_id"] == "final"]
    assert {row["partition"] for row in final} == ({"train", "test"} if with_test else {"train"})
    if not shape.startswith("no_splitter"):
        averages = [row["val_score"] for row in rows if row["partition"] == "val" and row["fold_id"] == "avg"]
        assert len(averages) == candidates
        if shape not in {"tuned", "tuned_folds"}:
            assert sorted(averages) == pytest.approx(sorted(scores))
    for row in rows:
        truth, actual = np.asarray(row["y_true"]), np.asarray(row["y_pred"])
        np.testing.assert_array_equal(truth, y[row["sample_indices"]])
        assert row["metric"] == "balanced_accuracy"
        assert row[f'{row["partition"]}_score'] == pytest.approx(_target_mean(truth, actual), abs=1e-12)
    for row in final:
        truth, actual = np.asarray(row["y_true"]), np.asarray(row["y_pred"])
        np.testing.assert_array_equal(actual, expected.predict(x[row["sample_indices"]]))
        assert abs(row[f'{row["partition"]}_score'] - balanced_accuracy_score(truth.ravel(), actual.ravel())) > 1e-3
    np.testing.assert_array_equal(nirs4all.predict(tmp_path / "model.n4a", data=x[:8]).y_pred, expected.predict(x[:8]))


@pytest.mark.parametrize("with_folds", [False, True], ids=["no_splitter", "folds"])
def test_a_row_without_one_of_its_classes_is_predicted_but_not_fitted_or_scored(tmp_path, with_folds):
    from sklearn.ensemble import RandomForestClassifier

    import nirs4all
    from nirs4all.pipeline.storage import WorkspaceStore

    def forest(rows):
        return RandomForestClassifier(n_estimators=5, random_state=0).fit(x[rows], y[rows])

    x, y = _noisy_indicators()
    y = y.astype(float)
    y[[3, 17, 30, 52], 1] = np.nan
    known = np.flatnonzero(np.isfinite(y).all(axis=1))
    train, test = known[known < 48], known[known >= 48]
    expected = forest(train).predict(x)
    pipeline = [*([KFold(3)] if with_folds else []), RandomForestClassifier(n_estimators=5, random_state=0)]
    with nirs4all.run(pipeline, (x, y, {"train": 48}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert result.best_score == pytest.approx(_target_mean(y[test], expected[test]), abs=1e-12)
        if with_folds:
            oof = np.empty((len(train), 2))
            for rows, held in KFold(3).split(train):
                oof[held] = forest(train[rows]).predict(x[train[held]])
            assert result.cv_best_score == pytest.approx(_target_mean(y[train], oof), abs=1e-12)
        unscored, = result.predictions.filter_predictions(partition="prediction", load_arrays=True)
        assert list(unscored["sample_indices"]) == [3, 17, 30, 52]
        np.testing.assert_array_equal(unscored["y_pred"], expected[[3, 17, 30, 52]])
        result.export(tmp_path / "model.n4a")
        final, = result.predictions.filter_predictions(partition="test", fold_id="final")
    np.testing.assert_array_equal(nirs4all.predict(tmp_path / "model.n4a", data=x).y_pred, expected)
    np.testing.assert_array_equal(nirs4all.predict(final, x, workspace_path=tmp_path / "workspace").y_pred, expected)
    with WorkspaceStore.open_readonly(tmp_path / "workspace") as store:
        stored = {row["partition"]: list(row["sample_indices"]) for row in store.iter_prediction_records() if row["fold_id"] == "final"}
    assert stored == {"train": train.tolist(), "test": test.tolist()}


def test_a_constant_model_loses_when_class_targets_differ_in_prevalence(tmp_path):
    """One target is 1 in 9 % of the rows, the other in 90 %. Scored together, the constant model had 0.905 and won."""
    from sklearn.dummy import DummyClassifier

    import nirs4all
    from nirs4all.core.metrics import eval as evaluate

    rng = np.random.default_rng(21)
    z = rng.normal(size=(400, 2))
    y = np.column_stack([z[:, 0] + .8 * rng.normal(size=400) > 1.6, z[:, 1] + .8 * rng.normal(size=400) > -1.6]).astype(int)
    x = np.column_stack([z + .3 * rng.normal(size=(400, 2)), rng.normal(size=(400, 6))])
    models = [DummyClassifier(strategy="most_frequent"), MultiOutputClassifier(LogisticRegression(class_weight="balanced"))]
    oof = []
    for model in models:
        predicted = np.empty((280, 2), dtype=int)
        for rows, held in KFold(3).split(x[:280]):
            predicted[held] = model.fit(x[rows], y[rows]).predict(x[held])
        oof.append(predicted)
    expected = [_target_mean(y[:280], predicted) for predicted in oof]
    assert expected == pytest.approx([.5, .7257], abs=1e-4)
    assert [balanced_accuracy_score(y[:280].ravel(), predicted.ravel()) for predicted in oof] == pytest.approx([.9054, .7625], abs=1e-4)
    # The public function, the run and its selection use the same number.
    assert [evaluate(y[:280], predicted, "balanced_accuracy") for predicted in oof] == pytest.approx(expected, abs=1e-12)

    data = {"train_x": x[:280], "train_y": y[:280], "test_x": x[280:], "test_y": y[280:]}
    with nirs4all.run([KFold(3), {"_or_": models}], data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        averages = [row["val_score"] for row in result.predictions.filter_predictions(partition="val", fold_id="avg")]
        assert sorted(averages) == pytest.approx(expected, abs=1e-6)
        assert result.cv_best_score == pytest.approx(expected[1], abs=1e-6)
        final = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        predicted = models[1].fit(x[:280], y[:280]).predict(x[280:])
        assert len(final) == 1
        np.testing.assert_array_equal(final[0]["y_pred"], predicted)
        assert final[0]["test_score"] == pytest.approx(_target_mean(y[280:], predicted), abs=1e-6)


@pytest.mark.parametrize("pipeline", [
    [{"_or_": [StandardScaler(), MinMaxScaler()]}, KFold(3), MultiOutputClassifier(LogisticRegression())],
    [KFold(3), {"model": ClassifierChain(LogisticRegression()), "random_state": {"_range_": [0, 2]}}],
], ids=["preprocessing", "parameter"])
def test_several_class_targets_refuse_two_final_models_before_a_fit(tmp_path, monkeypatch, pipeline):
    import nirs4all
    from nirs4all.pipeline.dagml.rt import UnsupportedShapeError

    monkeypatch.setattr(LogisticRegression, "fit", lambda *args, **kwargs: pytest.fail("a refused run fitted a model"))
    with pytest.raises(UnsupportedShapeError, match="keeps one final model. Remove top_k"):
        nirs4all.run(pipeline, _noisy_indicators(), refit={"top_k": 2}, workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)
