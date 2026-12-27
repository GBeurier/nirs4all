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

from nirs4all.workspace import open_workspace
from tests._core_reads import predict_stored


def _target_mean(truth, predicted):
    """The mean of the balanced accuracies of the targets, from scikit-learn. Each target reads its rows with a class."""
    known = truth == truth
    return np.mean([balanced_accuracy_score(truth[known[:, k], k], predicted[known[:, k], k]) for k in range(truth.shape[1])])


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
        run_id = result.best["run_id"]
    with open_workspace(tmp_path / "workspace") as workspace:
        stored = [row["test_score"] for row in workspace.query_predictions(run_id) if row["partition"] == "test" and row["fold_id"] == "final"]
    assert stored == pytest.approx([score], abs=1e-12)
    for replay in (nirs4all.predict(archive, x[60:]), predict_stored(tmp_path / "workspace", run_id, x[60:])):
        np.testing.assert_array_equal(replay.y_pred, expected)
    for mode in ("full", "transfer"):
        with nirs4all.retrain(archive, data, mode=mode, verbose=0, save_charts=False) as again:
            replay = nirs4all.predict(again.export(tmp_path / f"{mode}.n4a"), x[60:])
        np.testing.assert_array_equal(replay.y_pred, expected)


@pytest.mark.parametrize("models", [[MultiOutputClassifier(LogisticRegression())], [ClassifierChain(LogisticRegression()), MultiOutputClassifier(LogisticRegression())]], ids=["one", "two"])
def test_a_run_says_once_that_probabilities_of_several_targets_are_not_stored(tmp_path, models):
    """Only the classes are stored. No metric is computed from them in place of probabilities."""
    import nirs4all

    x = np.random.default_rng(719).normal(size=(64, 6)).astype("float32")
    y = np.column_stack([x[:, 0] > 0, x[:, 1] > 0]).astype(int)
    with pytest.warns(UserWarning) as caught:
        result = nirs4all.run([KFold(2), *models], (x, y), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0)
    said = [item for item in caught if "No class probabilities" in str(item.message)]
    assert len(said) == 1 and said[0].filename == __file__
    with result:
        result.export(tmp_path / "model.n4a")
        for row in result.predictions.filter_predictions():
            assert np.size(row["y_proba"]) == 0
            assert not any(name.split(":")[0] in {"auc", "roc_auc", "log_loss"} for scores in row["scores"].values() for name in scores)
        for metric in ("auc", "log_loss"):
            with pytest.raises(ValueError, match=f"no row has the metric `{metric}`"):
                result.top(3, rank_metric=metric)
            assert not any(entry.get(metric) for entry in result.top(3))
    assert nirs4all.predict(tmp_path / "model.n4a", data=x[:8]).y_proba is None


def _noisy_indicators():
    """Two targets of different frequency: a score of all entries together is not the mean of the two scores."""
    rng = np.random.default_rng(719)
    x = rng.normal(size=(64, 6)).astype("float32")
    y = np.column_stack([x[:, 0] + .8 * rng.normal(size=64) > .3, x[:, 1] + .8 * rng.normal(size=64) > -.6]).astype(int)
    return x, y


@pytest.mark.parametrize("with_folds", [False, True], ids=["no_splitter", "folds"])
def test_a_row_without_one_of_its_classes_is_predicted_but_not_fitted_or_scored(tmp_path, with_folds):
    from sklearn.ensemble import RandomForestClassifier

    import nirs4all

    def forest(rows):
        return RandomForestClassifier(n_estimators=5, random_state=0).fit(x[rows], y[rows])

    x, y = _noisy_indicators()
    y = y.astype(float)
    y[[3, 17, 30, 52], 1] = np.nan
    known = np.flatnonzero(np.isfinite(y).all(axis=1))
    train = known[known < 48]
    expected = forest(train).predict(x)
    pipeline = [*([KFold(3)] if with_folds else []), RandomForestClassifier(n_estimators=5, random_state=0)]
    with nirs4all.run(pipeline, (x, y, {"train": 48}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        assert result.best_score == pytest.approx(_target_mean(y[48:], expected[48:]), abs=1e-12)
        if with_folds:
            oof = np.empty((len(train), 2))
            for rows, held in KFold(3).split(train):
                oof[held] = forest(train[rows]).predict(x[train[held]])
            assert result.cv_best_score == pytest.approx(_target_mean(y[train], oof), abs=1e-12)
        result.export(tmp_path / "model.n4a")
        final, = result.predictions.filter_predictions(partition="test", fold_id="final")
        assert 52 in final["sample_indices"]
        trained, = result.predictions.filter_predictions(partition="train", fold_id="final")
        assert sorted(trained["sample_indices"]) == train.tolist()
        np.testing.assert_array_equal(final["y_pred"], expected[final["sample_indices"]])
    np.testing.assert_array_equal(nirs4all.predict(tmp_path / "model.n4a", data=x).y_pred, expected)
    np.testing.assert_array_equal(nirs4all.predict(final, x).y_pred, expected)
