"""Public TensorFlow composition and native workspace contracts."""

from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.framework_estimator import DagMLFrameworkEstimator
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.workspace.store import WorkspaceStore

pytestmark = pytest.mark.tensorflow


@pytest.fixture
def tensorflow():
    runtime = pytest.importorskip("tensorflow")
    runtime.keras.utils.set_random_seed(42)
    return runtime


@pytest.mark.parametrize("mixed", [False, True], ids=["tensorflow", "tensorflow-and-sklearn"])
def test_tensorflow_classification_keeps_physical_validation_and_scores(tmp_path, tensorflow, mixed):
    from nirs4all.controllers.models.tensorflow_model import TensorFlowModelController
    from nirs4all.operators.models.tensorflow.nicon import nicon_classification

    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 192)).astype(np.float32)
    labels = np.array([2, 5])
    y = np.tile(labels, 32)
    x[:, :24] += (y == 5)[:, None]
    splitter = ShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train, val = next(splitter.split(x[:48]))
    scaler = StandardScaler().fit(x[train])
    model = {"model": nicon_classification, "name": "TensorFlow nicon",
             "train_params": {"epochs": 1, "batch_size": 8, "verbose": 0}}
    names = {"TensorFlow nicon"}
    if mixed:
        forest = RandomForestClassifier(max_depth=10, random_state=42)
        model = {"_or_": [model, {"model": forest, "name": "Random forest"}]}
        independent_forest = RandomForestClassifier(max_depth=10, random_state=42).fit(scaler.transform(x[train]), y[train])
        names.add("Random forest")
    project = tmp_path / "workspace"
    fit = TensorFlowModelController._train_model
    cv_models = []

    def observe(controller, keras_model, features, targets, *args, **kwargs):
        trained = fit(controller, keras_model, features, targets, *args, **kwargs)
        if len(features) == len(train):
            cv_models.append(trained)
        return trained

    with patch.object(TensorFlowModelController, "_train_model", observe), nirs4all.run(
        [StandardScaler(), splitter, model], {"x_train": x[:48], "y_train": y[:48], "x_test": x[48:], "y_test": y[48:]},
        workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        (cv_model,) = cv_models
        expected = {}
        validation_rows = {}
        for row in result.predictions.to_dicts():
            if row["partition"] != "val" or str(row["fold_id"]) != "0":
                continue
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), np.sort(val))
            assert set(ids).isdisjoint(train) and set(ids).isdisjoint(range(48, 64))
            name = row["model_name"]
            assert name not in expected
            axis = row["result_metadata"]["dagml_projection"]["classification_axis"]
            assert axis["label_type"] == "int64" and axis["label_names"] == ["2", "5"] and axis["class_labels"] == [0, 1]
            decisions = np.asarray(row["y_pred"]).ravel()
            assert set(decisions) <= {0, 1}
            np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), np.searchsorted(labels, y[ids]))
            if name == "TensorFlow nicon":
                raw = cv_model(scaler.transform(x[ids])[:, :, None], training=False).numpy()
                assert raw.shape == (len(ids), 1)
                probability = raw[:, 0]
                assert np.all((0 < probability) & (probability < 1)) and np.all(probability != 0.5)
                expected_proba = np.column_stack((1 - probability, probability))
            else:
                assert mixed and name == "Random forest"
                expected_proba = independent_forest.predict_proba(scaler.transform(x[ids]))
            np.testing.assert_allclose(row["y_proba"], expected_proba, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(decisions, np.argmax(expected_proba, axis=1))
            score = balanced_accuracy_score(y[ids], labels[decisions.astype(int)])
            assert row["val_score"] == pytest.approx(score, abs=1e-12)
            expected[name] = score
            validation_rows[row["id"]] = row
        assert expected.keys() == names
        assert np.isfinite(result.cv_best_score)
        assert result.cv_best_score == pytest.approx(max(expected.values()), abs=1e-12)
    with WorkspaceStore.open_readonly(project) as workspace:
        ranked = workspace.query_top_chains(metric="balanced_accuracy").to_dicts()
        assert {row["model_name"] for row in ranked} == names
        for row in ranked:
            assert row["selection_val_score"] == pytest.approx(expected[row["model_name"]], abs=1e-12)
        for key, row in validation_rows.items():
            stored = workspace.get_prediction(key, load_arrays=True)
            assert stored["sample_ids"] == row["metadata"]["physical_sample_id"]
            np.testing.assert_array_equal(stored["y_proba"], row["y_proba"])


def test_tensorflow_finetune_observes_one_measured_trial_and_exports(tmp_path, tensorflow):
    pytest.importorskip("optuna")
    from nirs4all.controllers.models.tensorflow_model import TensorFlowModelController
    from nirs4all.operators.models.tensorflow.nicon import customizable_nicon

    rng = np.random.default_rng(43)
    x = rng.uniform(-0.2, 1, size=(24, 64)).astype(np.float32)
    y = (2 * x[:, 0] + x[:, 1] + 4).astype(np.float32)
    stage = {
        "model": customizable_nicon,
        "model_params": {"kernel_size1": 5, "kernel_size2": 5, "kernel_size3": 3, "strides1": 3, "strides2": 2,
                         "strides3": 2, "filters2": 8, "filters3": 4, "dense_units": 4},
        "train_params": {"epochs": 1, "batch_size": 4, "verbose": 0},
        "finetune_params": {"approach": "single", "sampler": "random", "seed": 42, "n_trials": 1,
                            "model_params": {"filters1": [4, 8]}},
    }
    fit = TensorFlowModelController._train_model
    seen = []

    def observe(controller, model, features, targets, *args, **kwargs):
        seen.append((model.layers[1].filters, np.asarray(targets).copy()))
        return fit(controller, model, features, targets, *args, **kwargs)

    with patch.object(TensorFlowModelController, "_train_model", observe), nirs4all.run(
        [MinMaxScaler(), {"y_processing": MinMaxScaler()}, ShuffleSplit(1, test_size=0.25, random_state=42), stage],
        {"x_train": x[:20], "y_train": y[:20], "x_test": x[20:], "y_test": y[20:]},
        workspace_path=tmp_path / "workspace", save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        assert result.predictions.num_predictions > 0
        assert np.isfinite(result.cv_best_score)
        (artifact,) = result._dagml_refit_artifacts
        fitted = artifact["estimator"]
        evidence = fitted._nirs4all_host_hpo
        assert evidence["scope"]["phase"] == "REFIT"
        assert not evidence["evaluation"]["outer_validation_used"] and not evidence["evaluation"]["test_used"]
        (trial,) = evidence["trials"]
        assert np.isfinite(trial["score"])
        chosen = evidence["selected_params"]["filters1"]
        assert chosen == trial["params"]["filters1"] and chosen in (4, 8)
        terminal = fitted.steps[-1][1]
        assert terminal.model_.layers[1].filters == chosen
        assert len(terminal.model_.history.epoch) == 1
        assert seen[-1][0] == chosen
        expected_targets = MinMaxScaler().fit_transform(y[:20, None]).ravel()
        np.testing.assert_allclose(seen[-1][1].ravel(), expected_targets, rtol=1e-6, atol=1e-6)
        (final,) = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
        archive = result.export(tmp_path / "tuned.n4a")
    with patch.object(DagMLFrameworkEstimator, "fit", side_effect=AssertionError("archive replay attempted FIT")):
        replay = nirs4all.predict(archive, x[20:])
    np.testing.assert_allclose(replay.y_pred, np.asarray(final["y_pred"]).ravel(), rtol=1e-6, atol=1e-6)


def test_tensorflow_nicon_archive_replays_double_scaling_on_external_rows(tmp_path, tensorflow):
    from nirs4all.operators.models.tensorflow.nicon import nicon

    rng = np.random.default_rng(44)
    x = rng.normal(size=(24, 192)).astype(np.float32)
    y = (41 + 9 * x[:, 3]).astype(np.float32)
    project = tmp_path / "workspace"
    pipeline = [
        MinMaxScaler(), {"y_processing": MinMaxScaler()}, ShuffleSplit(1, test_size=0.25, random_state=42),
        {"model": nicon, "train_params": {"epochs": 1, "batch_size": 4, "verbose": 0}},
    ]
    dataset = {"x_train": x[:20], "y_train": y[:20], "x_test": x[20:], "y_test": y[20:]}
    with nirs4all.run(
        pipeline, dataset, workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        assert np.isfinite(result.cv_best_score)
        external = rng.normal(size=(5, x.shape[1])).astype(np.float32)[[3, 0, 4, 1, 2]]
        ids = ["external-3", "external-0", "external-4", "external-1", "external-2"]
        (artifact,) = result._dagml_refit_artifacts
        terminal = artifact["estimator"].steps[-1][1]
        scaled = MinMaxScaler().fit(x[:20]).transform(external)
        expected = MinMaxScaler().fit(y[:20, None]).inverse_transform(np.asarray(terminal.predict(scaled)).reshape(-1, 1)).ravel()
        assert np.isfinite(expected).all()
        archive = result.export(tmp_path / "nicon.n4a")
    with open_workspace(project) as workspace:
        (run,) = workspace.runs()
        assert run["model_retained"] is False
    with patch.object(DagMLFrameworkEstimator, "fit", side_effect=AssertionError("cold replay attempted FIT")):
        prediction = nirs4all.predict(archive, {"X": external, "sample_ids": ids})
    assert list(prediction.sample_ids) == ids
    np.testing.assert_allclose(prediction.y_pred, expected, rtol=1e-6, atol=1e-6)


def test_tensorflow_supervised_fold_sum_keeps_independent_points_without_refit(tmp_path, tensorflow):
    rng = np.random.default_rng(37)
    x = rng.normal(size=(30, 8))
    y = rng.normal(size=30)
    keras = tensorflow.keras
    template = keras.Sequential([
        keras.layers.Input((3, 1)), keras.layers.Flatten(),
        keras.layers.Dense(1, kernel_initializer="ones", bias_initializer="zeros"),
    ])
    stages = [
        StandardScaler(), SelectKBest(f_regression, k=3), KFold(2),
        {"model": template, "train_params": {"epochs": 1, "learning_rate": 0.0, "verbose": 0}},
    ]
    expected_oof, expected_test = np.zeros(24), []
    for train, val in KFold(2).split(x[:24]):
        features = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=3)).fit(x[train], y[train])
        expected_oof[val] = features.transform(x[val]).sum(axis=1)
        expected_test.append(features.transform(x[24:]).sum(axis=1))
    with nirs4all.run(
        stages, {"x_train": x[:24], "y_train": y[:24], "x_test": x[24:], "y_test": y[24:]},
        workspace_path=tmp_path / "workspace", refit=False, save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        folds = [row for row in result.predictions.to_dicts() if row["partition"] == "val" and str(row["fold_id"]).isdigit()]
        assert sorted(str(row["fold_id"]) for row in folds) == ["0", "1"]
        ids = np.concatenate([np.asarray(row["sample_indices"]) for row in folds])
        np.testing.assert_array_equal(np.sort(ids), np.arange(24))
        for row in folds:
            np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), expected_oof[row["sample_indices"]], rtol=1e-5, atol=1e-6)
        (average,) = result.predictions.filter_predictions(partition="test", fold_id="avg", load_arrays=True)
        np.testing.assert_array_equal(average["sample_indices"], np.arange(24, 30))
        np.testing.assert_allclose(np.asarray(average["y_pred"]).ravel(), np.mean(expected_test, axis=0), rtol=1e-5, atol=1e-6)
        archive = tmp_path / "neural-no-refit.n4a"
        with pytest.raises(RtError, match="requires captured native artifacts") as refused:
            result.export(archive)
        assert (refused.value.verb, refused.value.cause) == ("export", "unsupported_capability")
        assert not archive.exists()


def test_tensorflow_after_a_supervised_step_is_fitted_on_the_training_rows_of_each_fold(tmp_path, tensorflow):
    from nirs4all.controllers.models.tensorflow_model import TensorFlowModelController

    rng = np.random.default_rng(37)
    x = rng.normal(size=(30, 8)).astype(np.float32)
    y = rng.normal(size=30).astype(np.float32)
    keras = tensorflow.keras
    template = keras.Sequential([
        keras.layers.Input((3, 1)), keras.layers.Flatten(),
        keras.layers.Dense(1, kernel_initializer="ones", bias_initializer="zeros"),
    ])
    stages = [
        StandardScaler(), SelectKBest(f_regression, k=3), KFold(2),
        {"model": template, "train_params": {"epochs": 1, "learning_rate": 0.0, "verbose": 0}},
    ]
    fit = TensorFlowModelController._train_model
    fitted = []

    def observe(controller, model, features, targets, *args, **kwargs):
        fitted.append((np.array(features), np.ravel(targets)))
        return fit(controller, model, features, targets, *args, **kwargs)

    with patch.object(TensorFlowModelController, "_train_model", observe), nirs4all.run(
        stages, {"x_train": x[:24], "y_train": y[:24], "x_test": x[24:], "y_test": y[24:]},
        workspace_path=tmp_path / "workspace", save_charts=False, verbose=0,
    ) as result:
        archive = result.export(tmp_path / "supervised.n4a")
    # One model per fold, then the final model on all the training rows.
    scopes = [*(train for train, _ in KFold(2).split(x[:24])), np.arange(24)]
    assert len(fitted) == len(scopes)
    for (features, targets), rows in zip(fitted, scopes, strict=True):
        preparation = make_pipeline(StandardScaler(), SelectKBest(f_regression, k=3)).fit(x[rows], y[rows])
        np.testing.assert_allclose(features, preparation.transform(x[rows])[:, :, None], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(targets, y[rows], rtol=1e-6)
    # The network adds its three inputs, so the archive must return the sum of the prepared columns.
    np.testing.assert_allclose(nirs4all.predict(archive, x[24:]).y_pred, preparation.transform(x[24:]).sum(axis=1), rtol=1e-5, atol=1e-6)
