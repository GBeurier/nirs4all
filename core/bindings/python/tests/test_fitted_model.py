"""Models outside the run that made them, and the files that a run leaves for other programs."""

import copy
import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core._fitted_model import FittedModel, load_model, retrain_model
from nirs4all_core._native_pipeline import NativePipeline, run_pipelines
from nirs4all_core._run_result import RunResult
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from test_sklearn_host import RECORD, X, Y, predicted

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

NATIVE = {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.5}}}


def run(*recipes, **options):
    return run_pipelines([{"dataset": RECORD}], list(recipes), host=SklearnHost(), **options)


def values(model, x):
    return np.array(model.predict(x)["outputs"][0]["predictions"][0]["values"])[:, 0]


def test_a_transfer_keeps_the_steps_and_its_file_predicts(tmp_path):
    (made,) = run([StandardScaler(), Ridge(alpha=0.5)])
    new = copy.deepcopy(RECORD)
    new["dataset"]["y"]["values"] = [2 * value for value in RECORD["dataset"]["y"]["values"]]
    scaler = StandardScaler().fit(X)
    model = retrain_model(made, new, "transfer", Ridge(alpha=3.0))
    np.testing.assert_allclose(values(model, X), Ridge(alpha=3.0).fit(scaler.transform(X), 2 * Y).predict(scaler.transform(X)), rtol=1e-9)
    # The same from the file of the run, and with the model of the recipe.
    path = made.export(tmp_path / "run.n4a")
    loaded = load_model(path, host=SklearnHost())
    assert isinstance(loaded, NativePipeline)
    again = retrain_model(loaded, new, "transfer")
    np.testing.assert_allclose(values(again, X), Ridge(alpha=0.5).fit(scaler.transform(X), 2 * Y).predict(scaler.transform(X)), rtol=1e-9)
    stored = load_model(again.export(tmp_path / "fit.n4a"), host=SklearnHost())
    assert isinstance(stored, FittedModel)
    np.testing.assert_allclose(values(stored, X), values(again, X))
    # A full training fits the steps again too.
    np.testing.assert_allclose(values(stored.retrain(RECORD), X), predicted(made, X), rtol=1e-9)
    (tmp_path / "other.n4a").write_bytes(b"another file")
    with pytest.raises(ValueError, match="other.n4a.*not a model file"):
        load_model(tmp_path / "other.n4a")


@pytest.mark.parametrize("operation", ["predict", "transform"])
def test_a_fit_keeps_the_names_of_its_dataset(operation):
    (made,) = run([StandardScaler(), Ridge()])
    fit = retrain_model(made, RECORD, "transfer")
    with pytest.raises(ValueError, match="not in both"):
        getattr(fit, operation)(dataset=RECORD, sample_ids=RECORD["dataset"]["sample_ids"])


def test_the_model_of_the_host_leaves_alone(tmp_path):
    import joblib

    result = RunResult(run([Ridge(alpha=0.5)]))
    model = joblib.load(result.export_model(tmp_path / "model.joblib"))
    np.testing.assert_allclose(np.ravel(model.predict(X)), values(result.pipeline, X))


def test_the_model_leaves_without_the_steps_before_it(tmp_path):
    import joblib

    result = RunResult(run([StandardScaler(), Ridge(alpha=0.5)]))
    with pytest.warns(UserWarning, match="last model alone: it reads the rows that the steps before it give"):
        path = result.export_model(tmp_path / "model.joblib")
    rows = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(np.ravel(joblib.load(path).predict(rows)), values(result.pipeline, X), rtol=1e-9)
    with pytest.raises(ValueError, match="cannot hold a Ridge"):
        result.export_model(tmp_path / "model.keras")


@pytest.mark.parametrize("name", ["model.joblib", "model.pkl", "model.n4me"])
def test_a_model_of_methods_leaves_as_an_estimator_of_n4m(tmp_path, name):
    import joblib
    from n4m.roles import NativeEstimator

    result = RunResult(run([NATIVE]))
    path = result.export_model(tmp_path / name)
    model = NativeEstimator.from_n4me(path.read_bytes()) if name.endswith("n4me") else joblib.load(path)
    np.testing.assert_allclose(np.ravel(model.predict(X)), values(result.pipeline, X))


def test_a_base_model_of_a_stack_among_several_runs_is_exported_alone(tmp_path):
    import joblib

    stack = [
        {"branch": {"high": [{"model": Ridge(alpha=100.0), "name": "high"}], "low": [{"model": Ridge(alpha=0.1), "name": "low"}]}},
        {"merge": "predictions"}, {"model": Ridge(), "name": "meta"},
    ]
    result = RunResult(run([Ridge(alpha=5.0)], stack))
    row = result.filter(model_name="high", fold_id="avg", partition="val")[0]
    model = joblib.load(result.export_model(tmp_path / "high.joblib", source=row))
    expected = Ridge(alpha=100.0).fit(X, Y).predict(X)
    assert model.alpha == 100.0
    np.testing.assert_allclose(np.ravel(model.predict(X)), expected, rtol=1e-9)
    stored = load_model(result.export(tmp_path / "high.n4a", source=row), host=SklearnHost())
    np.testing.assert_allclose(values(stored, X), expected, rtol=1e-9)


def test_an_export_that_stops_in_the_middle_leaves_the_older_file(tmp_path):
    resource = pytest.importorskip("resource")
    path = tmp_path / "model.n4a"
    older, newer = run([Ridge(alpha=0.5)], [Ridge(alpha=50.0)])
    older.export(path)
    before, limits = path.read_bytes(), resource.getrlimit(resource.RLIMIT_FSIZE)
    try:  # A full disk: no file can have more than 1000 bytes.
        resource.setrlimit(resource.RLIMIT_FSIZE, (1000, limits[1]))
        with pytest.raises(Exception, match="File too large"):
            newer.export(path)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, limits)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
    np.testing.assert_allclose(values(load_model(path, host=SklearnHost()), X), predicted(older, X))


def test_the_result_lists_its_models_and_its_rows_hold_their_run(tmp_path):
    result = RunResult(run([Ridge(alpha=0.5)], [NATIVE], results_path=tmp_path / "out"))
    assert set(result.models) == {"Ridge", "ridge"}
    assert result.validate()["valid"]
    assert {id(row.run) for row in result.top(None)} == {id(one) for one in result.pipelines}
    folders = sorted((tmp_path / "out").iterdir())
    assert len(folders) == 2 and all((folder / "model.n4a").is_file() for folder in folders)


def test_a_model_read_from_its_file_knows_its_training_dataset(tmp_path):
    (made,) = run([Ridge(alpha=0.5)])
    loaded = load_model(made.export(tmp_path / "run.n4a"), host=SklearnHost())
    other = copy.deepcopy(RECORD)
    other["dataset"]["y"]["values"][0] += 1.0
    assert loaded.trained_on(RECORD)
    assert not loaded.trained_on(other)


def test_a_ridge_stack_refits_each_branch_on_all_training_rows(tmp_path):
    from sklearn.model_selection import cross_val_predict
    from test_sklearn_host import FOLDS

    def ridge(alpha):
        return {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": alpha, "scale_x": False}}}

    bases = [0.1, 10.0]
    (made,) = run([{"branch": [[ridge(alpha)] for alpha in bases]}, {"merge": "predictions"}, ridge(0.5)])
    learned = np.column_stack([cross_val_predict(Ridge(alpha), X, Y, cv=FOLDS) for alpha in bases])
    new = X[::-1] + 0.25
    asked = np.column_stack([Ridge(alpha).fit(X, Y).predict(new) for alpha in bases])
    expected = Ridge(0.5).fit(learned, Y).predict(asked)
    stored = load_model(made.export(tmp_path / "stack.n4a"))
    np.testing.assert_allclose(values(stored, new), expected, rtol=1e-8)


def test_a_classifier_keeps_the_order_of_its_probabilities_across_folds_and_in_its_file(tmp_path):
    from test_sklearn_host import CLASSES, FOLDS

    classifier = {"model": {"class": "n4m:models.classification.pls_logistic", "params": {"n_components": 1}}}
    (made,) = run_pipelines([{"dataset": CLASSES}], [[classifier]])
    rows = RunResult(made).predictions
    labels = np.unique(CLASSES["dataset"]["y"]["values"][:len(X)])
    for fold, (_, held) in enumerate(FOLDS):
        (row,) = rows.filter_predictions(partition="val", fold_id=f"fold{fold}")
        assert sorted(row["sample_indices"]) == held
        probabilities = np.asarray(row["y_proba"])
        assert probabilities.shape == (len(held), 3)
        assert np.all((0 <= probabilities) & (probabilities <= 1))
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), labels[probabilities.argmax(axis=1)])
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-12)
    stored = load_model(made.export(tmp_path / "classifier.n4a"))
    (before,) = made.predict(X)["classification_probabilities"]
    (after,) = stored.predict(X[::-1])["classification_probabilities"]
    assert before["class_labels"] == after["class_labels"]
    np.testing.assert_allclose(after["values"], before["values"][::-1], atol=1e-12)
