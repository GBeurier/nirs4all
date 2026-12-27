"""Models outside the run that made them, and the files that a run leaves for other programs."""

import copy
import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core import FittedModel, NativePipeline, RunResult, SklearnHost, load_model, retrain_model, run_pipelines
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
    assert load_model(tmp_path / "other.n4a") is None


def test_the_model_of_the_host_leaves_alone(tmp_path):
    import joblib

    result = RunResult(run([Ridge(alpha=0.5)]))
    model = joblib.load(result.export_model(tmp_path / "model.joblib"))
    np.testing.assert_allclose(np.ravel(model.predict(X)), values(result.pipeline, X))
    with pytest.raises(ValueError, match="a model of Methods.*`export`"):
        RunResult(run([NATIVE])).export_model(tmp_path / "native.joblib")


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
