"""The `.n4a` of a recipe run whose operators are of scikit-learn: written in one process,
and read, predicted and trained again in another."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core import (
    NativePipeline,
    RunResult,
    SklearnHost,
    inspect_n4a_bytes,
    native_workspace,
    open_workspace,
    predict_n4a_native,
    retrain_n4a_native,
    run_pipeline,
)
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from test_sklearn_host import CLASSES, RECORD, X, predicted

LIBRARY = os.environ.get("N4M_LIBRARY_PATH", "")
pytestmark = pytest.mark.skipif(not LIBRARY, reason="needs the Methods library")
SNV = {"class": "n4m:preprocessing.scatter.snv"}

# A new process, that has only the file. Its host never saw the recipe.
LATER = """
import json, sys, warnings
import numpy as np
from nirs4all_core import NativePipeline, SklearnHost
warnings.filterwarnings("error", message=".*was fitted with")
path, rows, record = sys.argv[1:]
model = NativePipeline.load(path, host=SklearnHost())
x = json.loads(open(rows).read())
values = lambda model: model.predict(x)["outputs"][0]["predictions"][0]["values"]
answer = {"values": values(model)}
try:
    answer["again"] = values(model.retrain(json.loads(open(record).read())))
except ValueError as error:
    answer["error"] = str(error)
print(json.dumps(answer))
"""


def in_a_new_process(tmp_path, path, record=RECORD):
    (tmp_path / "x.json").write_text(json.dumps(X.tolist()))
    (tmp_path / "record.json").write_text(json.dumps(record))
    arguments = [sys.executable, "-c", LATER, path, tmp_path / "x.json", tmp_path / "record.json"]
    done = subprocess.run([str(item) for item in arguments], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("record, steps, retrains", [
    (RECORD, [StandardScaler(), Ridge(alpha=0.25)], True),
    (RECORD, [SNV, {"model": {"_or_": [Ridge(alpha=0.25), Ridge(alpha=4.0)]}}], True),
    # A tuple, a nested operator and a number whose type counts keep their form in the recipe.
    (RECORD, [MinMaxScaler(feature_range=(0, 2)), make_pipeline(PCA(2), Ridge(alpha=0.5))], True),
    (RECORD, [RandomForestRegressor(n_estimators=5, max_samples=1.0, random_state=1)], True),
    (CLASSES, [make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=5, random_state=1))], True),
    # No text for a function: the fitted object predicts, and a refit asks for the recipe.
    (RECORD, [FunctionTransformer(np.tanh), Ridge()], False),
])
def test_a_new_process_predicts_and_retrains(tmp_path, record, steps, retrains):
    result = run_pipeline(record, steps, host=SklearnHost())
    path = result.export(tmp_path / "model.n4a")
    later = in_a_new_process(tmp_path, path, record)
    expected = result.predict(X)["outputs"][0]["predictions"][0]["values"]
    assert later["values"] == expected
    if retrains:
        assert later["again"] == expected
    else:
        assert "was made in another session" in later["error"] and "pass the recipe again" in later["error"]


def test_the_archive_names_the_library_and_other_programs_read_it(tmp_path):
    import sklearn

    result = RunResult(run_pipeline(RECORD, [SNV, Ridge()], host=SklearnHost()))
    path = result.export(tmp_path / "model.n4a")
    view = inspect_n4a_bytes(path.read_bytes())
    assert view["training"]["outcome"]["score_set"] == result.pipeline.outcome["score_set"]
    model = NativePipeline.load(path)
    states = [state["artifact"] for state in model.to_dict()["package"]["execution_bundle"]["refit_artifacts"]]
    ridge = next(state for state in states if state["kind"] == "host_estimator")
    assert ridge["plugin"] == "python:sklearn.linear_model.Ridge"
    assert ridge["plugin_version"] == f"scikit-learn {sklearn.__version__}"
    assert ridge["content_fingerprint"] in {member["sha256"] for member in view["manifest"]["members"]}
    expected = f"`python:sklearn.linear_model.Ridge` of scikit-learn {sklearn.__version__}.* needs a `python` host that has it"
    with pytest.raises((RuntimeError, ValueError), match=expected):
        model.predict(X)
    # An export never replaces a file.
    with pytest.raises(RuntimeError):
        result.export(path)


class Library(SklearnHost):
    """The host of another version of scikit-learn."""

    def _describe(self, name):
        found = super()._describe(name)
        return found and {**found, "library": "scikit-learn 99.0.0"}


def test_another_major_version_warns(tmp_path):
    result = run_pipeline(RECORD, [Ridge()], host=SklearnHost())
    path = result.export(tmp_path / "model.n4a")
    model = NativePipeline.load(path, host=Library())
    with pytest.warns(UserWarning, match=r"was fitted with scikit-learn \d.* and runs here with scikit-learn 99.0.0"):
        np.testing.assert_array_equal(predicted(model, X), predicted(result, X))


def test_the_native_entries_take_a_host(tmp_path):
    from hashlib import sha256
    from pathlib import Path

    runtime = {"methods_library_path": LIBRARY, "methods_library_sha256": sha256(Path(LIBRARY).read_bytes()).hexdigest()}
    result = run_pipeline(RECORD, [StandardScaler(), Ridge()], host=SklearnHost())
    archive = result.export(tmp_path / "model.n4a").read_bytes()
    record = json.dumps(RECORD).encode()
    asked = {"record": record, "entrypoint": "predict-external", "source_id": "spectra", "partition": "train",
             "request_id": "request:host", "run_id": "run:host", **runtime}
    answer = predict_n4a_native(archive, host=SklearnHost(), **asked)
    block = answer["replay"]["outputs"][0]["predictions"][0]
    values = dict(zip(block["sample_ids"], block["values"], strict=True))
    np.testing.assert_array_equal([values[f"r{i}"][0] for i in range(12)], predicted(result, X))
    with pytest.raises(ValueError, match="native n4a prediction refused: .*needs a `python` host"):
        predict_n4a_native(archive, **asked)
    again = retrain_n4a_native(archive, record=record, run_id="run:again", container_id="again", host=SklearnHost(), **runtime)
    answer = predict_n4a_native(again["archive_bytes"], host=SklearnHost(), **asked)
    assert answer["replay"]["outputs"][0]["predictions"][0]["values"] == block["values"]


def test_a_workspace_predicts_with_the_model_of_a_run(tmp_path):
    result = RunResult(run_pipeline(RECORD, [StandardScaler(), Ridge()], host=SklearnHost(), run_id="run:kept"))
    saved = result.save(tmp_path / "experiment")
    root = tmp_path / "workspace"
    native_workspace(root, "create", project_id="kept")
    native_workspace(root, "import_experiment", artifact=saved["path"])
    names = [f"new{i}" for i in range(12)]
    with open_workspace(root) as workspace:
        answer = workspace.session("run:kept", host=SklearnHost()).predict(X, sample_ids=names)
        with pytest.raises((RuntimeError, ValueError), match="needs a `python` host"):
            workspace.session("run:kept").predict(X, sample_ids=names)
    assert answer["sample_ids"] == names
    np.testing.assert_array_equal(np.array(answer["y_pred"])[:, 0], predicted(result.pipeline, X))


def test_an_object_of_the_user_never_takes_the_place_of_another(tmp_path):
    path = run_pipeline(RECORD, [FunctionTransformer(np.tanh), Ridge()], host=SklearnHost()).export(tmp_path / "model.n4a")
    host = SklearnHost()
    run_pipeline(RECORD, [FunctionTransformer(np.cbrt), Ridge()], host=host)
    with pytest.raises(ValueError, match="pass the recipe again"):
        NativePipeline.load(path, host=host).retrain(RECORD)
