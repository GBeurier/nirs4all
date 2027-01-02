"""The `.n4a` of a recipe run whose operators are of scikit-learn: written in one process,
and read, predicted and trained again in another."""

import copy
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core import _models
from nirs4all_core._native_pipeline import command, run_pipeline
from nirs4all_core._sdk import Sdk
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core._workspace import create_workspace, open_workspace
from reads import everything
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from sklearn.svm import SVR
from test_sklearn_host import CLASSES, RECORD, X, Y, by_hand, predicted

LIBRARY = os.environ.get("N4M_LIBRARY_PATH", "")
pytestmark = pytest.mark.skipif(not LIBRARY, reason="needs the Methods library")
SNV = {"class": "n4m:preprocessing.scatter.snv"}


def load_model(path, host=None):
    """The model of a file, whose operators run in `host`, or in scikit-learn here."""
    return _models.load_model(path, Sdk(host or SklearnHost()))


# A new process, that has only the file. Its host never saw the recipe.
LATER = """
import json, sys, warnings
import numpy as np
from nirs4all_core._models import load_model
from nirs4all_core._sdk import Sdk
from nirs4all_core._sklearn_host import SklearnHost
warnings.filterwarnings("error", message=".*was fitted with")
path, rows, record = sys.argv[1:]
model = load_model(path, Sdk(SklearnHost()))
rows = json.loads(open(rows).read())
rows = np.array(rows) if isinstance(rows, list) else rows
values = lambda model: model.predict(rows).predicted.tolist()
answer = {"values": values(model)}
try:
    answer["again"] = values(model.retrain(json.loads(open(record).read())))
except ValueError as error:
    answer["error"] = str(error)
print(json.dumps(answer))
"""


def in_a_new_process(tmp_path, path, record=RECORD, rows=None):
    (tmp_path / "x.json").write_text(json.dumps(rows or X.tolist()))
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
    expected = predicted(result, X).tolist()
    assert later["values"] == expected
    if retrains:
        assert later["again"] == expected
    else:
        assert "was made in another session" in later["error"] and "pass the recipe again" in later["error"]


def several_sources():
    """The rows of `RECORD` with a second source, in another order."""
    record = json.loads(json.dumps(RECORD))
    spectra = record["dataset"]["sources"][0]
    values = np.asarray(spectra["array"]["values"])
    second = {**spectra, "name": "second", "sample_ids": spectra["sample_ids"][::-1]}
    second["array"] = {**spectra["array"], "values": np.square(values[::-1]).tolist()}
    record["dataset"]["sources"].append(second)
    return record


def scans():
    """The rows of `RECORD` two by two: a sample has two scans."""
    record = json.loads(json.dumps(RECORD))
    dataset = record["dataset"]
    names = [f"leaf{index // 2}" for index in range(len(dataset["sample_ids"]))]
    dataset["metadata"] = {**(dataset.get("metadata") or {}), "leaf": names}
    record["fold_ids"] = np.repeat(record["fold_ids"][::2], 2).tolist()
    dataset["y"]["values"] = np.repeat(dataset["y"]["values"][::2], 2, axis=0).tolist()
    return record


@pytest.mark.parametrize("record, steps", [
    (several_sources(), [StandardScaler(), Ridge(alpha=0.25)]),
    (several_sources(), [{"branch": {"by_source": True, "steps": {"second": [PCA(2)], "spectra": [SNV]}}}, {"merge": {"sources": "concat"}}, Ridge(alpha=0.25)]),
    (scans(), [{"rep_to_sources": "leaf"}, SNV, Ridge(alpha=0.25)]),
    (scans(), [{"rep_to_pp": "leaf"}, StandardScaler(), Ridge(alpha=0.25)]),
])
def test_a_new_process_reads_several_sources_and_repetitions(tmp_path, record, steps):
    result = run_pipeline(record, steps, host=SklearnHost(), run_id="run:kept")
    path = result.export(tmp_path / "model.n4a")
    later = in_a_new_process(tmp_path, path, record, record)
    answer = result.predict(record)
    assert later["values"] == answer.predicted.tolist()
    np.testing.assert_allclose(later["again"], answer.predicted, rtol=1e-12)

    with create_workspace(tmp_path / "workspace", sdk=Sdk(SklearnHost())) as workspace:
        workspace.add(result)
        kept = workspace.results(run="run:kept").best.predict(record)
    assert kept.sample_ids.tolist() == answer.sample_ids.tolist()
    assert kept.predicted.tolist() == answer.predicted.tolist()


def test_the_archive_names_the_library_and_other_programs_read_it(tmp_path, monkeypatch):
    import sklearn

    result = run_pipeline(RECORD, [SNV, Ridge()], host=SklearnHost())
    path = result.export(tmp_path / "model.n4a")
    view = command("inspect_n4a", {"archive": path})
    with zipfile.ZipFile(path) as file:
        states = [state["artifact"] for state in json.loads(file.read("dagml/model.json"))["execution_bundle"]["refit_artifacts"]]
    ridge = next(state for state in states if state["kind"] == "host_estimator")
    assert ridge["plugin"] == "python:sklearn.linear_model.Ridge"
    assert ridge["plugin_version"] == f"scikit-learn {sklearn.__version__}"
    assert ridge["content_fingerprint"] in {member["sha256"] for member in view["readability"]["manifest"]["members"]}
    expected = f"`python:sklearn.linear_model.Ridge` of scikit-learn {sklearn.__version__}.* needs a `python` host that has it"
    monkeypatch.delenv("NIRS4ALL_HOST_PYTHON", raising=False)  # Core starts a Python itself when it has the name of one.
    with pytest.raises((RuntimeError, ValueError), match=expected):
        _models.load_model(path, Sdk()).predict(X)
    # An export takes the place of an older file.
    path.write_bytes(b"older")
    assert result.export(path) == path and command("inspect_n4a", {"archive": path})


class Library(SklearnHost):
    """The host of another version of scikit-learn."""

    def _describe(self, name, made=None):
        found = super()._describe(name, made)
        return found and {**found, "library": "scikit-learn 99.0.0"}


def test_another_major_version_warns(tmp_path):
    result = run_pipeline(RECORD, [Ridge()], host=SklearnHost())
    path = result.export(tmp_path / "model.n4a")
    model = load_model(path, Library())
    with pytest.warns(UserWarning, match=r"was fitted with scikit-learn \d.* and runs here with scikit-learn 99.0.0"):
        np.testing.assert_array_equal(predicted(model, X), predicted(result, X))


OWN = """
from sklearn.preprocessing import StandardScaler
class Own(StandardScaler):
    def transform(self, X):
        return 1 * super().transform(X)
"""
TRAIN = """
import json, sys
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sklearn_host import SklearnHost
from own_steps import Own
from sklearn.linear_model import Ridge
record = json.loads(open(sys.argv[1]).read())
run_pipeline(record, [Own(), Ridge()], host=SklearnHost()).export(sys.argv[2])
"""
READ = """
import json, sys, warnings
import numpy as np
from nirs4all_core._models import load_model
from nirs4all_core._sdk import Sdk
from nirs4all_core._sklearn_host import SklearnHost
with warnings.catch_warnings(record=True) as found:
    warnings.simplefilter("always")
    load_model(sys.argv[2], Sdk(SklearnHost())).predict(np.array(json.loads(open(sys.argv[1]).read())))
print(json.dumps([str(item.message) for item in found]))
"""


def test_the_code_of_the_user_that_changed_or_left_since_the_training(tmp_path):
    """No library version follows a class of the user: its code is compared."""
    module, path = tmp_path / "own_steps.py", tmp_path / "model.n4a"
    (tmp_path / "record.json").write_text(json.dumps(RECORD))
    (tmp_path / "x.json").write_text(json.dumps(X.tolist()))

    def later(program, rows):
        paths = [str(tmp_path / rows), str(path)]
        environment = os.environ | {"PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path]), "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run([sys.executable, "-c", program, *paths], capture_output=True, text=True, check=False, env=environment)

    module.write_text(OWN)
    done = later(TRAIN, "record.json")
    assert done.returncode == 0, done.stderr
    changed = "has other code here"
    assert changed not in later(READ, "x.json").stdout
    module.write_text(OWN.replace("1 *", "2 *"))
    warned = later(READ, "x.json")
    assert warned.returncode == 0, warned.stderr
    assert sum(changed in text and "own_steps.Own" in text for text in json.loads(warned.stdout)) == 1
    module.unlink()
    assert "`python:own_steps.Own`" in later(READ, "x.json").stderr


def test_the_file_of_several_final_models_trains_the_best_one_again(tmp_path):
    steps = [{"model": {"_or_": [Ridge(alpha=alpha) for alpha in (100.0, 0.25, 4.0)]}}]
    host = SklearnHost()
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"pipeline": host.recipe(steps)}, "refit": {"top_k": 2}}
    result = run_pipeline(RECORD, recipe, host=host)
    best = min((0.25, 4.0, 100.0), key=lambda alpha: np.sum((by_hand(lambda: Ridge(alpha=alpha)) - Y) ** 2))
    model = load_model(result.export(tmp_path / "model.n4a"))
    expected = Ridge(alpha=best).fit(X, Y).predict(X)
    np.testing.assert_allclose(predicted(model, X), expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(predicted(model.retrain(RECORD), X), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("model, new_model", [
    ({"model": Ridge(alpha=0.25)}, None),
    ({"model": {"_or_": [Ridge(alpha=0.25), Ridge(alpha=4.0)]}}, None),
    ({"model": Ridge(alpha=0.25)}, {"model": SVR(C=3.0)}),
    ({"model": Ridge(), "finetune_params": {"engine": "n4m", "n_trials": 2, "model_params": {"alpha": [0.1, 1.0]}}}, {"model": Ridge(alpha=0.5)}),
])
def test_a_transfer_keeps_the_steps_before_the_model(tmp_path, model, new_model):

    steps = [StandardScaler(), {"y_processing": MinMaxScaler()}, model]
    result = run_pipeline(RECORD, steps, host=SklearnHost())
    archive = result.export(tmp_path / "model.n4a")
    new = json.loads(json.dumps(RECORD))
    X_new, y_old = X[::-1] * 1.5 + 2, Y.reshape(12, -1)
    y_new = y_old * 3 - 7
    new["dataset"]["sources"][0]["array"]["values"][:12] = X_new.tolist()
    new["dataset"]["y"]["values"][:12] = y_new.reshape(Y.shape).tolist()
    made = load_model(archive).retrain(new, mode="transfer", new_model=new_model)
    transferred = made.export(tmp_path / "transferred.n4a")

    # The same fit by scikit-learn alone: scalers of the old rows, model of the new rows.
    scaler, target = StandardScaler().fit(X), MinMaxScaler().fit(y_old)
    models = [new_model["model"]] if new_model else [Ridge(alpha=0.25), Ridge(alpha=4.0)]
    expected = []
    for estimator in models:
        estimator.fit(scaler.transform(X_new), target.transform(y_new).ravel())
        expected.append(target.inverse_transform(estimator.predict(scaler.transform(X_new)).reshape(-1, 1)).ravel())
    values = predicted(load_model(transferred), X_new)
    # The run selects the small alpha: the target is linear in the bands.
    np.testing.assert_allclose(values, expected[0], rtol=1e-10)

    # A full retrain of a model without folds fits every step again.
    assert not np.allclose(predicted(made.retrain(new), X_new), values)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="nothing is closed to this user")
def test_an_export_that_fails_leaves_the_older_file(tmp_path):
    result = run_pipeline(RECORD, [StandardScaler(), Ridge()], host=SklearnHost())
    folder, taken = tmp_path / "closed", tmp_path / "closed" / "taken.n4a"
    taken.mkdir(parents=True)
    (taken / "notes.txt").write_text("mine")
    (folder / "model.n4a").write_bytes(b"older")
    with pytest.raises((RuntimeError, ValueError)):
        result.export(taken)
    folder.chmod(0o555)
    try:
        for name in ("model.n4a", "new.n4a"):
            with pytest.raises((RuntimeError, ValueError)):
                result.export(folder / name)
    finally:
        folder.chmod(0o755)
    assert sorted(path.name for path in folder.iterdir()) == ["model.n4a", "taken.n4a"]
    assert (folder / "model.n4a").read_bytes() == b"older"


def test_an_export_makes_its_folder(tmp_path):
    result = run_pipeline(RECORD, [StandardScaler(), Ridge()], host=SklearnHost())
    made = load_model(result.export(tmp_path / "new" / "deep" / "model.n4a"))
    np.testing.assert_allclose(predicted(made, X), predicted(result, X), rtol=1e-12)


def test_a_transfer_replaces_a_model_written_without_its_key(tmp_path):
    """`[StandardScaler(), Ridge()]` ends in its model too."""
    archive = run_pipeline(RECORD, [StandardScaler(), Ridge()], host=SklearnHost()).export(tmp_path / "bare.n4a")
    made = load_model(archive).retrain(RECORD, mode="transfer", new_model={"model": Ridge(alpha=9.0)})
    again = load_model(made.export(tmp_path / "transferred.n4a"))
    scaler = StandardScaler().fit(X)
    np.testing.assert_allclose(predicted(again, X), Ridge(alpha=9.0).fit(scaler.transform(X), Y).predict(scaler.transform(X)), rtol=1e-9)


def test_a_transfer_keeps_the_parameters_that_a_search_found(tmp_path):
    search = {"model": Ridge(), "finetune_params": {"engine": "n4m", "sampler": "grid", "model_params": {"alpha": [0.001, 1000.0]}}}
    archive = run_pipeline(RECORD, [StandardScaler(), search], host=SklearnHost()).export(tmp_path / "searched.n4a")
    new = copy.deepcopy(RECORD)
    new["dataset"]["y"]["values"] = (3 * np.asarray(RECORD["dataset"]["y"]["values"]) + 1).tolist()
    scaled = StandardScaler().fit_transform(X)
    made = load_model(load_model(archive).retrain(new, mode="transfer").export(tmp_path / "transferred.n4a"))
    np.testing.assert_allclose(predicted(made, X), Ridge(alpha=0.001).fit(scaled, 3 * Y + 1).predict(scaled), rtol=1e-9)


def test_a_transfer_names_what_it_cannot_keep(tmp_path):
    stack = [{"branch": [[StandardScaler(), Ridge()], [Ridge()]]}, {"merge": "predictions"}, Ridge()]
    for index, (steps, new_model, text) in enumerate([
        (stack, None, "several that learn from each other"),
        ([StandardScaler(), {"model": Ridge()}], StandardScaler(), "cannot be used as a Model step"),
    ]):
        archive = run_pipeline(RECORD, steps, host=SklearnHost()).export(tmp_path / f"{index}.n4a")
        with pytest.raises(ValueError, match=text):
            load_model(archive).retrain(RECORD, mode="transfer", new_model=new_model)


def test_a_workspace_predicts_with_the_model_of_a_run(tmp_path, monkeypatch):
    result = run_pipeline(RECORD, [StandardScaler(), Ridge()], host=SklearnHost(), run_id="run:kept")
    root, names = tmp_path / "workspace", [f"new{i}" for i in range(12)]
    create_workspace(root).add(result.save(tmp_path / "results"))
    with open_workspace(root, sdk=Sdk(SklearnHost())) as workspace:
        model = workspace.results(run="run:kept").best
        answer = model.predict(X, sample_ids=names)
        np.testing.assert_array_equal(predicted(model, X), answer.predicted)
        assert model.predict(X, sample_ids=np.arange(len(X))).sample_ids.tolist() == list(map(str, range(len(X))))
    monkeypatch.delenv("NIRS4ALL_HOST_PYTHON", raising=False)
    with open_workspace(root, sdk=Sdk()) as workspace, pytest.raises((RuntimeError, ValueError), match="needs a `python` host"):
        workspace.results(run="run:kept").best.predict(X, sample_ids=names)
    assert answer.sample_ids.tolist() == names
    np.testing.assert_array_equal(answer.predicted, predicted(result, X))


def test_a_workspace_keeps_the_search_and_writes_the_model_without_loading_it(tmp_path, monkeypatch):
    search = {"n_trials": 2, "sampler": "grid", "model_params": {"alpha": [0.1, 9.0]}}
    result = run_pipeline(RECORD, [{"model": Ridge(), "finetune_params": search}], host=SklearnHost(), run_id="run:search", workspace=tmp_path / "workspace")
    assert sorted(result.searches["params.alpha"][-2:]) == [0.1, 9.0]
    files = {file: file.read_bytes() for file in (tmp_path / "workspace").rglob("*") if file.is_file()}
    for loader in ("pickle.loads", "joblib.load"):
        monkeypatch.setattr(loader, lambda *_: pytest.fail("the model was loaded"))
    with open_workspace(tmp_path / "workspace", sdk=Sdk(SklearnHost())) as workspace:
        before, stored = workspace.index(), workspace.results(run="run:search")
        np.testing.assert_equal(stored.searches.to_dict("list"), result.searches.to_dict("list"))
        path = stored.best.export(tmp_path / "model.n4a")
        assert workspace.index() == before
        np.testing.assert_equal(everything(stored), everything(result))
    monkeypatch.undo()
    assert {file: file.read_bytes() for file in files} == files
    np.testing.assert_array_equal(predicted(load_model(path), X), predicted(result, X))


def test_an_object_of_the_user_never_takes_the_place_of_another(tmp_path):
    path = run_pipeline(RECORD, [FunctionTransformer(np.tanh), Ridge()], host=SklearnHost()).export(tmp_path / "model.n4a")
    host = SklearnHost()
    run_pipeline(RECORD, [FunctionTransformer(np.cbrt), Ridge()], host=host)
    with pytest.raises(ValueError, match="pass the recipe again"):
        load_model(path, host).retrain(RECORD)
