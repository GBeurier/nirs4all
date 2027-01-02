"""Recipes with operators of several languages: Core starts the program of each other language."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from nirs4all_core import _models
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sdk import Sdk
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core.host import _HostProgram, read_answer, write_call
from reads import fits as fits_of
from sklearn.cross_decomposition import PLSRegression

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")
needs_r = pytest.mark.skipif(not os.environ.get("NIRS4ALL_HOST_R"), reason="needs NIRS4ALL_HOST_R, an Rscript with nirs4all and mixOmics")

DATA = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[3] / "conformance")) / "scenarios" / "data"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "host_programs"
RECORD = json.loads((DATA / "native_composition_12x3.json").read_text())
QUERY = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]])
SCALE = "n4m:preprocessing.scaling.standard_scale"
RIDGE = {"model": {"class": "python:sklearn.linear_model.Ridge", "params": {"alpha": 0.5}}}
RANGE = "python:sklearn.preprocessing.MinMaxScaler"


@pytest.fixture
def python_program(monkeypatch):
    monkeypatch.setenv("NIRS4ALL_HOST_PYTHON", sys.executable)


def load_model(path, host=None):
    return _models.load_model(path, Sdk(host))


def rows(run):
    """The predictions of each fold, then those of the final model."""
    return [*(run.best.predictions("cv", fold) for fold in run.best.folds()["fold"]), run.best.predictions("test")]


def texts(run):
    return [one.table().to_csv() for one in rows(run)]


def values(model):
    return model.predict(QUERY).predicted


def operators(run):
    """What ran each operator, by its name in the recipe."""
    return {f"{line['language']}:{line['operator']}": line for line in run.models.provenance().to_dict("records")}


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_a_program_gives_the_numbers_of_the_host_in_the_process(python_program, n_jobs):
    steps = [SCALE, RANGE, RIDGE]
    inside = run_pipeline(RECORD, steps, host=SklearnHost(), run_id="run:one")
    outside = run_pipeline(RECORD, steps, run_id="run:one", n_jobs=n_jobs)
    assert texts(outside) == texts(inside)
    ran = operators(outside)[RIDGE["model"]["class"]]
    assert ran == operators(inside)[RIDGE["model"]["class"]]
    assert (ran["library"], ran["version"]) == ("scikit-learn", sklearn.__version__)
    assert ran["program"] == f"Python {sys.version.split()[0]}"


def test_a_model_file_predicts_with_the_program(python_program, tmp_path, monkeypatch):
    run = run_pipeline(RECORD, [SCALE, RIDGE], host=SklearnHost())
    path = tmp_path / "model.n4a"
    run.export(path)
    expected = values(load_model(path, host=SklearnHost()))
    np.testing.assert_array_equal(values(load_model(path)), expected)
    monkeypatch.delenv("NIRS4ALL_HOST_PYTHON")
    with pytest.raises((RuntimeError, ValueError), match="set `NIRS4ALL_HOST_PYTHON` to the path"):
        load_model(path).predict(QUERY)


def test_a_language_without_a_program_is_refused_before_any_fit(monkeypatch, tmp_path):
    monkeypatch.delenv("NIRS4ALL_HOST_R", raising=False)
    fits = []
    recipe = [RANGE, {"model": {"class": "r:mixOmics::pls", "params": {"ncomp": 1}}}]
    with pytest.raises((RuntimeError, ValueError), match="no host of its language, only `python`: set `NIRS4ALL_HOST_R` to the path of the `Rscript`"):
        run_pipeline(RECORD, recipe, host=SklearnHost(), progress=fits.append)
    # A program that is not one of nirs4all says why it stops.
    if os.name == "nt":
        program = tmp_path / "Rscript.cmd"
        program.write_text("@echo off\necho there is no package called nirs4all 1>&2\nexit /b 1\n")
    else:
        program = tmp_path / "Rscript"
        program.write_text("#!/bin/sh\necho 'there is no package called nirs4all' >&2\nexit 1\n")
        program.chmod(0o755)
    with pytest.raises((RuntimeError, ValueError), match="stopped while it started .*exit (?:status|code): 1.*: there is no package called nirs4all"):
        run_pipeline(RECORD, recipe, host=[SklearnHost(), _HostProgram("r", program)], progress=fits.append)
    assert not fits


def test_an_operator_of_a_program_that_refuses_names_its_error(python_program):
    with pytest.raises((RuntimeError, ValueError), match="python:sklearn.linear_model.Ridge` refuses its parameters: .*alpha"):
        run_pipeline(RECORD, [{"model": {"class": "python:sklearn.linear_model.Ridge", "params": {"alpha": "much"}}}])


RECORDER = """
import json, sys
import numpy as np
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core.host import serve

class Recorder(SklearnHost):
    def __call__(self, fields, x=None, y=None, state=None):
        call = json.loads(fields)
        if call["action"] == "fit":
            shape = call["rows"]["x"]
            with open(sys.argv[1], "a") as log:
                print(json.dumps([np.frombuffer(x).reshape(shape).tolist(), np.frombuffer(y).tolist()]), file=log)
        return super().__call__(fields, x, y, state)

serve(Recorder)
"""


@pytest.mark.skipif(os.name == "nt", reason="the recorder is started by a shell script")
def test_a_fit_receives_only_the_rows_of_its_training(tmp_path):
    recorder, log, program = tmp_path / "recorder.py", tmp_path / "fits.jsonl", tmp_path / "python"
    recorder.write_text(RECORDER)
    program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{recorder}" "{log}"\n')
    program.chmod(0o755)
    run_pipeline(RECORD, [RIDGE], host=_HostProgram("python", str(program)))
    x, y = (np.array(block["values"], dtype=float) for block in (RECORD["dataset"]["sources"][0]["array"], RECORD["dataset"]["y"]))
    train = np.array(RECORD["dataset"]["partitions"]["values"]) == "train"
    folds = np.array([fold or "" for fold in RECORD["fold_ids"]])
    expected = [train & (folds != fold) for fold in sorted(set(folds[train]))] + [train]
    found = [json.loads(line) for line in log.read_text().splitlines()]
    key = json.dumps
    assert sorted(map(key, found)) == sorted(key([x[kept].tolist(), y[kept].ravel().tolist()]) for kept in expected)


def test_the_frames_of_the_documentation():
    """What `docs/host_programs.md` says, from the side of Core."""
    process = subprocess.Popen([sys.executable, "-m", "nirs4all_core.host"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ask(action, operator="sklearn.linear_model.LinearRegression", x=None, y=None, state=None, handle=None):
        shapes = {"x": None if x is None else x.shape, "y": None if y is None else y.shape}
        rows = {**shapes, "groups": None, "sample_weight": None, "axis": None, "metadata": {}}
        call = {"action": action, "operator": operator, "params": {}, "task": {"role": "regressor", "seed": 1}, "handle": handle, "rows": rows}
        write_call(process.stdin, json.dumps(call), *(None if block is None else block.astype("<f8").tobytes() for block in (x, y)), state)
        fields, block = read_answer(process.stdout)
        return json.loads(fields), block

    assert json.loads(read_answer(process.stdout)[0]) == {"protocol": 1, "language": "python", "version": f"Python {sys.version.split()[0]}"}
    x, y = np.array([[1.0], [2.0], [4.0]]), np.array([[3.0], [5.0], [9.0]])
    handle = ask("fit", x=x, y=y)[0]["handle"]
    state = ask("export", handle=handle)[1]
    loaded = ask("load", state=state)[0]["handle"]
    fields, block = ask("predict", x=np.array([[10.0]]), handle=loaded)
    assert fields["shape"] == [1, 1] and np.frombuffer(block, "<f8") == pytest.approx([21.0])
    refused = ask("fit", operator="sklearn.linear_model.Ridge", x=x[:0], y=y[:0])[0]["error"]
    assert refused["refused"] and refused["message"].startswith("ValueError: ")
    process.communicate(timeout=20)
    assert process.returncode == 0


@needs_r
def test_a_recipe_of_three_languages_gives_the_numbers_of_each_part(python_program, tmp_path, monkeypatch):
    model = {"model": {"class": "r:mixOmics::pls", "params": {"ncomp": 2}}}
    run = run_pipeline(RECORD, [SCALE, RANGE, model], host=SklearnHost(), n_jobs=2)
    alone = run_pipeline(RECORD, [model])
    known = run_pipeline(RECORD, [PLSRegression(2)], host=SklearnHost())
    for one, two, three in zip(rows(run), rows(alone), rows(known), strict=True):
        # A PLS that scales its columns does not see the two steps before it.
        np.testing.assert_allclose(one.predicted, three.predicted, atol=1e-9)
        np.testing.assert_allclose(two.predicted, three.predicted, atol=1e-9)
    ran = operators(run)["r:mixOmics::pls"]
    assert ran["library"] == "mixOmics" and ran["version"] and ran["program"].startswith("R ")

    path = tmp_path / "model.n4a"
    run.export(path)
    np.testing.assert_allclose(values(load_model(path)), values(known), atol=1e-9)
    monkeypatch.delenv("NIRS4ALL_HOST_R")
    with pytest.raises((RuntimeError, ValueError), match="`r:mixOmics::pls` of mixOmics .* needs a `r` host"):
        load_model(path, host=SklearnHost()).predict(QUERY)


@needs_r
def test_classes_seeds_and_refusals_of_r():
    record = json.loads((DATA / "native_composition_12x3.classes.json").read_text())
    forest = {"model": {"class": "r:ranger::ranger", "params": {"num.trees": 20}}}
    one, two = (run_pipeline(record, {"schema": "dag-ml.pipeline-dsl.v1", "generation": {"profile": "ordered-python-v1", "seed": 5}, "dsl": [forest]}, run_id="run:r") for _ in range(2))
    assert texts(one) == texts(two)
    fits = fits_of(one)
    assert fits and all(fit["received"] == ["seed"] for fit in fits)
    found, known = ({label for own in rows(one) for label in getattr(own, side)} for side in ("predicted", "measured"))
    assert found and found <= known
    with pytest.raises((RuntimeError, ValueError), match="glmnet.* refuses its parameters: .*lambda"):
        run_pipeline(RECORD, [{"model": {"class": "r:glmnet::glmnet"}}])
    with pytest.raises((RuntimeError, ValueError), match="r:stats::sd cannot be used as a Model step"):
        run_pipeline(RECORD, [{"model": {"class": "r:stats::sd", "params": {"x": [1, 2]}}}])


def check_small_program(run, path, expected, code):
    """Each fit received a seed. The run, and its model file read again, give these predictions."""
    fits = fits_of(run)
    assert len({fit["seed"] for fit in fits}) == len(fits) > 0
    np.testing.assert_allclose(values(run), expected, atol=1e-9)
    run.export(path)
    np.testing.assert_allclose(values(load_model(path)), expected, atol=1e-9)
    # The code of the user changes after the training.
    code.write_text(code.read_text() + "\n")
    with pytest.warns(UserWarning, match="has other code here"):
        values(load_model(path))


@pytest.fixture
def training_rows():
    """The rows of the partition `train`; the two others have targets of 30 and -30."""
    rows = np.array(RECORD["dataset"]["partitions"]["values"]) == "train"
    x, y = (np.array(block["values"], dtype=float) for block in (RECORD["dataset"]["sources"][0]["array"], RECORD["dataset"]["y"]))
    return x[rows], y[rows]


@pytest.mark.skipif(not os.environ.get("NIRS4ALL_HOST_OCTAVE"), reason="needs NIRS4ALL_HOST_OCTAVE")
def test_a_model_of_octave(monkeypatch, tmp_path, training_rows):
    from sklearn.linear_model import Ridge

    bindings = Path(__file__).resolve().parents[2]
    code = tmp_path / "line_model.m"
    code.write_text((FIXTURES / "line_model.m").read_text())
    monkeypatch.setenv("OCTAVE_PATH", os.pathsep.join([str(bindings / "matlab"), str(tmp_path)]))
    run = run_pipeline(RECORD, [{"model": {"class": "octave:line_model", "params": {"alpha": 0.5}}}])
    assert operators(run)["octave:line_model"]["program"].startswith("Octave ")
    check_small_program(run, tmp_path / "model.n4a", Ridge(alpha=0.5).fit(*training_rows).predict(QUERY), code)


@pytest.mark.skipif(not os.environ.get("NIRS4ALL_HOST_JAVASCRIPT"), reason="needs NIRS4ALL_HOST_JAVASCRIPT")
def test_a_model_of_node(monkeypatch, tmp_path, training_rows):
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "nirs4all").symlink_to(Path(__file__).resolve().parents[2] / "wasm", target_is_directory=True)
    (tmp_path / "models.mjs").write_text((FIXTURES / "mean_model.mjs").read_text())
    monkeypatch.chdir(tmp_path)
    model = "javascript:./models.mjs#mean"
    run = run_pipeline(RECORD, [{"model": {"class": model, "params": {"shift": 2}}}])
    assert operators(run)[model]["program"].startswith("Node.js ")
    check_small_program(run, tmp_path / "model.n4a", [training_rows[1].mean() + 2] * len(QUERY), tmp_path / "models.mjs")
