"""`n_jobs`, `checkpoint` and `progress` of a run that calls Python operators."""

import importlib.util
import json
import linecache
import os
import signal
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core._native_pipeline import run_pipeline, run_pipelines
from nirs4all_core._sdk import Sdk
from nirs4all_core._sklearn_host import SklearnHost
from nirs4all_core._workspace import open_workspace
from reads import everything, fits
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

DATA = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[3] / "conformance")) / "scenarios" / "data"
RECORD = json.loads((DATA / "native_composition_12x3.json").read_text())
SNV = "n4m:preprocessing.scatter.snv"
PLS = {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": {"_or_": [1, 2]}}}}


class Offset(TransformerMixin, BaseEstimator):
    """Adds a number of the global generator, which each fit seeds."""

    def fit(self, x, y=None):
        self.offset_ = np.random.random()
        return self

    def transform(self, x):
        return x + self.offset_


class Process(RegressorMixin, BaseEstimator):
    """Predicts the number of its process."""

    def fit(self, x, y):
        self.process_ = os.getpid()
        return self

    def predict(self, x):
        return np.full(len(x), float(self.process_))


class Refuses(RegressorMixin, BaseEstimator):
    def __init__(self, kind=ValueError):
        self.kind = kind

    def fit(self, x, y):
        raise self.kind("no fit here")

    def predict(self, x):
        return x[:, 0]


class Ends(Refuses):
    def fit(self, x, y):
        os._exit(3)


def run(steps, **options):
    return run_pipeline(RECORD, steps, host=SklearnHost(), run_id="run:workers", **options)


def assert_same(one, other):
    """The same models with the same values. Only the times and the notice of a checkpoint differ."""
    np.testing.assert_equal(everything(one), everything(other))
    assert (one.best.id, one.random_state, fits(one), one.warnings) == (other.best.id, other.random_state, fits(other), other.warnings)


@pytest.mark.parametrize("steps", [
    [SNV, PLS],
    [StandardScaler(), Ridge()],
    [StandardScaler(), {"_or_": [PLS, {"model": RandomForestRegressor(n_estimators=5)}]}],
    [Offset(), {"_or_": [PLS, {"model": Ridge(alpha=0.5)}]}],
], ids=["native", "host", "mixed random", "global generator"])
def test_the_workers_change_no_score(steps):
    one = run(steps)
    for jobs in (1, 4):
        assert_same(run(steps, n_jobs=jobs), one)


def test_each_worker_has_its_own_process():
    processes = set(run([Process()], n_jobs=3).best.predictions("cv").predicted)
    assert processes and os.getpid() not in processes


def test_the_operators_of_a_script_reach_the_workers(tmp_path):
    """The classes of `__main__` go to the workers, and nothing starts the script again."""
    script = tmp_path / "script.py"
    script.write_text(f"""
import json, sys
from pathlib import Path
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.linear_model import Ridge
print("started")
class Mine(Ridge):
    def predict(self, x):
        print("printed by an operator")
        return super().predict(x) + 1
data = json.loads(Path({str(DATA / "native_composition_12x3.json")!r}).read_text())
one, two = (run_pipeline(data, [Mine()], host=SklearnHost(), n_jobs=jobs, run_id="run:one") for jobs in (1, 2))
assert one.models.scores(each="fold").equals(two.models.scores(each="fold"))
print("done")
""")
    done = subprocess.run([sys.executable, script], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    lines = [line for line in done.stdout.splitlines() if "printed" not in line]
    assert lines == ["started", "done"]


def test_the_errors_of_a_worker_are_those_of_the_operator():
    for kind in (ValueError, KeyError):
        with pytest.raises(ValueError, match="no fit here") as one:
            run([Refuses(kind)])
        with pytest.raises(ValueError, match="no fit here") as two:
            run([Refuses(kind)], n_jobs=2)
        assert str(one.value) == str(two.value)
    with pytest.raises(ValueError, match="ended with the exit code 3"):
        run([Ends()], n_jobs=2)
    held = type("Held", (Ridge,), {"lock": threading.Lock()})
    with pytest.raises(ValueError, match="set `n_jobs` to 1"):
        run([Offset(), {"model": held()}], n_jobs=2)


def test_a_host_without_workers_is_refused():
    class Single:
        language = "python"

        def __init__(self):
            self.host = SklearnHost()

        def recipe(self, value):
            return self.host.recipe(value)

        def __call__(self, *frame):
            return self.host(*frame)

    with pytest.raises(ValueError, match="`python` host has no `worker` method: set `n_jobs` to 1"):
        run_pipeline(RECORD, [Ridge()], host=Single(), n_jobs=2)


def test_a_run_goes_on_after_an_error_of_its_progress(tmp_path):
    steps = [StandardScaler(), {"_or_": [PLS, {"model": RandomForestRegressor(n_estimators=5)}]}]
    whole = run(steps)
    tasks = []
    run(steps, progress=tasks.append)
    assert tasks[-1]["phase"] == "REFIT" and tasks[-1]["folds_done"] == tasks[-1]["folds_total"]
    assert all("node_id" in task for task in tasks)

    class Enough(Exception):
        pass

    for jobs in (1, 3):
        path, seen = tmp_path / f"{jobs}.jsonl", []

        def stop(task, seen=seen):
            seen.append(task)
            if len(seen) == len(tasks) // 2:
                raise Enough("I saw enough")

        with pytest.raises(Enough, match="I saw enough") as stopped:
            run(steps, n_jobs=jobs, checkpoint=path, progress=stop)
        assert str(path) in "".join(stopped.value.__notes__)
        assert len(seen) == len(tasks) // 2
        assert_same(run(steps, n_jobs=jobs, checkpoint=path), whole)
        with pytest.raises(ValueError, match="another recipe"):
            run([Ridge()], checkpoint=path)


def test_a_checkpoint_refuses_other_code_of_an_operator(tmp_path):
    path, script = tmp_path / "run.jsonl", tmp_path / "own_operator.py"
    text = "from sklearn.linear_model import Ridge\n\n\nclass Own(Ridge):\n    def predict(self, x):\n        return super().predict(x) + {}\n"

    def attempt(shift):
        script.write_text(text.format(shift))
        linecache.clearcache()
        module = importlib.util.module_from_spec(importlib.util.spec_from_file_location("own_operator", script))
        sys.modules["own_operator"] = module
        module.__spec__.loader.exec_module(module)
        return run([{"model": module.Own()}], checkpoint=path)

    first = attempt(0)
    assert_same(attempt(0), first)
    with pytest.raises(ValueError, match="the code of python:"):
        attempt(5)
    sys.modules.pop("own_operator")


def test_an_interruption_stops_the_run(tmp_path):
    path = tmp_path / "run.jsonl"
    steps = [{"model": Ridge(alpha=1.0)}]

    def interrupt(task):
        signal.raise_signal(signal.SIGINT)

    # A process that a shell started in the background ignores this signal.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            run(steps, checkpoint=path, progress=interrupt)
    finally:
        signal.signal(signal.SIGINT, before)
    assert_same(run(steps, checkpoint=path), run(steps))


@pytest.mark.parametrize("n_jobs", [1, 2])
@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit])
def test_a_stop_of_an_operator_reaches_the_caller(tmp_path, stop, n_jobs):
    options = {"host": SklearnHost(), "workspace": tmp_path / "project", "n_jobs": n_jobs}
    with pytest.raises(stop, match="no fit here"):
        run_pipeline(RECORD, [SNV, {"model": Refuses(stop)}], run_id="run:stopped", **options)
    # An error of an operator is the cause of the failure, with the line that raised it.
    with pytest.raises(ValueError, match="failed in Fit") as failure:
        run_pipeline(RECORD, [SNV, {"model": Refuses(KeyError)}], run_id="run:failed", **options)
    cause = failure.value.__cause__
    assert type(cause).__name__ == "KeyError"
    if n_jobs == 1:
        assert traceback.extract_tb(cause.__traceback__)[-1].name == "fit"
    run_pipeline(RECORD, [SNV, {"model": Ridge()}], run_id="run:after", **options)
    with open_workspace(tmp_path / "project") as workspace:
        runs = workspace.results().runs
        assert dict(zip(runs["run"], runs["status"], strict=True)) == {"run:failed": "failed", "run:after": "finished"}


def test_several_runs_tell_their_pair(tmp_path):
    tasks = []
    results, _ = run_pipelines([{"dataset": RECORD}], [[SNV, PLS], [Ridge()]], sdk=Sdk(SklearnHost()),
                               n_jobs=2, checkpoint=tmp_path / "runs.jsonl", progress=tasks.append)
    assert len(results.runs) == 2
    assert {task["pair"] for task in tasks} == {"pipelines[0] on datasets[0]", "pipelines[1] on datasets[0]"}
