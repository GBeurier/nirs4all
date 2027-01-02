"""The command line of Core, started in the process of Python."""

import json
import sys

import pytest
from nirs4all_core import _native_pipeline
from nirs4all_core._results import open_results

pytest.importorskip("nirs4all_core._native")


def test_a_command_writes_its_result_or_its_refusal(tmp_path, capfd):
    workspace = str(tmp_path / "results")
    assert _native_pipeline.run_command(["create_workspace", "--workspace", workspace]) == 0
    assert json.loads(capfd.readouterr().out)["project_id"] == "workspace"
    assert _native_pipeline.run_command(["workspace-runs", "--workspace", workspace]) == 0
    assert json.loads(capfd.readouterr().out) == []
    assert _native_pipeline.run_command(["create_workspace", "--workspace", workspace]) == 1
    assert "already a workspace" in capfd.readouterr().err


def _request(folder, model):
    """The files of a run of 12 rows, and the path of its request."""
    (folder / "spectra.csv").write_text("1000;1010;1020\n" + "".join(f"{row % 5};{row % 3};{row * row % 7}\n" for row in range(12)))
    (folder / "moisture.csv").write_text("moisture\n" + "".join(f"{row % 5 + 1}\n" for row in range(12)))
    (folder / "dataset.json").write_text(json.dumps({"train_x": "spectra.csv", "train_y": "moisture.csv"}))
    request = {"pipeline": [{"split": "kfold", "n_splits": 3}, {"model": {"class": model}}], "dataset": str(folder / "dataset.json")}
    (folder / "run.json").write_text(json.dumps(request))
    return ["run", "--input", str(folder / "run.json")]


def test_run_names_what_is_missing(tmp_path, capfd, monkeypatch):
    library = pytest.importorskip("n4m").library_path()
    monkeypatch.delenv("NIRS4ALL_HOST_PYTHON", raising=False)

    def refusal(arguments):
        assert _native_pipeline.run_command(arguments) == 1
        return capfd.readouterr().err

    command = _request(tmp_path, "sklearn.linear_model.Ridge")
    assert "missing --run-id, a name for this run" in refusal(command)
    assert "print(n4m.library_path())" in refusal([*command, "--run-id", "first"])
    options = ["--run-id", "first", "--methods-library", library]
    told = refusal([*command, *options])
    assert "as in `python:sklearn.linear_model.Ridge`, and set `NIRS4ALL_HOST_PYTHON` to the path of a Python" in told
    (tmp_path / "run.yaml").write_text("pipeline: []")
    assert "--input of `run` is a JSON file" in refusal(["run", "--input", str(tmp_path / "run.yaml"), *options])


def test_run_fits_methods_operators_and_those_of_python(tmp_path, capfd, monkeypatch):
    library = pytest.importorskip("n4m").library_path()
    monkeypatch.setenv("NIRS4ALL_HOST_PYTHON", sys.executable)
    for model in ("n4m:models.regularized.ridge", "python:sklearn.linear_model.Ridge"):
        command, folder = _request(tmp_path, model), tmp_path / model.partition(":")[0]
        assert _native_pipeline.run_command([*command, "--run-id", "first", "--methods-library", library, "--destination", str(folder)]) == 0
        assert json.loads(capfd.readouterr().out) == {"results": str(folder), "charts": [], "rows": []}
        assert len(open_results(folder).best.predictions("cv")) == 12
