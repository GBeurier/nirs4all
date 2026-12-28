"""Exercise one native snapshot through installed Python, R, Octave and Node."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core._native_pipeline import run_pipeline
from nirs4all_core._results import open_experiment
from nirs4all_core._run_result import RunResult
from nirs4all_core._workspace import import_workspace, open_workspace, save_workspace

HERE = Path(__file__).resolve().parent

R_CLIENT = """
library(nirs4all)
request <- jsonlite::read_json("request.json", simplifyVector = TRUE)
expected <- jsonlite::read_json("rows.json", simplifyVector = FALSE, bigint_as_char = TRUE)
methods <- Sys.getenv("N4M_LIBRARY_PATH")
ask <- function(name, ...) nirs4all_command("workspace", list(workspace = "restored", methods_library = methods),
  list(schema = "nirs4all.native-workspace.v1", read_only = TRUE, operation = list(name = name, ...)))
exact <- function(answer) jsonlite::fromJSON(nirs4all_native_json(answer), simplifyVector = FALSE, bigint_as_char = TRUE)
run_id <- request$run_id
stopifnot(identical(ask("list")$result$runs[[1L]]$run_id, run_id),
          identical(exact(ask("query", run_id = run_id))$result$predictions, expected))
prediction <- ask("predict_matrix", run_id = run_id, x = request$x, sample_ids = request$sample_ids)$result
stopifnot(all(c("intervals", "metadata", "model_name") %in% names(prediction)))
jsonlite::write_json(prediction, "r-prediction.json", auto_unbox = TRUE, digits = I(17L), null = "null")
"""

OCTAVE_CLIENT = """
addpath(getenv('NIRS4ALL_MATLAB'));
request = jsondecode(fileread('request.json'));
expected = nirs4all.internal.fromJSON(fileread('rows.json'));  % jsondecode rounds some last digits wrongly.
space = nirs4all.open_workspace('restored');
runs = nirs4all.workspace(space, 'find_runs', 'read_only', true);
assert(strcmp(runs(1).run_id, request.run_id));
view = nirs4all.workspace(space, 'query', 'run_id', request.run_id, 'read_only', true);
assert(isequaln(view.predictions, expected));
prediction = nirs4all.workspace(space, 'predict_matrix', 'run_id', request.run_id, 'x', request.x, ...
    'sample_ids', request.sample_ids, 'read_only', true);
assert(all(isfield(prediction, {'intervals', 'metadata', 'model_name'})));
file = fopen('octave-prediction.json', 'w');
assert(file >= 0);
fputs(file, jsonencode(prediction));
fclose(file);
"""


def write_json(path, value):
    path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def check_prediction(result, sample_ids, oracle, tolerance):
    assert result["sample_ids"] == sample_ids
    assert result["shape"] == [len(sample_ids), 1]
    points = np.asarray(result["y_pred"], dtype=np.float64).reshape(-1)
    assert points.shape == oracle.shape
    assert np.isfinite(points).all()
    error = float(np.max(np.abs(points - oracle)))
    assert error <= tolerance, error
    return {"sample_ids": sample_ids, "shape": result["shape"], "max_abs_error": error}


def pack_fixture(root, cli, methods_library):
    data = json.loads((HERE.parents[2] / "bindings/matlab/tests/fixtures/workflow_dense.json").read_bytes())
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [
        {"model": {"class": "n4m:models.pls.pls_regression",
                   "params": {"solver": "nipals", "scale_x": True, "scale_y": True, "n_components": {"_or_": [1, 2]}}}},
    ]}
    run_id = "run:installed:native-snapshot"
    model = run_pipeline(data, recipe, run_id=run_id, methods_library_path=methods_library, cli=cli)
    RunResult(model).save(root / "experiment")
    experiment = open_experiment(root / "experiment")
    x = np.random.default_rng(2027).normal(size=(12, 7))
    sample_ids = [f"fresh-{index}" for index in reversed(range(len(x)))]
    direct = model.predict(x, sample_ids=sample_ids)
    (block,) = direct["outputs"][0]["predictions"]
    assert block["sample_ids"] == sample_ids and len(block["target_names"]) == 1
    oracle = np.asarray(block["values"], dtype=np.float64).reshape(-1)
    assert oracle.shape == (len(x),) and np.isfinite(oracle).all()
    assert not set(sample_ids) & set(data["origin_ids"])

    archive = root / "workspace.n4w"
    with save_workspace([experiment], root / "project", cli=cli) as workspace:
        (entry,) = workspace.runs()
        assert entry["run_id"] == run_id and entry["model_retained"]
        rows = workspace.query_predictions(run_id)
        assert rows == experiment.predictions() and rows
        for row in rows:
            assert row["sample_ids"] and row["target_names"] == block["target_names"]
            assert row["y_pred_shape"][0] == len(row["sample_ids"])
            assert math.prod(row["y_pred_shape"]) == len(row["y_pred"])
        workspace_id, revision = workspace.workspace_id, workspace.revision
        assert workspace.export(archive) == archive
        with pytest.raises(FileExistsError):
            workspace.export(archive)

    restored_path = root / "restored"
    with import_workspace(archive, restored_path) as restored:
        assert (restored.workspace_id, restored.revision) == (workspace_id, revision)
    with open_workspace(restored_path, cli=cli) as restored:
        assert restored.query_predictions(run_id) == rows
        session = restored.session(run_id, methods_library_path=methods_library)
        result = session.predict(x, sample_ids=sample_ids)
        python = check_prediction(result, sample_ids, oracle, 1e-12)
        assert result["metadata"]["run_id"] == run_id
        assert set(result) == {"y_pred", "shape", "sample_ids", "intervals", "metadata", "model_name",
                               "row_identity", "unnamed_matrix"}
        assert not result["unnamed_matrix"]
    assert session.closed
    with pytest.raises(RuntimeError, match="closed"):
        session.predict(x, sample_ids=sample_ids)

    write_json(root / "request.json", {"run_id": run_id, "x": x.tolist(), "sample_ids": sample_ids})
    write_json(root / "rows.json", rows)
    return {
        "workspace_id": workspace_id,
        "revision": revision,
        "run_id": run_id,
        "rows": len(rows),
        "snapshot_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "clients": {"python": python},
    }, sample_ids, oracle


def main(destination):
    for name in ("NIRS4ALL_RAGGED_NODE", "NIRS4ALL_METHODS_JS", "NIRS4ALL_CORE_CLI", "N4M_LIBRARY_PATH"):
        if not Path(os.environ[name]).is_file():
            raise FileNotFoundError(f"{name} must name an installed file")
    matlab = Path(os.environ["NIRS4ALL_MATLAB"]).resolve()
    if not (matlab / "+nirs4all/open_workspace.m").is_file():
        raise FileNotFoundError("NIRS4ALL_MATLAB must name the installed Core Octave directory")
    rscript = shutil.which(os.environ.get("RSCRIPT", "Rscript"))
    octave = shutil.which(os.environ.get("OCTAVE", "octave-cli"))
    node = shutil.which("node")
    if not (rscript and octave and node):
        raise RuntimeError("The installed snapshot requires Rscript, Octave and Node")
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["NIRS4ALL_MATLAB"] = str(matlab)
    env["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory(prefix="native-snapshot-") as directory:
        root = Path(directory)
        evidence, ids, oracle = pack_fixture(root, env["NIRS4ALL_CORE_CLI"], env["N4M_LIBRARY_PATH"])
        (root / "read.R").write_text(R_CLIENT, encoding="utf-8")
        for host, command, tolerance in (
            ("r", [rscript, "--vanilla", "read.R"], 1e-12),
            ("octave", [octave, "-qf", "--eval", OCTAVE_CLIENT], 1e-12),
            ("node", [node, str(HERE / "native_snapshot.mjs")], 1e-12),
        ):
            subprocess.run(command, env=env, cwd=root, check=True, timeout=120)
            result = json.loads((root / f"{host}-prediction.json").read_bytes())
            evidence["clients"][host] = check_prediction(result, ids, oracle, tolerance)
    write_json(destination, evidence)
    print("Native snapshot passed for Python, R, Octave and Node.js")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
