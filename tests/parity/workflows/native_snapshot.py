"""Exercise one native snapshot through installed Python, R, Octave and Node."""

import hashlib
import json
import math
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import (
    calibrate,
    import_workspace,
    open_experiment,
    open_workspace,
    predict,
    predict_calibrated,
    read_archive_v2_payloads,
    run,
    save_experiment,
    save_workspace,
)

HERE = Path(__file__).resolve().parent
TRAINING_FIXTURE = HERE.parents[2] / "bindings/python/tests/test_workflow_native.py"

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
expected = nirs4all.fromNativeJSON(fileread('rows.json'));  % jsondecode rounds some last digits wrongly.
workspace = nirs4all.openWorkspace('restored');
runs = workspace.runs();
assert(strcmp(runs(1).run_id, request.run_id));
assert(isequaln(workspace.predictions(request.run_id), expected));
session = workspace.session(request.run_id);
prediction = session.predict(request.x, request.sample_ids);
assert(all(isfield(prediction, {'intervals', 'metadata', 'model_name'})));
file = fopen('octave-prediction.json', 'w');
assert(file >= 0);
fputs(file, jsonencode(prediction));
fclose(file);
workspace.close();
assert(session.closed);
refused = false;
try
    session.predict(request.x, request.sample_ids);
catch err
    assert(~isempty(strfind(err.message, 'closed')), err.message);
    refused = true;
end
assert(refused, 'Closed workspace session accepted prediction');
"""

R_INTERVALS = """
intervals <- prediction$intervals
stopifnot(identical(vapply(intervals, function(block) block$coverage, numeric(1L)),
                    c(0.8, 0.999)))
for (i in seq_along(intervals)) {
  stopifnot(length(intervals[[i]]$cells) == length(request$sample_ids))
  for (row in intervals[[i]]$cells) {
    stopifnot(length(row) == 1L)
    cell <- row[[1L]]
    if (i == 1L) {
      stopifnot(identical(cell$status, "finite"),
                setequal(names(cell), c("status", "lower", "upper")),
                is.numeric(cell$lower), is.numeric(cell$upper),
                is.finite(cell$lower), is.finite(cell$upper))
    } else {
      stopifnot(identical(cell$status, "unbounded"), identical(names(cell), "status"))
    }
  }
}
"""

OCTAVE_INTERVALS = """
intervals = prediction.intervals;
assert(isstruct(intervals) && isequal([intervals.coverage], [0.8, 0.999]));
for i = 1:numel(intervals)
    cells = intervals(i).cells;
    assert(isstruct(cells) && isequal(size(cells), [numel(request.sample_ids), 1]));
    for row = 1:numel(cells)
        cellValue = cells(row);
        if i == 1
            assert(strcmp(cellValue.status, 'finite'));
            assert(isequal(sort(fieldnames(cellValue)), {'lower'; 'status'; 'upper'}));
            assert(isnumeric(cellValue.lower) && isfinite(cellValue.lower));
            assert(isnumeric(cellValue.upper) && isfinite(cellValue.upper));
        else
            assert(strcmp(cellValue.status, 'unbounded'));
            assert(isequal(fieldnames(cellValue), {'status'}));
        end
    end
    % Octave decodes the single target dimension into a struct column.
    % Restore the explicit arrays using the checked row and target counts.
    intervals(i).cells = arrayfun(@(value) {value}, cells, 'UniformOutput', false);
end
prediction.intervals = intervals;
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


def extract_snapshot(root, archive, workspace_id, revision):
    with zipfile.ZipFile(archive) as snapshot:
        index_bytes = snapshot.read("workspace.json")
        index = json.loads(index_bytes)
        assert set(snapshot.namelist()) == {"workspace.json", *index["files"]}
        assert (index["workspace_id"], index["revision"]) == (workspace_id, revision)
        (root / "workspace.json").write_bytes(index_bytes)
        # WASM consumes the fixed inventory from this Core-produced archive.
        for name in index["files"]:
            assert name == "catalog.sqlite" or name == f"objects/{index['files'][name]}"
            target = root / "snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(snapshot.read(name))


def pack_fixture(root, cli, methods_library):
    data = runpy.run_path(str(TRAINING_FIXTURE))["fixture"]()
    model = run(data, archive=root / "model.n4a", results_directory=root / "results",
                run_id="run:installed:native-snapshot", methods_library_path=methods_library, cli=cli)
    outcome = model.outcome["training_outcome"]
    run_id = outcome["run_id"]
    experiment = save_experiment(
        root / "results", root / "experiment", run_id=run_id,
        winner_variant_id=outcome["selected_variant_id"], model_archive=model.archive,
    )
    x = np.random.default_rng(2027).normal(size=(12, 7))
    sample_ids = [f"fresh-{index}" for index in reversed(range(len(x)))]
    direct = predict(model, x, sample_ids=sample_ids, methods_library_path=methods_library, cli=cli)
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
        assert rows == experiment.predictions() and len(rows) == 5
        for row in rows:
            assert row["sample_ids"] and row["target_names"] == block["target_names"]
            assert row["y_pred_shape"][0] == len(row["sample_ids"])
            assert math.prod(row["y_pred_shape"]) == len(row["y_pred"])
        workspace_id, revision = workspace.workspace_id, workspace.revision
        assert workspace.export(archive) == archive
        with pytest.raises(FileExistsError):
            workspace.export(archive)

    restored_path = root / "restored"
    with import_workspace(archive, restored_path, cli=cli) as restored:
        assert (restored.workspace_id, restored.revision) == (workspace_id, revision)
    with open_workspace(restored_path, cli=cli) as restored:
        assert restored.query_predictions(run_id) == rows
        session = restored.session(run_id, methods_library_path=methods_library)
        result = session.predict(x, sample_ids=sample_ids)
        python = check_prediction(result, sample_ids, oracle, 1e-12)
        assert result["metadata"]["run_id"] == run_id
        assert set(result) == {"y_pred", "shape", "sample_ids", "intervals", "metadata", "model_name"}
    assert session.closed
    with pytest.raises(RuntimeError, match="closed"):
        session.predict(x, sample_ids=sample_ids)

    extract_snapshot(root, archive, workspace_id, revision)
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


def check_intervals(actual, expected, rows, tolerance):
    assert isinstance(actual, list) and len(actual) == len(expected) == 2
    max_error = 0.0
    for actual_block, expected_block, coverage, status in zip(
        actual, expected, (0.8, 0.999), ("finite", "unbounded"), strict=True,
    ):
        assert set(actual_block) == set(expected_block) == {"coverage", "cells"}
        assert actual_block["coverage"] == expected_block["coverage"] == coverage
        assert len(actual_block["cells"]) == len(expected_block["cells"]) == rows
        for (cell,), (expected_cell,) in zip(actual_block["cells"], expected_block["cells"], strict=True):
            fields = {"status", "lower", "upper"} if status == "finite" else {"status"}
            assert set(cell) == set(expected_cell) == fields
            assert cell["status"] == expected_cell["status"] == status
            for bound in fields - {"status"}:
                assert type(cell[bound]) in (int, float) and math.isfinite(cell[bound])
                max_error = max(max_error, abs(cell[bound] - expected_cell[bound]))
    assert max_error <= tolerance, max_error
    return {"coverages": [0.8, 0.999], "finite_cells": rows, "unbounded_cells": rows, "max_abs_bound_error": max_error}


def calibrated_subcase(root, env, rscript, octave, node):
    from dag_ml import write_native_results_v2

    trained = open_experiment(root / "experiment")
    request = json.loads((root / "request.json").read_bytes())
    x, ids, run_id = request["x"], request["sample_ids"], request["run_id"]
    directory = root / "calibrated"
    directory.mkdir()
    runtime = {"cli": env["NIRS4ALL_CORE_CLI"], "methods_library_path": env["N4M_LIBRARY_PATH"]}
    calibration = runpy.run_path(str(TRAINING_FIXTURE))["fixture"]()
    calibration_ids = ["cal." + value for value in calibration["origin_ids"]]
    assert set(calibration_ids).isdisjoint(ids)
    calibration_x = np.random.default_rng(2028).normal(size=(len(calibration_ids), len(x[0])))
    calibration["origin_ids"] = calibration_ids
    calibration["dataset"]["sample_ids"] = calibration_ids
    calibration["dataset"]["sources"][0]["sample_ids"] = calibration_ids
    calibration["dataset"]["sources"][0]["array"]["values"] = calibration_x.tolist()
    calibration["dataset"]["y"]["values"] = (2 * calibration_x[:, 0] - calibration_x[:, 2]).tolist()
    model = calibrate(trained.model_archive, calibration,
                      coverages=[0.8, 0.999], small_sample_policy="unbounded",
                      archive=directory / "model.n4a", **runtime)
    outcome = json.loads(read_archive_v2_payloads(model.archive)["training_outcome"])
    assert outcome["score_set"] == trained.view["score_set"]
    manifest = dict(trained.view["manifest"], training_outcome_fingerprint=outcome["outcome_fingerprint"])
    triple = directory / "results"
    triple.mkdir()
    rows = trained.predictions()
    write_native_results_v2(triple, manifest, outcome["score_set"], rows)
    experiment = save_experiment(triple, directory / "experiment", run_id=run_id,
                                 winner_variant_id=trained.winner_variant_id, model_archive=model.archive)
    expected = predict_calibrated(model, x, sample_ids=ids, **runtime)
    assert expected["sample_ids"] == expected["interval_block"]["sample_ids"] == ids
    oracle = np.asarray(expected["point_prediction"]["values"], dtype=np.float64).reshape(-1)
    intervals = expected["interval_block"]["intervals"]
    archive = directory / "workspace.n4w"
    with save_workspace([experiment], directory / "project", cli=runtime["cli"]) as project:
        native_rows = project.query_predictions(run_id)
        assert native_rows == rows
        workspace_id, revision = project.workspace_id, project.revision
        assert project.export(archive) == archive
    with (
        import_workspace(archive, directory / "restored", cli=runtime["cli"]) as restored,
        restored.session(run_id, methods_library_path=runtime["methods_library_path"]) as session,
    ):
        result = session.predict(x, sample_ids=ids)
        assert result["intervals"] == intervals
        assert result["metadata"]["archive_sha256"] == expected["archive_sha256"]
        clients = {"python": check_prediction(result, ids, oracle, 1e-12)
                   | check_intervals(result["intervals"], intervals, len(ids), 1e-12)}

    write_json(directory / "request.json", request)
    write_json(directory / "rows.json", native_rows)
    (directory / "read.R").write_text(R_CLIENT + R_INTERVALS, encoding="utf-8")
    for host, command in (
        ("r", [rscript, "--vanilla", "read.R"]),
        ("octave", [octave, "-qf", "--eval", OCTAVE_CLIENT + OCTAVE_INTERVALS]),
    ):
        subprocess.run(command, env=env, cwd=directory, check=True, timeout=120)
        result = json.loads((directory / f"{host}-prediction.json").read_bytes())
        assert result["metadata"]["archive_sha256"] == expected["archive_sha256"]
        clients[host] = check_prediction(result, ids, oracle, 1e-12) | check_intervals(result["intervals"], intervals, len(ids), 1e-12)

    extract_snapshot(directory, archive, workspace_id, revision)
    subprocess.run([node, str(HERE / "native_snapshot.mjs"), "--calibrated"],
                   env=env, cwd=directory, check=True, timeout=120)
    result = json.loads((directory / "wasm-prediction.json").read_bytes())
    presentation = json.loads((directory / "wasm-conformal.json").read_bytes())
    for field in ("archive_sha256", "package_fingerprint", "binding_id", "calibration_fingerprint", "sample_ids"):
        assert presentation[field] == expected[field], field
    assert presentation["point_prediction"]["target_names"] == expected["target_names"]
    assert presentation["interval_block"]["sample_ids"] == ids
    clients["wasm"] = check_prediction(result, ids, oracle, 1e-8) | check_intervals(
        presentation["interval_block"]["intervals"], intervals, len(ids), 1e-8,
    )
    return {
        "snapshot_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "archive_sha256": expected["archive_sha256"],
        "calibration_fingerprint": expected["calibration_fingerprint"],
        "target_names": expected["target_names"],
        "clients": clients,
    }


def main(destination):
    for name in ("NIRS4ALL_RAGGED_NODE", "NIRS4ALL_METHODS_JS", "NIRS4ALL_CORE_CLI", "N4M_LIBRARY_PATH"):
        if not Path(os.environ[name]).is_file():
            raise FileNotFoundError(f"{name} must name an installed file")
    matlab = Path(os.environ["NIRS4ALL_MATLAB"]).resolve()
    if not (matlab / "+nirs4all/openWorkspace.m").is_file():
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
            ("wasm", [node, str(HERE / "native_snapshot.mjs")], 1e-8),
        ):
            subprocess.run(command, env=env, cwd=root, check=True, timeout=120)
            result = json.loads((root / f"{host}-prediction.json").read_bytes())
            evidence["clients"][host] = check_prediction(result, ids, oracle, tolerance)
        evidence["calibrated"] = calibrated_subcase(root, env, rscript, octave, node)
    write_json(destination, evidence)
    print("Native snapshot passed for Python, R, Octave and Node/WASM")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
