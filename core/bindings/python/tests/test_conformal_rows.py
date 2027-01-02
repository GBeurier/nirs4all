"""The Python call of Core's calibration on rows. Core's own tests prove the science."""
from __future__ import annotations

import json
import subprocess
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import _conformal, _native_pipeline

pytest.importorskip("nirs4all_core._native")
SCANS = np.array(["a", "a", "b", "b", "c", "c"])
PREDICTED = np.array([10.0, 10.0, 20.0, 20.0, 30.0, 30.0])
# Errors 1 5, 2 2 and 3 4: rank 2 of the samples gives 4.
MEASURED = np.array([11, 5, 22, 18, 33, 34])


def test_arrays_of_repeated_scans():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calibration = _conformal.calibrate_predictions(MEASURED, PREDICTED, SCANS, coverages=0.5, training_ids=[])
    result = _conformal.apply_calibration(calibration, np.array([0.0, 0.0]), ["d", "d"], y_true=[4, 4.5])
    (level,) = result["results"]
    assert level["cells"] == [[{"status": "finite", "lower": -4.0, "upper": 4.0}]] * 2
    assert (level["n_units"], level["n_covered_units"]) == (1, 0)


def test_groups_and_named_units():
    calibration = _conformal.calibrate_predictions(
        MEASURED, PREDICTED, SCANS, coverages=[0.5], unit="plot", unit_ids=["p", "p", "q", "q", "r", "r"],
        group_by="year", groups={"year": np.array([1, 1, 1, 1, 1, 1])}, training_ids=[], training_unit_ids=[])
    result = _conformal.apply_calibration(calibration, [0.0], ["d"], unit_ids=["s"], groups={"year": [1.0]})
    assert result["results"][0]["cells"][0][0]["upper"] == 4.0


def test_an_overlap_with_the_training_samples_warns():
    # Two warnings: the count, which the calibration keeps, and the names, which are for the caller alone.
    with pytest.warns(UserWarning, match="1 of 3 calibration samples were used to train or select this model"), \
            pytest.warns(UserWarning, match="samples that the model knows already are b$"):
        calibration = _conformal.calibrate_predictions(MEASURED, PREDICTED, SCANS, coverages=[0.5], training_ids=["b"])
    assert calibration["guarantee"] == "invalidated"
    # A list of NumPy strings, a set and a tuple are names too.
    with pytest.warns(UserWarning, match="1 of 3 calibration samples"):
        same = _conformal.calibrate_predictions(tuple(MEASURED), list(PREDICTED), list(SCANS), coverages=(0.5,), training_ids={"b"})
    assert same == calibration
    with pytest.warns(UserWarning, match="nobody could check"):
        _conformal.calibrate_predictions(MEASURED, PREDICTED, SCANS, coverages=[0.5])


def test_classes_give_sets():
    calibration = _conformal.calibrate_predictions(
        np.array([1, 2, 2]), np.array([[0.75, 0.25], [0.25, 0.75], [0.75, 0.25]]), ["a", "b", "c"],
        coverages=[0.5], classes=np.array([1, 2]), training_ids=[])
    result = _conformal.apply_calibration(calibration, [[0.875, 0.125]], ["d"])
    assert result["classes"] == [1, 2]
    assert result["results"][0]["sets"] == [[True, False]]


def test_refusals_name_the_row():
    truth = [11.0, 5.0, float("nan"), 18.0, 33.0, 34.0]
    with pytest.raises(Exception, match="truth of row 2 is not a number"):
        _conformal.calibrate_predictions(truth, PREDICTED, SCANS, coverages=[0.5])
    with pytest.raises(Exception, match="coverage 0.9 needs 9"):
        _conformal.calibrate_predictions(MEASURED, PREDICTED, SCANS)
    for coverages in (True, "0.8", [True], ["0.8"]):  # Not a number, whatever it looks like.
        with pytest.raises(Exception, match="expected (f64|a sequence)"):
            _conformal.calibrate_predictions(MEASURED, PREDICTED, SCANS, coverages=coverages)


def test_another_process_applies_the_calibration_of_a_file(tmp_path):
    data = json.loads((Path(__file__).parents[3] / "conformance/scenarios/data/workflow_dense_12x7.json").read_text())
    model, calibrated = tmp_path / "model.n4a", tmp_path / "calibrated.n4a"
    from test_native_pipeline import pls_recipe
    _native_pipeline.run_pipeline({**data, "numbered_rows": True}, pls_recipe()).export(model)
    with pytest.warns(UserWarning, match="nobody could check"):  # Nobody named the training rows.
        calibration = _conformal.calibrate_predictions(MEASURED, PREDICTED, SCANS, coverages=[0.5], model=model, archive=calibrated)
    script = "import json, sys; from nirs4all_core import _conformal; print(json.dumps(_conformal.apply_calibration(sys.argv[1], [0.0], ['d'])))"
    result = subprocess.run([sys.executable, "-c", script, str(calibrated)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == _conformal.apply_calibration(calibration, [0.0], ["d"])

    names = {name: f"leaf {name}" for name in data["dataset"]["sample_ids"]}
    data["origin_ids"] = data["dataset"]["sample_ids"] = list(names.values())
    for source in data["dataset"]["sources"]:
        source["sample_ids"] = [names[name] for name in source["sample_ids"]]
    named, alone = tmp_path / "named.n4a", tmp_path / "alone.n4a"
    run = _native_pipeline.run_pipeline(data, pls_recipe())
    run.export(named, ["model", "samples"])
    run.export(alone)
    trained = data["dataset"]["sample_ids"][0]
    calibrated_with = partial(_conformal.calibrate_predictions, MEASURED, PREDICTED, [trained, trained, *SCANS[2:]], coverages=[0.5])
    with pytest.warns(UserWarning, match="1 of 3 calibration samples were used"), pytest.warns(UserWarning, match=f"knows already are {trained}$"):
        assert calibrated_with(model=named, archive=tmp_path / "overlap.n4a")["guarantee"] == "invalidated"
    # By default a file names no sample, and the user reads that nobody could look for them.
    with pytest.warns(UserWarning, match="nobody could check.*give `training_ids`"):
        assert calibrated_with(model=alone, archive=tmp_path / "unknown.n4a")["training_overlap"] == "not checked"
