"""A change to the fitted state or to the recipe of a file invalidates the run and its calibration."""

import os
import zipfile

import pytest
from nirs4all_core._conformal import calibrate_pipeline
from nirs4all_core._models import load_model
from nirs4all_core._native_pipeline import command, run_pipeline
from nirs4all_core._sdk import Sdk
from test_native_pipeline import fixture, pls_recipe


@pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="requires the Methods runtime")
@pytest.mark.parametrize("calibrated", [False, True])
@pytest.mark.parametrize("part", ["/states/", "dagml/model.json"])
def test_changed_model_is_refused(tmp_path, calibrated, part):
    source = run_pipeline(fixture(), pls_recipe()).export(tmp_path / "model.n4a")
    if calibrated:
        archive = tmp_path / "calibrated.n4a"
        calibrate_pipeline(source, fixture("cal."), coverages=[0.8], archive=archive)
        source = archive
    changed = tmp_path / "changed.n4a"
    with zipfile.ZipFile(source) as model, zipfile.ZipFile(changed, "x") as altered:
        member = next(name for name in model.namelist() if part in name)
        for info in model.infolist():
            payload = model.read(info.filename)
            if info.filename == member:
                payload = payload[:-1] + bytes([payload[-1] ^ 1])
            altered.writestr(info, payload)

    with pytest.raises((ValueError, RuntimeError), match="integrity"):
        if calibrated:
            command("calibrate", {"archive": changed, "methods_library": "/no/such/library", "run_id": "run:predict"}, {"dataset": fixture("test.")})
        else:
            load_model(changed, Sdk())
