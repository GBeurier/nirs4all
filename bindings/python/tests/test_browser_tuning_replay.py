"""Cold replay and provenance checks for a real browser-produced package."""
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core._browser_tuning import load_browser_tuning

BROWSER = os.environ.get("NIRS4ALL_BROWSER_TUNING_FIXTURE")


@pytest.mark.skipif(not BROWSER, reason="real browser-produced package required")
def test_browser_native_state_cold_cpu_replay_and_identity_tamper(tmp_path):
    from n4m.roles import RolePipeline
    source = json.loads(Path(BROWSER).read_text())
    with patch.object(RolePipeline, "fit", side_effect=AssertionError("Cold replay FIT forbidden")):
        model = load_browser_tuning(source["record"])
        result = model.predict(source["predictionData"])
        actual = result["node_results"][0]["predictions"][0]
        expected = source["result"]["node_results"][0]["predictions"][0]
        np.testing.assert_allclose(actual["values"], expected["values"], atol=1e-12, rtol=0)
        assert actual["sample_ids"] == expected["sample_ids"]
        saved = model.export(tmp_path / "browser.json")
        assert load_browser_tuning(saved).predict(source["predictionData"])["node_results"][0]["predictions"][0] == actual
        wrong = json.loads(json.dumps(source["predictionData"]))
        wrong["dataset"]["sources"][0]["axis_units"] = {"wavelength": "nm"}
        with pytest.raises(ValueError, match="schema"):
            model.predict(wrong)
    bad = json.loads(json.dumps(source["record"])); bad["packageJson"] += " "
    with pytest.raises(ValueError, match="hash mismatch"):
        load_browser_tuning(bad)
    bad = json.loads(json.dumps(source["record"])); bad["config"]["metric"] = "mae"
    with pytest.raises(ValueError, match="study options"):
        load_browser_tuning(bad)


@pytest.mark.skipif(not BROWSER, reason="real browser-produced package required")
@pytest.mark.parametrize("mutation", ["selected", "score", "coupled_metric", "checkpoint_score", "snapshot_version", "prepared_journal", "optimizer_bytes"])
def test_browser_loader_rejects_forged_provenance(mutation):
    source = json.loads(Path(BROWSER).read_text())["record"]
    if mutation == "selected":
        source["search"]["selected_params"] = {}
    elif mutation == "score":
        source["search"]["trials"][0]["score"] = -999
    elif mutation == "coupled_metric":
        source["config"]["metric"] = source["contracts"]["request"]["metric"] = "mae"
    elif mutation == "checkpoint_score":
        committed = json.loads(source["snapshot"]["committed_json"])
        committed["trials"][0]["evidence"]["score"] = -999
        source["snapshot"]["committed_json"] = json.dumps(committed)
    elif mutation == "snapshot_version":
        source["snapshot"]["schema"] = "dagml.n4m.wasm-hpo.v1"
    elif mutation == "prepared_journal":
        source["snapshot"]["prepared_json"] = "{}"
    else:
        source["snapshot"]["n4mopt"][0] ^= 1
    from dag_ml import DagMlRuntimeError
    from n4m._errors import N4MError
    with pytest.raises((ValueError, DagMlRuntimeError, N4MError)):
        load_browser_tuning(source)
