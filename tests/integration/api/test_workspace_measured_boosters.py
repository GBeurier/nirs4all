"""Retain and replay measured Python booster fits in a native Core workspace."""

import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.dagml import host_workspace
from nirs4all.workspace.store import WorkspaceStore


def _component_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, lambda: hashlib.sha256(b"file\0")).hexdigest()


@pytest.mark.parametrize("provider", ["lightgbm", "xgboost"])
def test_native_workspace_verifies_booster_installation_before_replay(provider, tmp_path, monkeypatch):
    module = pytest.importorskip(provider)
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    if provider == "lightgbm":
        model = module.LGBMRegressor(
            n_estimators=8, min_child_samples=3, device_type="cpu", n_jobs=1, random_state=42, verbosity=-1,
        )
    else:
        model = module.XGBRegressor(
            n_estimators=8, max_depth=3, device="cpu", tree_method="hist", n_jobs=1, random_state=42,
        )

    x = np.random.default_rng(16).normal(size=(48, 5)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1]) - x[:, 2]).astype(np.float32)
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="measured-booster")
    with nirs4all.run(
        [StandardScaler(), KFold(3, shuffle=True, random_state=42), model],
        (x, y, {"train": 36}), engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        selected = result.best
        (artifact,) = result._dagml_refit_artifacts
        assert type(artifact["estimator"].steps[-1][1]) is type(model)
        expected = artifact["estimator"].predict(x[36:])
        assert np.ptp(expected) > 0
        assert selected["fold_id"] == "final" and selected["partition"] == "test"

    backup = tmp_path / "reopened"
    native_workspace(project, "backup", destination=str(backup), read_only=True)
    with open_workspace(backup) as workspace, WorkspaceStore.open_readonly(backup) as store:
        (entry,) = workspace.runs()
        run_id = entry["run_id"]
        assert run_id == selected["chain_id"] and entry["model_retained"]
        companion = workspace.record("nirs4all.python.run.v1", run_id)
        assert companion["references"] == [{"kind": "run", "run_id": run_id, "sha256": entry["sha256"]}]
        assert json.loads(companion["payload_json"])["provenance"]["python_providers"] == [provider]
        (final,) = [row for row in workspace.query_predictions(run_id) if row["partition"] == "test" and row["fold_id"] == "final"]
        reopened = store.get_prediction(selected["id"])
        assert reopened["prediction_id"] == selected["id"] and reopened["chain_id"] == run_id
        assert reopened["result_metadata"]["workspace_run"]["sha256"] == entry["sha256"]

    installation = host_workspace.installation([provider])
    files = {item["id"]: item["path"] for item in installation["components"]}
    provider_files = {name: path for name, path in files.items() if name.startswith(f"{provider}-")}
    assert set(provider_files) == {f"{provider}-{part}" for part in ("metadata", "controller", "native")}
    inventory = native_workspace(backup, "runtime_inventory", installation=installation, read_only=True)["result"]
    assert entry["host_refit"]["requirement"]["lock_sha256"] == inventory["lock_sha256"]
    assert {name: inventory["lock"]["components"][name] for name in provider_files} == {
        name: _component_digest(path) for name, path in provider_files.items()
    }

    np.testing.assert_array_equal(final["y_pred"], expected)
    ids = final["sample_ids"][::-1]
    request = {"X": x[36:][::-1], "sample_ids": ids}
    with patch.object(type(model), "fit", side_effect=AssertionError("replay attempted to fit the booster")):
        prediction = nirs4all.predict(model=reopened, workspace_path=backup, data=request, trust_host_state=True)
    assert prediction.sample_ids == ids
    np.testing.assert_array_equal(prediction.y_pred.ravel(), expected[::-1])

    native_label = f"{provider}-native"
    original = Path(provider_files[native_label])
    changed = tmp_path / original.name
    shutil.copyfile(original, changed)
    with changed.open("ab") as stream:
        stream.write(b"changed runtime fingerprint")
    component, = [item for item in installation["components"] if item["id"] == native_label]
    component["path"] = str(changed)
    wrong = native_workspace(backup, "runtime_inventory", installation=installation, read_only=True)["result"]
    assert wrong["lock_sha256"] != inventory["lock_sha256"]
    assert wrong["lock"]["components"][native_label] == _component_digest(changed)
    # Maintainer decision of 2026-12-22: another build of a package gives a warning, not a refusal.
    with (
        patch.object(host_workspace, "installation", return_value=installation),
        pytest.warns(UserWarning, match=rf"{provider}(-cpu)? .* \(other files\)"),
    ):
        updated = nirs4all.predict(model=reopened, workspace_path=backup, data=request, trust_host_state=True)
    np.testing.assert_array_equal(updated.y_pred, prediction.y_pred)
